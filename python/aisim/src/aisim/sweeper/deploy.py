# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate an unrolled backend sample into a replay deployment specification."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from ..capacity import estimate_kv_bytes_per_token, materialize_aic_num_gpu_blocks
from ..config.common import ENGINE_MODEL_CONTROL_FIELDS, is_active_engine_model_control, omit_inactive_moe_controls
from ..config.engine import NgramSpeculationConfig, resolve_block_size
from .replay import BackendDeploymentSpec, EncoderPoolSpec, ForwardPassEstimatorSpec
from .sample import sample_systems_paths

# `--chunked-prefill-size` when SGLang is launched without one.
SGLANG_DEFAULT_CHUNKED_PREFILL_SIZE = 8192


class InfeasibleEngineSetting(ValueError):
    """An engine setting of a candidate that its FPM profile cannot run."""


def _role_prefix(role: str) -> str:
    """Field prefix in the unrolled sample for a role (empty for agg shape fields)."""
    return "" if role == "agg" else f"{role}_"


def _role_hardware_sku(sample: dict[str, Any], role: str) -> str:
    """Resolve a P/D override while preserving the shared-SKU fallback."""
    if role in {"prefill", "decode"}:
        return str(sample.get(f"{role}_hardware_sku") or sample["hardware_sku"])
    return str(sample["hardware_sku"])


def _performance_model_metadata(sample: dict[str, Any], role: str, *, backend_version: str) -> dict[str, Any]:
    """Keep optional perf-model identity separate from runtime timing args."""
    prefix = _role_prefix(role)
    moe_tp = int(sample[f"{prefix}moe_tp"])
    moe_ep = int(sample[f"{prefix}moe_ep"])
    config: dict[str, Any] = {
        "backend": sample["backend"],
        "backend_version": backend_version,
        "system": _role_hardware_sku(sample, role),
        "model_path": sample["model_name"],
        "tp_size": int(sample[f"{prefix}tp"]),
        "attention_dp_size": int(sample[f"{prefix}attention_dp"]),
        "moe_tp_size": moe_tp if moe_tp * moe_ep > 1 else None,
        "moe_ep_size": moe_ep if moe_tp * moe_ep > 1 else None,
        "nextn": sample.get("aic_nextn"),
        "forward_model": (
            (sample.get(f"{role}_forward_model") or "op_level")
            if sample.get(f"{role}_timing_model") is None
            else "op_level"
        ),
    }
    if sample.get(f"{role}_fpm_parquet_path") is not None:
        config["fpm_parquet_path"] = sample[f"{role}_fpm_parquet_path"]
    if sample.get("speculation") is not None:
        config["speculation"] = NgramSpeculationConfig.model_validate(sample["speculation"]).cost_config()
    if (paths := sample_systems_paths(sample, role)) is not None:
        config["systems_paths"] = paths
    return {"provider": "aic", "config": config}


def _engine_args_payload(
    sample: dict[str, Any],
    role: str,
    *,
    backend_version: str,
    forward_pass_estimator: ForwardPassEstimatorSpec | None = None,
) -> dict[str, Any]:
    """Build the runner-neutral engine argument payload for one role."""
    if any(is_active_engine_model_control(name, sample.get(name)) for name in ENGINE_MODEL_CONTROL_FIELDS) and (
        forward_pass_estimator is None or sample.get(f"{role}_timing_model") is not None
    ):
        raise ValueError("engine model controls require a resolved canonical forward-pass estimator for every role")
    prefix = _role_prefix(role)
    tp = int(sample[f"{prefix}tp"])
    attention_dp = int(sample[f"{prefix}attention_dp"])
    moe_tp = int(sample[f"{prefix}moe_tp"])
    moe_ep = int(sample[f"{prefix}moe_ep"])
    backend = sample["backend"]
    block_size = resolve_block_size(backend, sample[f"{role}_block_size"])
    memory_fraction = sample[f"{role}_gpu_memory_utilization"]
    if memory_fraction is None:
        memory_fraction = 0.88 if backend == "sglang" else 0.9
    memory_fraction_field = {
        "vllm": "gpu_memory_utilization",
        "sglang": "mem_fraction_static",
        "trtllm": "free_gpu_memory_fraction",
    }[backend]
    payload: dict[str, Any] = {
        "worker_type": "aggregated" if role == "agg" else role,
        "engine_type": backend,
        "aic_backend": backend,
        "aic_backend_version": backend_version,
        "aic_system": _role_hardware_sku(sample, role),
        "aic_model_path": sample["model_name"],
        "aic_tp_size": tp,
        "aic_attention_dp_size": attention_dp,
        "max_num_batched_tokens": int(sample[f"{role}_max_num_batched_tokens"]),
        "max_num_seqs": int(sample[f"{role}_max_num_seqs"]),
        "block_size": int(block_size),
        memory_fraction_field: float(memory_fraction),
        "enable_prefix_caching": bool(sample[f"{role}_enable_prefix_caching"]),
    }
    if backend == "sglang" and role == "decode" and sample.get("decode_radix_cache"):
        if sample["deployment_mode"] != "disagg" or sample.get("afd_roles"):
            raise ValueError("decode_radix_cache requires native SGLang disaggregated decode")
        if not payload["enable_prefix_caching"]:
            raise ValueError("decode_radix_cache requires decode_enable_prefix_caching=true for SGLang decode")
        if sample.get("aic_nextn") or sample.get("speculation") is not None:
            raise ValueError("decode_radix_cache is incompatible with speculative decoding for SGLang decode")
        payload["sglang"] = {"disaggregation_decode_enable_radix_cache": True}
    paths = sample_systems_paths(sample, role)
    if paths is not None and sample.get(f"{role}_timing_model") is not None:
        from .forward_pass_estimator import resolve_systems_paths

        payload["systems_path"] = list(resolve_systems_paths(paths))
    if role in ("agg", "prefill") and backend == "sglang":
        # Ahead of the capacity materialization below, which deducts the tower and cache.
        payload.update(_native_vl_engine_args(sample, role))
        # As the compiler: SGLang chunks a prefill at the public token budget, in whole pages.
        # A budget that lands on the scheduler's own default stays unwritten.
        sglang = payload.get("sglang", {})
        chunk = int(sglang.get("chunked_prefill_size", payload["max_num_batched_tokens"]))
        chunk = max(int(block_size), chunk // int(block_size) * int(block_size))
        if "chunked_prefill_size" in sglang or chunk != SGLANG_DEFAULT_CHUNKED_PREFILL_SIZE:
            payload["sglang"] = {**sglang, "chunked_prefill_size": chunk}
    context_length = sample.get(f"{role}_context_length") or sample.get("context_length")
    if context_length is not None:
        payload["max_model_len"] = int(context_length)
    if role == "agg" and payload["enable_prefix_caching"] and sample.get("fpm_profile") is not None:
        _add_grouped_prefix_caching(payload, sample, backend_version=backend_version)
    if moe_tp * moe_ep > 1:
        payload["aic_moe_tp_size"] = moe_tp
        payload["aic_moe_ep_size"] = moe_ep
    if sample.get("speculation") is not None:
        payload["speculation"] = dict(sample["speculation"])
    if sample.get("aic_nextn"):
        payload["aic_nextn"] = int(sample["aic_nextn"])
    forward_model = sample.get(f"{role}_forward_model")
    if forward_model is not None and forward_model != "op_level":
        payload["aic_forward_model"] = str(forward_model)
    if sample.get(f"{role}_fpm_parquet_path") is not None:
        payload["aic_fpm_parquet_path"] = sample[f"{role}_fpm_parquet_path"]
    startup = sample.get(f"{role}_startup_time")
    if startup is None:
        startup = sample.get("startup_time")
    if startup is not None:
        payload["startup_time"] = float(startup)
    if sample.get(f"{role}_num_gpu_blocks") is not None:
        payload["num_gpu_blocks"] = int(sample[f"{role}_num_gpu_blocks"])
        payload.pop(memory_fraction_field, None)
    # As the compiler: vLLM keeps Gemma 4's sliding-window layers as one fixed state per request.
    window_state = _gemma4_window_state(sample, role, payload, backend_version=backend_version)
    if window_state is not None:
        payload.pop(memory_fraction_field, None)
    if sample.get(f"{role}_timing_model") is not None:
        payload["timing_model"] = dict(sample[f"{role}_timing_model"])
        if window_state is not None:
            # Sized before the AIC capacity inputs are dropped below.
            _size_window_state_pool(payload, sample, role, window_state, memory_fraction)
        elif sample.get(f"{role}_num_gpu_blocks") is None:
            payload = materialize_aic_num_gpu_blocks(payload)
        for name in (
            "systems_path",
            "aic_backend_version",
            "aic_system",
            "aic_model_path",
            "aic_moe_tp_size",
            "aic_moe_ep_size",
            "aic_nextn",
            "aic_forward_model",
            "aic_fpm_parquet_path",
        ):
            payload.pop(name, None)
    if forward_pass_estimator is not None and sample.get(f"{role}_timing_model") is None:
        payload["timing_model"] = {
            "type": "external",
            "provider": "aic",
            "config": omit_inactive_moe_controls(forward_pass_estimator.config),
        }
        if memory_fraction_field in payload:
            payload["timing_model"]["config"][memory_fraction_field] = payload[memory_fraction_field]
        payload["tensor_parallel_size"] = tp
        payload["dp_size"] = attention_dp
        if forward_pass_estimator.performance_data_root:
            payload["systems_path"] = forward_pass_estimator.performance_data_root
        for key in tuple(payload):
            if key.startswith("aic_") and key != "aic_nextn":
                payload.pop(key)
    if sample.get("enable_chunked_prefill") is not None and role != "decode":
        payload["enable_chunked_prefill"] = sample["enable_chunked_prefill"]
    if sample.get("nextn_accepted") is not None:
        payload["aic_nextn_accepted"] = sample["nextn_accepted"]
    host_offload = sample.get(f"{role}_native_host_offload")
    if host_offload is not None:
        configured_bytes = sample[f"{role}_kv_bytes_per_token"]
        payload["kv_cache_bytes_per_token"] = (
            estimate_kv_bytes_per_token(
                str(sample["model_name"]),
                tp_size=tp,
                pp_size=int(sample[f"{prefix}pp"]),
                moe_tp_size=moe_tp,
                moe_ep_size=moe_ep,
                **_profile_kv_args(sample, role, backend_version),
                **({"kvcache_quant_mode": sample["kvcache_quant_mode"]} if sample.get("kvcache_quant_mode") else {}),
            )
            if configured_bytes == "auto"
            else int(configured_bytes)
        )
    transfer_geometry = sample.get("kv_transfer_bytes_per_token")
    # As the compiler: a window-state prefill transfers its global-layer token KV.
    prefill_window = (
        gemma4_window_geometry(
            sample,
            "prefill",
            resolve_block_size(backend, sample["prefill_block_size"]),
            backend_version=backend_version,
        )
        if role in {"prefill", "decode"} and transfer_geometry == "auto"
        else None
    )
    if prefill_window is not None:
        payload["kv_transfer_bytes_per_token"] = prefill_window["kv_bytes_per_token"]
    elif role in {"prefill", "decode"} and transfer_geometry is not None:
        payload["kv_transfer_bytes_per_token"] = (
            estimate_kv_bytes_per_token(
                str(sample["model_name"]),
                tp_size=int(sample["prefill_tp"]),
                pp_size=int(sample["prefill_pp"]),
                moe_tp_size=int(sample["prefill_moe_tp"]),
                moe_ep_size=int(sample["prefill_moe_ep"]),
                **_profile_kv_args(sample, "prefill", backend_version),
                **({"kvcache_quant_mode": sample["kvcache_quant_mode"]} if sample.get("kvcache_quant_mode") else {}),
            )
            if transfer_geometry == "auto"
            else int(transfer_geometry)
        )
    if host_offload is not None:
        payload["native_host_offload"] = dict(host_offload)
    if role in {"prefill", "decode"}:
        if sample.get("kv_transfer_bandwidth") is not None:
            payload["kv_transfer_bandwidth"] = float(sample["kv_transfer_bandwidth"])
        if sample.get("kv_transfer_timing_mode") is not None:
            payload["kv_transfer_timing_mode"] = sample["kv_transfer_timing_mode"]
    if window_state is not None:
        # Host offload's all-layer estimate above does not describe this pool.
        payload["kv_cache_bytes_per_token"] = window_state["kv_bytes_per_token"]
        if "num_gpu_blocks" not in payload:
            # The canonical timing config, which the budget probe needs, is complete only now.
            _size_window_state_pool(payload, sample, role, window_state, memory_fraction)
    return payload


def gemma4_window_geometry(
    sample: dict[str, Any],
    role: str,
    block_size: int,
    *,
    backend_version: str | None,
    model: str | None = None,
    fpm_profile: Any = None,
    systems_paths: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any] | None:
    """Gemma 4's window-state sizing for a candidate role, or ``None`` when it keeps the uniform pool.

    The activation and precision rules are the compiler's (``state_size``); this adapts sample keys.
    The forward-pass estimator takes its ``kv_block_size`` from here too, so the timing identity
    and the engine pool agree, as they do in the compiler.
    """
    from aisim_core.sdk.memory import estimate_state_cache

    from ..state_size import state_kv_quant_mode, window_state_applies

    model = model or str(sample["model_name"])
    fpm_profile = fpm_profile if fpm_profile is not None else sample.get("fpm_profile")
    # Decode resumes from the transferred state, so both P/D roles take the window state or neither does.
    roles = [role, *([peer] if (peer := {"prefill": "decode", "decode": "prefill"}.get(role)) else [])]
    deployments: list[Any] = []

    def select() -> list[Any]:
        deployments.extend(
            _profile_deployment(sample, name, backend_version, model=model, fpm_profile=fpm_profile) for name in roles
        )
        return deployments

    if not window_state_applies(model, str(sample["backend"]), select if fpm_profile is not None else None):
        return None
    deployment = deployments[0] if deployments else None
    prefix = _role_prefix(role)
    state = estimate_state_cache(
        model,
        backend="vllm",
        # An unset or aliased version resolves on the role's hardware where the config needs a release.
        backend_version=backend_version,
        system=_role_hardware_sku(sample, role),
        systems_paths=systems_paths,
        tp_size=int(sample[f"{prefix}tp"]),
        pp_size=int(sample[f"{prefix}pp"]),
        block_size=int(block_size),
        kvcache_quant_mode=state_kv_quant_mode(sample.get("kvcache_quant_mode") or None, deployment),
    )
    return {**state, "runtime_memory": deployment.resources.runtime_memory if deployment is not None else None}


def _gemma4_window_state(
    sample: dict[str, Any], role: str, payload: dict[str, Any], *, backend_version: str
) -> dict[str, Any] | None:
    """Resolve Gemma 4's window state into ``payload``, as ``compiler._resolve_state_cache`` does."""
    from ..state_size import reject_gemma4_window_conflicts

    state = gemma4_window_geometry(sample, role, int(payload["block_size"]), backend_version=backend_version)
    if state is None:
        return None
    host_offload = sample.get(f"{role}_native_host_offload")
    reject_gemma4_window_conflicts(
        g3_offload=False,
        kvcr=False,
        host_connector=host_offload.get("connector", "offloading_v0_24") if host_offload is not None else None,
        speculative=sample.get("speculation") is not None or bool(sample.get("aic_nextn")),
        explicit_bytes_per_token=sample.get(f"{role}_kv_bytes_per_token", "auto") not in (None, "auto"),
        switchable=False,
    )
    payload.update(
        block_size=state["block_size"],
        kv_cache_bytes_per_token=state["kv_bytes_per_token"],
        state_cache={"bytes_per_request": state["bytes_per_request"], "sliding_window": {"lookahead_tokens": 0}},
    )
    return state


def _size_window_state_pool(
    payload: dict[str, Any], sample: dict[str, Any], role: str, state: dict[str, Any], memory_fraction: float
) -> None:
    """Size the window-state pool as the compiler does.

    The profile's recorded pool comes first, then ``state_size.unprofiled_state_pool_blocks``.
    """
    from ..config.engine import check_recorded_state_pool
    from ..state_size import unprofiled_state_pool_blocks

    if sample.get(f"{role}_num_gpu_blocks") is not None:
        return
    block_bytes = int(state["block_size"]) * int(state["kv_bytes_per_token"])
    runtime = state["runtime_memory"]
    if runtime is not None:
        prefix = _role_prefix(role)
        check_recorded_state_pool(
            runtime,
            context_parallel=(sample.get(f"{prefix}cp") or 1) != 1 or (sample.get(f"{prefix}dcp") or 1) != 1,
            cuda_graph_reserved_bytes=0,
            memory_fraction=float(memory_fraction),
            context_length=sample.get(f"{role}_context_length") or sample.get("context_length"),
        )
        payload["num_gpu_blocks"] = runtime.kv_cache_bytes // block_bytes
    else:
        payload["num_gpu_blocks"] = unprofiled_state_pool_blocks(
            payload,
            backend="vllm",
            memory_fraction=float(memory_fraction),
            cuda_graph_reserved_bytes=0,
            block_bytes=block_bytes,
        )
    # Derived from memory, so the runner must not treat it as a user-fixed capacity.
    payload["num_gpu_blocks_is_explicit"] = False


def _profile_deployment(sample: dict[str, Any], role: str, backend_version: str | None, *, model: str, fpm_profile):
    from aisim_core.sdk.fpm_profile import load_fpm_profile

    prefix = _role_prefix(role)
    return load_fpm_profile(fpm_profile).select(
        model=model,
        system=_role_hardware_sku(sample, role),
        backend=str(sample["backend"]),
        backend_version=backend_version,
        worker_type="aggregated" if role == "agg" else role,
        tp_size=int(sample[f"{prefix}tp"]),
        pp_size=int(sample[f"{prefix}pp"]),
        attention_dp_size=int(sample[f"{prefix}attention_dp"]),
        moe_tp_size=int(sample[f"{prefix}moe_tp"]),
        moe_ep_size=int(sample[f"{prefix}moe_ep"]),
    )


def _add_grouped_prefix_caching(payload: dict[str, Any], sample: dict[str, Any], *, backend_version: str) -> None:
    """Give a grouped FPM rank with prefix caching the keys that the Rust gate needs, after the shared check."""
    from aisim_core.sdk.fpm_profile import load_fpm_profile

    from ..config.engine import grouped_prefix_caching_requirements

    profile = load_fpm_profile(sample["fpm_profile"])
    # A profile without grouped deployments keeps its candidate path as it was.
    if all(deployment.resources.cache_layout != "grouped" for deployment in profile.deployments):
        return
    deployment = profile.select(
        model=str(sample["model_name"]),
        system=_role_hardware_sku(sample, "agg"),
        backend=str(sample["backend"]),
        backend_version=backend_version,
        tp_size=int(sample["tp"]),
        pp_size=int(sample["pp"]),
        attention_dp_size=int(sample["attention_dp"]),
        moe_tp_size=int(sample["moe_tp"]),
        moe_ep_size=int(sample["moe_ep"]),
    )
    if deployment.resources.cache_layout != "grouped":
        return
    # The search gate checks the largest budget of the domain. Each candidate is checked with its own, before replay.
    try:
        payload["prefix_match_unit"] = grouped_prefix_caching_requirements(
            deployment,
            backend_version=backend_version,
            architecture=profile.architecture,
            prefix_match_unit=None,
            max_batched_tokens=int(sample["agg_max_num_batched_tokens"]),
            field="agg_enable_prefix_caching",
        )
    except ValueError as exc:
        raise InfeasibleEngineSetting(str(exc)) from exc
    payload["vllm_version"] = deployment.backend_version
    # vLLM always sizes its pool with a model length, and the Rust gate refuses a rank without one.
    payload.setdefault("max_model_len", profile.context_length)


def _profile_kv_args(sample: dict[str, Any], role: str, backend_version: str) -> dict[str, Any]:
    if sample.get("fpm_profile") is None:
        return {
            "backend": sample["backend"],
            "backend_version": backend_version,
            "system": _role_hardware_sku(sample, role),
            "systems_paths": sample_systems_paths(sample, role),
        }
    prefix = _role_prefix(role)
    return {
        "fpm_profile": sample["fpm_profile"],
        "worker_type": "aggregated" if role == "agg" else role,
        "system": _role_hardware_sku(sample, role),
        "backend": sample["backend"],
        "backend_version": backend_version,
        "attention_dp_size": int(sample[f"{prefix}attention_dp"]),
    }


def _frontend_row(sample: dict[str, Any], role: str) -> dict[str, Any] | None:
    """The measured table row a candidate's tensor-parallel width selects for `role`, if it uses one."""
    by_transport = sample.get(f"{role}_frontend_by_transport")
    if not by_transport:
        return None
    from ..config.engine import feature_transport

    tp = int(sample[f"{_role_prefix(role)}tp"])
    frontend_kind = next(iter(by_transport.values()))["frontend"]["measured_for"]["frontend"]
    transport = feature_transport(frontend_kind, tp)
    try:
        return by_transport[transport]
    except KeyError:
        raise ValueError(f"no frontend stages were resolved for feature transport {transport} (tp={tp})") from None


def sample_frontend(sample: dict[str, Any], role: str) -> dict[str, Any] | None:
    """The frontend stages a candidate's `role` runs with: its transport's measured row, or the explicit stages."""
    row = _frontend_row(sample, role)
    return row["frontend"] if row is not None else sample.get(f"{role}_frontend")


def _native_vl_engine_args(sample: dict[str, Any], role: str) -> dict[str, Any]:
    """The compiler's SGLang host-aware lowering for a sweeper candidate's `role`."""
    from ..compiler import sglang_host_engine_args
    from ..config.engine import FrontendPredictionConfig, VisionPredictionConfig

    frontend = sample_frontend(sample, role)
    vision = sample.get(f"{role}_vision")
    return sglang_host_engine_args(
        host_loop=bool(sample.get(f"{role}_host_loop")),
        vision=VisionPredictionConfig.model_validate(vision) if vision is not None else None,
        max_batched_tokens=int(sample[f"{role}_max_num_batched_tokens"]),
        frontend=FrontendPredictionConfig.model_validate(frontend) if frontend is not None else None,
    )


def build_backend_deployment(
    sample: dict[str, Any],
    *,
    backend_version: str,
    encoder: EncoderPoolSpec | None = None,
    forward_pass_estimators: Mapping[str, ForwardPassEstimatorSpec] | None = None,
) -> BackendDeploymentSpec:
    """Build the Dynamo-independent backend part of a :class:`ReplaySpec`."""
    forward_pass_estimators = dict(forward_pass_estimators or {})
    mode = sample["deployment_mode"]
    if encoder is not None and mode not in {"agg", "disagg"}:
        raise ValueError("encoder pools support only agg/disagg language deployments; AFD is unsupported")
    if sample.get("afd_roles"):
        return _build_afd_roles_deployment(sample, backend_version, forward_pass_estimators, encoder)

    common = {
        "forward_pass_estimators": forward_pass_estimators,
        "encoder": encoder,
        "deployment_mode": mode,
        "backend": sample["backend"],
        "backend_version": backend_version,
        "parallel_config": {
            key: value
            for key, value in sample.items()
            if key
            in {
                "tp",
                "pp",
                "attention_dp",
                "moe_tp",
                "moe_ep",
                "strategy",
                "replicas",
                "prefill_hardware_sku",
                "prefill_tp",
                "prefill_pp",
                "prefill_attention_dp",
                "prefill_moe_tp",
                "prefill_moe_ep",
                "prefill_strategy",
                "prefill_replicas",
                "decode_hardware_sku",
                "decode_tp",
                "decode_pp",
                "decode_attention_dp",
                "decode_moe_tp",
                "decode_moe_ep",
                "decode_strategy",
                "decode_replicas",
            }
        },
        "performance_model_metadata": {
            ("aggregated" if role == "agg" else role): _performance_model_metadata(
                sample, role, backend_version=backend_version
            )
            for role in (("agg",) if mode == "agg" else ("prefill", "decode"))
        },
    }
    for role, estimator in forward_pass_estimators.items():
        common["performance_model_metadata"]["aggregated" if role == "agg" else role] = {
            "provider": "aic",
            "config": deepcopy(estimator.config),
            "selection": deepcopy(estimator.diagnostics),
        }
    host_role = "agg" if mode == "agg" else "prefill"
    row = _frontend_row(sample, host_role)
    if row is not None:
        common["performance_model_metadata"]["aggregated" if mode == "agg" else "prefill"]["vl"] = {
            "host_profile_digest": row["digest"],
            "frontend": row["frontend"]["measured_for"]["frontend"],
        }
    if encoder is not None and encoder.native is not None:
        from ..config.epd import encoder_metadata

        common["performance_model_metadata"]["encoder"] = encoder_metadata(encoder)
    if mode == "agg":
        return BackendDeploymentSpec(
            agg_engine_args=_engine_args_payload(
                sample,
                "agg",
                backend_version=backend_version,
                forward_pass_estimator=forward_pass_estimators.get("agg"),
            ),
            num_workers=int(sample["replicas"]),
            **common,
        )
    prefill_args = _engine_args_payload(
        sample,
        "prefill",
        backend_version=backend_version,
        forward_pass_estimator=forward_pass_estimators.get("prefill"),
    )
    decode_args = _engine_args_payload(
        sample, "decode", backend_version=backend_version, forward_pass_estimator=forward_pass_estimators.get("decode")
    )
    return BackendDeploymentSpec(
        prefill_engine_args=prefill_args,
        decode_engine_args=decode_args,
        num_prefill_workers=int(sample["prefill_replicas"]),
        num_decode_workers=int(sample["decode_replicas"]),
        **common,
    )


def _build_afd_roles_deployment(sample, backend_version, estimators, encoder):
    from ..afd_config import afd_worker_runtime, afd_worker_timing
    from .afd_parallel import AFDTopology

    if encoder is not None:
        raise ValueError("AFD roles reject encoder pools")
    mode = sample["deployment_mode"]
    roles = ("aggregated",) if mode == "agg" else ("prefill", "decode")
    parallel, metadata, kwargs = {}, {}, {}
    transfer = sample.get("kv_transfer_bytes_per_token")
    if transfer == "auto" and "prefill" in sample["afd_roles"]:
        topology = sample["afd_roles"]["prefill"]
        timing = sample.get("afd_worker_settings", {}).get("prefill", {}).get("timing") or {}
        transfer = estimate_kv_bytes_per_token(
            sample["model_name"],
            tp_size=topology["a_tp_size"],
            backend=sample["backend"],
            backend_version=backend_version,
            system=topology.get("a_system") or _role_hardware_sku(sample, "prefill"),
            systems_paths=sample_systems_paths(sample, "prefill"),
            pp_size=1,
            moe_tp_size=1,
            moe_ep_size=1,  # Per-request A-replica geometry, not the F-pool width.
            kvcache_quant_mode=timing.get("kvcache_quant_mode") or sample.get("kvcache_quant_mode"),
        )
    sample = {**sample, "kv_transfer_bytes_per_token": transfer}
    for role in roles:
        legacy = "agg" if role == "aggregated" else role
        prefix = _role_prefix(legacy)
        if role in sample["afd_roles"]:
            topology = dict(sample["afd_roles"][role])
            settings = sample.get("afd_worker_settings", {}).get(role, {})
            identity = AFDTopology.from_mapping({k: v for k, v in topology.items() if k != "chunked_prefill_size"})
            parallel[role] = {"type": "afd", **identity.provenance()}
            parallel[f"{prefix}replicas"] = 1
            metadata[role] = {
                "provider": "afd",
                "measurement_required": False,
                "config": identity.provenance()["topology"],
                "provenance": identity.provenance(),
                "model": sample["model_name"],
                "hardware": sample["hardware_sku"],
                "context_length": settings.get("context_length") or sample.get("context_length"),
                "nextn": sample.get("aic_nextn") or 0,
                **{
                    k: sample[k]
                    for k in ("quant", "estimator", "nextn_accepted", "attention_backend", "moe_kernel_source")
                    if sample.get(k) is not None
                },
            }
            meta = metadata[role]
            meta.update(
                afd_worker_timing(
                    settings,
                    quant=meta.get("quant", {}),
                    estimator=meta.get("estimator", {}),
                    attention_backend=meta.get("attention_backend"),
                )
            )
            raw = {
                "afd": topology,
                "aic_model_path": sample["model_name"],
                "startup_time": settings.get("startup_seconds", 0),
                **afd_worker_runtime(settings),
            }
            if transfer is not None:
                if transfer == "auto":
                    # The source is ordinary; use its already resolved transfer geometry.
                    transfer = _engine_args_payload(
                        sample,
                        "prefill",
                        backend_version=backend_version,
                        forward_pass_estimator=estimators.get("prefill"),
                    )["kv_transfer_bytes_per_token"]
                raw["kv_transfer_bytes_per_token"] = transfer
                raw["kv_transfer_timing_mode"] = sample.get("kv_transfer_timing_mode", "destination_missing")
                if sample.get("kv_transfer_bandwidth") is not None:
                    raw["kv_transfer_bandwidth"] = sample["kv_transfer_bandwidth"]
            count = 1
        else:
            parallel.update(
                {
                    f"{prefix}{k}": sample[f"{prefix}{k}"]
                    for k in ("tp", "pp", "attention_dp", "moe_tp", "moe_ep", "strategy", "replicas")
                }
            )
            estimator = estimators.get(legacy)
            metadata[role] = (
                {"provider": "aic", "config": deepcopy(estimator.config), "selection": deepcopy(estimator.diagnostics)}
                if estimator
                else _performance_model_metadata(sample, legacy, backend_version=backend_version)
            )
            raw = _engine_args_payload(
                sample, legacy, backend_version=backend_version, forward_pass_estimator=estimator
            )
            count = int(sample[f"{prefix}replicas"])
        kwargs["agg_engine_args" if role == "aggregated" else f"{role}_engine_args"] = raw
        kwargs["num_workers" if role == "aggregated" else f"num_{role}_workers"] = count
    return BackendDeploymentSpec(
        deployment_mode=mode,
        backend=sample["backend"],
        backend_version=backend_version,
        parallel_config=parallel,
        performance_model_metadata=metadata,
        forward_pass_estimators=estimators,
        **kwargs,
    )
