# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve Kimi K3, DeepSeek V4 and Gemma 4 token/state cache geometry without loading GPU weights."""

from __future__ import annotations

import functools
from typing import Any


def estimate_state_cache(
    model_path: str,
    *,
    backend: str = "vllm",
    backend_version: str | None = None,
    system: str | None = None,
    systems_paths: str | list[str] | None = None,
    tp_size: int = 1,
    pp_size: int = 1,
    block_size: int | None = None,
    kv_bytes_per_token: int | None = None,
    kvcache_quant_mode: str | None = None,
    mamba_cache_dtype: str = "auto",
    indexer_cache_dtype: str = "auto",
    num_speculative_tokens: int = 0,
) -> dict[str, Any]:
    """Resolve the physical block size and ONE state copy per rank.

    DeepSeek V4: see ``deepseek_v4``. Block size and token bytes follow
    vLLM's allocation; ``indexer_cache_dtype`` selects its FP8 (``auto``) or
    MXFP4 indexer, and draft tokens widen each sliding window.

    Gemma 4: see ``gemma4``. Token bytes cover the global layers; the state is
    the blocks the sliding-window groups keep. ``block_size`` is vLLM's
    requested block size and the returned one is the global group's block.

    Kimi K3: see ``kimi_k3``. Uses the existing Kimi model for target-only
    token KV geometry. Draft KV and extra state copies belong to their runtime
    pools, not this one-copy size. Model configuration loading follows the
    SDK's normal model loader.

    ``block_size`` is the requested page granularity (default 64).
    It must satisfy the attention kernel's alignment. Automatic sizing follows
    the pinned vLLM KDA none/align layout and Triton MLA's 16-token minimum;
    supply a larger granularity for kernels requiring it (e.g. 128 for CUTLASS).
    The returned block size grows to fit a recurrent state. An explicit token
    byte rate overrides the model's rate, including caller-normalized geometry.

    State bytes include per-layer page padding, before pool-block rounding.
    ``num_speculative_tokens`` is metadata: it does not change a KDA copy's shape.
    """
    from ..models import _architecture_to_model_family, _get_model_info
    from .deepseek_v4 import BLOCK_SIZE, deepseek_v4_state_cache
    from .gemma4 import gemma4_state_cache
    from .kimi_k3 import kimi_k3_state_cache

    info = _get_model_info(model_path)
    family = _architecture_to_model_family(info["architecture"])
    if family not in ("KIMIK3", "DEEPSEEKV4", "GEMMA4MIX"):
        raise ValueError(
            "automatic state sizing supports Kimi K3, DeepSeek V4 and Gemma 4; supply manual state geometry"
        )
    if backend != "vllm" or pp_size != 1:
        raise ValueError("automatic state sizing requires vllm and PP=1")
    for name, value, minimum in (
        ("tp_size", tp_size, 1),
        ("pp_size", pp_size, 1),
        ("num_speculative_tokens", num_speculative_tokens, 0),
    ):
        _integer(name, value, minimum)
    if family == "DEEPSEEKV4":
        if block_size not in (None, BLOCK_SIZE):
            raise ValueError(f"vLLM's DeepSeek V4 kernels and compressor states use {BLOCK_SIZE}-token blocks")
        if kv_bytes_per_token is not None:
            raise ValueError("DeepSeek V4 token bytes follow vLLM's cache groups; leave bytes_per_token as auto")
        if kvcache_quant_mode not in (None, "fp8"):
            raise ValueError("vLLM's DeepSeek V4 FlashMLA backend stores fp8_ds_mla KV; use kvcache_quant_mode fp8")
        if mamba_cache_dtype != "auto":
            raise ValueError("mamba_cache_dtype applies to Kimi K3 only")
        # KV is replicated on every TP rank, so per-rank geometry does not depend on TP.
        return deepseek_v4_state_cache(
            info["extra_params"], indexer_cache_dtype=indexer_cache_dtype, num_speculative_tokens=num_speculative_tokens
        )
    if indexer_cache_dtype != "auto":
        raise ValueError("indexer_cache_dtype applies to DeepSeek V4 only")
    if family == "GEMMA4MIX":
        if kv_bytes_per_token is not None:
            raise ValueError("Gemma 4 token bytes follow vLLM's cache groups; leave bytes_per_token as auto")
        if mamba_cache_dtype != "auto":
            raise ValueError("mamba_cache_dtype applies to Kimi K3 only")
        if num_speculative_tokens:
            raise ValueError("Gemma 4 state sizing does not model draft tokens in the sliding window")
        _reject_kv_shared_layers(model_path)
        version = _gemma4_release(model_path, backend, backend_version, system, systems_paths)
        geometry, kv_bytes_per_element = _gemma4_sizing(model_path, backend, version, kvcache_quant_mode)
        return gemma4_state_cache(
            geometry,
            tp_size=tp_size,
            kv_bytes_per_element=kv_bytes_per_element,
            block_size=block_size,
        )
    return kimi_k3_state_cache(
        model_path,
        info,
        backend=backend,
        tp_size=tp_size,
        block_size=block_size,
        kv_bytes_per_token=kv_bytes_per_token,
        kvcache_quant_mode=kvcache_quant_mode,
        mamba_cache_dtype=mamba_cache_dtype,
        num_speculative_tokens=num_speculative_tokens,
    )


def _reject_kv_shared_layers(model_path: str) -> None:
    """vLLM gives KV-sharing layers no cache, which the parsed Gemma 4 geometry does not record."""
    from ..utils import _load_model_config_from_model_path

    raw = _load_model_config_from_model_path(model_path)
    if (raw.get("text_config") or raw).get("num_kv_shared_layers"):
        raise ValueError("Gemma 4 state sizing does not support num_kv_shared_layers; vLLM caches none for them")


def _gemma4_release(
    model_path: str,
    backend: str,
    backend_version: str | None,
    system: str | None,
    systems_paths: str | list[str] | None,
) -> str | None:
    """The release a Gemma 4 config's cache shapes are read for, as the uniform path resolves it.

    Only a config whose cache fields changed between releases (``per_layer_config``) needs
    one; an unset or aliased version then resolves on ``system`` (``kv_cache.py``'s
    ``from_model_path``). Other configs keep the requested version.
    """
    from ..utils import _load_model_config_from_model_path, gemma4_cache_requires_release
    from .kv_cache import _config_only_backend_version

    raw = _load_model_config_from_model_path(model_path)
    if not gemma4_cache_requires_release(raw.get("text_config") or raw, backend):
        return backend_version
    paths = list(systems_paths) if isinstance(systems_paths, (list, tuple)) else systems_paths
    return _config_only_backend_version(system, backend, backend_version, paths)


@functools.lru_cache(maxsize=64)
def _gemma4_sizing(
    model_path: str, backend: str, backend_version: str | None, kvcache_quant_mode: str | None
) -> tuple[Any, int]:
    """Gemma 4 geometry and bytes per cached element, as AIC's model build resolves them.

    The build resolves the cache shapes for ``backend_version``: a config that
    recent Transformers serialized keeps the global KV widths in
    ``per_layer_config``, which only a known vLLM release reads. ``None`` for
    ``kvcache_quant_mode`` takes the checkpoint's KV dtype: vLLM's
    ``--kv-cache-dtype auto`` follows the checkpoint's quantization config (an
    FP8-KV checkpoint caches FP8), and so does AIC's model build. Results are
    immutable, so a sweep reuses one build per identity.
    """
    from ..config_builders import build_model_config
    from ..models import get_model

    try:
        # Only the geometry and the dtype are read, so a one-rank build avoids parallelism checks.
        config = build_model_config(
            tp_size=1,
            pp_size=1,
            attention_dp_size=1,
            moe_tp_size=1,
            moe_ep_size=1,
            kvcache_quant_mode=kvcache_quant_mode,
        )
    except KeyError as error:
        raise ValueError(f"unsupported kvcache_quant_mode: {kvcache_quant_mode!r}") from error
    config.language_only = True
    model = get_model(model_path, config, backend, backend_version)
    mode = model.config.kvcache_quant_mode
    width = mode.value.memory
    if width not in (1, 2):
        raise ValueError(f"Gemma 4 state sizing does not support kvcache_quant_mode {mode.name!r}")
    return model.gemma4_config, int(width)


def _integer(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or not minimum <= value <= (1 << 64) - 1:
        raise ValueError(f"{name} must be an integer from {minimum} through u64 max")
