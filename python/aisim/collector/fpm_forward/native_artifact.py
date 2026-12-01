# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict reader for Dynamo PR11509 native self-benchmark rank artifacts."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os
import re
import secrets
import stat
import statistics
import sys
from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from aisim.fpm_contract import (
    FPM_BENCHMARK_RESULT_GLOB,
    FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION,
    FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSION,
    FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSIONS,
    FPM_POWER_LATENCY_GATE_EDGE_STEPS,
    FPM_POWER_LATENCY_GATE_MIN_STEPS,
    FPM_POWER_MAX_LATENCY_DRIFT_FRAC,
    FPM_POWER_MIN_WINDOW_S,
    FPM_POWER_WINDOW_REL_TOL,
)
from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS
from collector import glm53flash_attention_tokens
from collector.glm53flash_runtime_identity import BASELINE_VERSIONS

from .glm53flash_points import CHUNK_ALIGN, CONTEXT_HEADROOM, MAX_BATCH, MAX_CONTEXT, MAX_NEW
from .planner import FPMCell, GlmProducerDigests
from .types import KVWARM_STRATEGIES

if TYPE_CHECKING:
    from aisim_core.sdk.fpm_profile import FpmDeploymentProfile

logger = logging.getLogger(__name__)

COLLECTOR_PROVENANCE_FILENAME = "collector-provenance.json"
# The record, beside cell.json and raw/ of a cell folder, of the producer files that the collecting run compared the
# rank artifacts of the cell with.
PRODUCER_RECEIPT_FILENAME = "producer-receipt.json"


class _InvalidGlmMeasurement(ValueError):
    """The retained GLM measurement contradicts its raw evidence."""


@dataclass(frozen=True, slots=True)
class NativePointMeasurement:
    point: dict[str, Any]
    rank_wall_times: tuple[tuple[int, float], ...]
    # Keep native row provenance for diagnostics, without reinterpreting the
    # formal database's historical prefill kv_seed_regime contract.
    kv_seed_regime: str | None = None
    # Mean power per GPU (W) over the point's power window; None when the
    # window is unavailable, gated, or absent (schema-2 artifacts).
    power_w: float | None = None


# Distinguishes "no artifact seen yet" from a legitimately absent (legacy)
# kvwarm block during cross-rank consistency checking.
_KVWARM_UNSEEN = object()
# The value of a rank whose serving configuration holds no checkpoint evidence, so that it differs from any record.
_NO_CHECKPOINT_EVIDENCE = object()


def _validate_seed_regime(row: dict[str, Any], path: Path) -> str | None:
    regime = row.get("kv_seed_regime")
    if regime is None:
        return None  # Historical artifacts did not report a row-level regime.
    if not isinstance(regime, str) or not regime:
        raise ValueError(f"native kv_seed_regime must be a non-empty string: {path}")
    # Dynamo's _kvwarm_seed_regime reports these point-injection stamps:
    # https://github.com/ai-dynamo/dynamo/blob/b83b1d9304ebfc624709ac46db32b1b6f1ff1615/components/src/dynamo/vllm/instrumented_scheduler.py#L4721
    stamps = {
        "real_prefix": "prefill_real_seed",
        "fake_prefix": "prefill_fake_prefix",
        "real_kv": "kvwarm_real_kv",
        "fake_fallback": "kvwarm_fake_fallback",
    }
    reasons = set(row["point"].get("sample_reasons") or [])
    observed_stamps = reasons.intersection(stamps.values())
    if regime in stamps and observed_stamps != {stamps[regime]}:
        raise ValueError(f"native kv_seed_regime disagrees with point injection stamps: {path}")
    if regime in {"real_prefix", "fake_prefix"} and row["point"]["point_type"] != "prefill":
        raise ValueError(f"native prefix seed regime requires prefill: {path}")
    # Real-seed staging stamps the path before checking whether any KV needs
    # seeding; an uncached prefill can therefore retain real_prefix provenance.
    # https://github.com/ai-dynamo/dynamo/blob/b83b1d9304ebfc624709ac46db32b1b6f1ff1615/components/src/dynamo/vllm/instrumented_scheduler.py#L4298
    if regime == "fake_prefix" and row["point"]["total_kv_read_tokens"] <= 0:
        raise ValueError(f"native fake prefix seed regime requires cached prefill: {path}")
    if regime not in stamps and observed_stamps:
        raise ValueError(f"native kv_seed_regime disagrees with point injection stamps: {path}")
    return regime


def _validate_kvwarm_contract(cell: FPMCell, kvwarm: object, path: Path) -> dict[str, Any] | None:
    """Validate that engine protocol evidence matches the rendered strategy."""

    if cell.workload_kind != "decode":
        if kvwarm is not None and not isinstance(kvwarm, dict):
            raise TypeError(f"native kvwarm block is not a mapping: {path}")
        return kvwarm
    requires_warm = cell.parallel_strategy in KVWARM_STRATEGIES
    if kvwarm is None:
        if requires_warm:
            raise ValueError(
                f"native decode result lacks required KV warm-up metadata for strategy "
                f"{cell.parallel_strategy!r}: {path}"
            )
        return None
    if not isinstance(kvwarm, dict):
        raise TypeError(f"native kvwarm block is not a mapping: {path}")
    enabled = kvwarm.get("enabled")
    warm_eligible = kvwarm.get("warm_eligible")
    skip_reason = kvwarm.get("skip_reason")
    if not isinstance(enabled, bool):
        raise TypeError(f"native kvwarm.enabled must be a boolean: {path}")
    if not isinstance(warm_eligible, bool):
        raise TypeError(f"native kvwarm.warm_eligible must be a boolean: {path}")
    if warm_eligible and skip_reason is not None:
        raise ValueError(f"native warm-eligible result must not declare kvwarm.skip_reason: {path}")
    if not warm_eligible and (not isinstance(skip_reason, str) or not skip_reason):
        raise ValueError(f"native warm-ineligible result must declare a non-empty kvwarm.skip_reason: {path}")
    if requires_warm and (not enabled or not warm_eligible):
        raise ValueError(
            f"native KV warm-up protocol mismatch for strategy {cell.parallel_strategy!r}: "
            f"enabled={enabled!r}, skip_reason={skip_reason!r}: {path}"
        )
    return kvwarm


@dataclass(frozen=True, slots=True)
class NativeCollection:
    points: tuple[NativePointMeasurement, ...]
    rank_timings: tuple[tuple[int, float, float], ...]
    backend_version: str
    collector_attempt_id: str
    runtime_run_id: str
    runtime_grid_digest: str
    # Engine-reported KV warm-up envelope (warm_eligible/skip_reason/...);
    # None only for artifacts predating the kvwarm-enabled runtime.
    kvwarm_meta: dict[str, Any] | None = None
    input_provenance: dict[str, Any] | None = None
    # Envelope schema shared by every rank artifact; 3 carries power blocks.
    artifact_schema_version: int = FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSION
    # The execution mode of the producer contract that the frozen cell selected: "eager" for DeepSeek V4.1,
    # "native_graph_policy" for GLM-5.3-Flash, None for a cell without an execution identity. Readers of the
    # measurement records apply the contract's rules by this value, never by the artifact's own fields.
    execution_mode: str | None = None


def _zero_kv_prefill_sample(measurements: list[NativePointMeasurement]) -> NativePointMeasurement | None:
    """Prefer the unique ordinary sample over equivalent real-prefix path samples."""
    ordinary = [m for m in measurements if m.kv_seed_regime == "not_applicable"]
    if len(ordinary) != 1:
        return None
    sample = ordinary[0]
    if sample.point["point_type"] != "prefill" or sample.point["total_kv_read_tokens"] != 0:
        return None
    expected = {key: value for key, value in sample.point.items() if key != "benchmark_id"}
    expected["sample_reasons"] = list(expected.get("sample_reasons") or [])
    for measurement in measurements:
        if measurement is sample:
            continue
        if measurement.kv_seed_regime != "real_prefix":
            return None
        point = {key: value for key, value in measurement.point.items() if key != "benchmark_id"}
        point["sample_reasons"] = [
            reason for reason in (point.get("sample_reasons") or []) if reason != "prefill_real_seed"
        ]
        if point != expected:
            return None
    return sample


def select_native_measurements(collection: NativeCollection, *, cell_id: str) -> list[NativePointMeasurement]:
    """Select the formal per-coordinate samples from one validated attempt.

    Used by publication and by repeatability source selection, so the original
    reference timing is identical. Never combine independent repeat attempts.
    """
    # The steady-state decode policy clamps every per-sequence context below
    # the measurable minimum up to it, so several requested plan points can
    # collapse onto one achieved physical coordinate (e.g. batch=3 with
    # requested total-kv 3/4/5/6 all measure total-kv 6). Repeated samples of
    # one coordinate would violate the database's unique-key contract, so keep
    # exactly one per coordinate: the native (unclamped) sample when present,
    # otherwise the clamped sample with the lowest benchmark_id.
    # Real-prefix staging can also emit zero-KV prefill samples beside the
    # ordinary sample of the same work. Only this provenance difference is
    # consolidatable: keep the unique ordinary sample with identical remaining
    # point metadata. Other native collisions remain a hard error. Raw samples
    # stay intact; neither reduction averages timings nor selects by latency.
    grouped: dict[tuple[str, int, int, int], list[NativePointMeasurement]] = {}
    for measurement in collection.points:
        point = measurement.point
        key = (
            str(point["point_type"]),
            int(point["batch_size"]),
            int(point["total_prefill_tokens"]),
            int(point["total_kv_read_tokens"]),
        )
        grouped.setdefault(key, []).append(measurement)
    selected: list[NativePointMeasurement] = []
    dropped_clamped = 0
    dropped_zero_kv = 0
    for key, measurements in grouped.items():
        natives = [m for m in measurements if "context_clamped" not in (m.point.get("sample_reasons") or ())]
        if len(natives) > 1:
            sample = _zero_kv_prefill_sample(measurements)
            if sample is not None:
                selected.append(sample)
                dropped_zero_kv += len(measurements) - 1
                continue
            raise ValueError(
                f"conflicting FPM measurements for physical coordinate {key} in "
                f"{cell_id}: {len(natives)} unclamped samples share one key"
            )
        if natives:
            selected.append(natives[0])
        else:
            selected.append(min(measurements, key=lambda m: int(m.point["benchmark_id"])))
        dropped_clamped += len(measurements) - 1
    if dropped_clamped:
        logger.info(
            "FPM %s: consolidated %d context-clamped duplicate sample(s) onto their achieved physical coordinates",
            cell_id,
            dropped_clamped,
        )
    if dropped_zero_kv:
        logger.info(
            "FPM %s: consolidated %d zero-KV prefill provenance duplicate sample(s) onto their ordinary samples",
            cell_id,
            dropped_zero_kv,
        )

    return selected


def _validate_execution_provenance(
    cell: FPMCell, payload: dict[str, Any], path: Path, *, producer_digests: dict[str, str] | None = None
) -> dict[str, Any] | None:
    """Config-bound curves require engine evidence for execution and real input.

    The frozen cell selects the producer contract, never the artifact. The planner computes the cell's execution
    identity from the model configuration, and the cell ID and the plan hash cover it. A DeepSeek V4.1 cell accepts
    only the ``eager`` mode of its producer and a GLM-5.3-Flash cell only ``native_graph_policy``. A mode that no
    contract audits is refused, never read as one of them. ``producer_digests`` goes to the GLM-5.3-Flash check.
    """
    if not cell.execution_identity[0]:
        return None
    # The execution mode of each contract, by the Engram residency of the cell's execution identity.
    # aisim_core.sdk.fpm_identity.execution_identity gives DeepSeek V4.1 "hbm_tp_sharded" and GLM-5.3-Flash
    # "none", and every other model the legacy identity, which has no configuration hash and returned above.
    contract_modes = {"hbm_tp_sharded": "eager", "none": "native_graph_policy"}
    mode = payload.get("execution_mode")
    if mode not in contract_modes.values():
        raise ValueError(f"native execution identity cell has an unaudited execution mode: {mode!r}: {path}")
    residency = dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True))["engram_residency"]
    expected_mode = contract_modes.get(residency)
    if expected_mode is None:
        raise ValueError(f"native execution identity cell has no audited producer contract: {residency!r}: {path}")
    if mode != expected_mode:
        raise ValueError(
            f"native execution identity cell expects execution mode {expected_mode!r}, found {mode!r}: {path}"
        )
    if mode == "native_graph_policy":
        return _validate_glm_provenance(cell, payload, path, producer_digests=producer_digests)
    expected = dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True))
    if payload.get("execution_identity") != expected:
        raise ValueError(f"native execution identity differs from the frozen V4.1 cell: {path}")
    evidence = payload.get("input_provenance")
    if not isinstance(evidence, dict) or evidence.get("source") != "tokenizer_text":
        raise ValueError(f"V4.1 native result requires tokenizer-generated text provenance: {path}")
    for field in ("text_sha256", "token_ids_sha256"):
        value = evidence.get(field)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"V4.1 native result has invalid {field}: {path}")
    if cell.input_text_sha256 and evidence["text_sha256"] != cell.input_text_sha256:
        raise ValueError(f"V4.1 native input text differs from the frozen corpus: {path}")
    if not isinstance(evidence.get("tokenizer_revision"), str) or not evidence["tokenizer_revision"]:
        raise ValueError(f"V4.1 native result has no tokenizer revision: {path}")
    counts = [evidence.get(field) for field in ("token_count", "unique_token_count")]
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 2 for value in counts):
        raise ValueError(f"V4.1 native input corpus must contain multiple tokenizer-generated tokens: {path}")
    if counts[1] > counts[0]:
        raise ValueError(f"V4.1 native input corpus token counts are inconsistent: {path}")
    return evidence


def _same(value: object, expected: object) -> bool:
    """Equality that does not let 1, 1.0 and True stand in for one another."""
    return type(value) is type(expected) and value == expected


def _is_hex(value: object, digits: int) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{digits}}}", value) is not None


_GLM_RUNTIME = Path(__file__).parent / "runtime" / "glm53flash"
# The GLM producer aborts a point on its eleventh rejected repetition.
_GLM_MAX_REJECTED_REPETITIONS = 10
# The timing boundary that the GLM-5.3-Flash producer records in its rank artifacts and that its published rows carry.
GLM_TIMING_BOUNDARY = "dynamo_vllm_instrumented_scheduler_fpm_wall_time"


@functools.cache
def _glm_producer_record() -> dict[str, Any]:
    """The ``producer`` record that the supported GLM-5.3-Flash vLLM producer writes.

    The producer (``_glm_enrich`` of runtime/glm53flash/glm53flash_prefix_scheduler.py) imports Dynamo and vLLM, so the
    reader cannot import its constants. The reader keeps them here, and a test keeps them equal to the record that the
    producer writes. The vLLM version is the exact supported runtime. The two digests are those of the pin manifest and
    of the producer file that this collector ships and that a launch of this collector mounts; the producer computes
    both the same way. A receipt must match the producer files frozen before launch, or the independently pinned
    pair for receipt-v1 campaigns that predate that plan field.
    """
    return {
        "instrumentation_revision": "54960177085413259859c88bd34ed0734d4c2ea9",
        "runtime_scheduler_revision": "9abd2ef0d908c4bb323e1b8956ea76a5772a1d41",
        "runtime_distribution": "ai-dynamo 1.7.0.dev20261109",
        "real_seed_port_source": (
            "ai-dynamo/dynamo@99dae1f53e5a0534c274223ff9daa97f0b1fc2ea instrumented_scheduler._bench_realseed_*"
        ),
        "queued_metrics_port_source": (
            "ai-dynamo/dynamo@9abd2ef0d908c4bb323e1b8956ea76a5772a1d41 instrumented_scheduler._compute_queued"
        ),
        "vllm_package_version": BASELINE_VERSIONS["vllm"],
        "reviewed_scheduler_api_revision": "4ba787ec9959e566d3b587a796dff07673324da5",
        **GlmProducerDigests.from_runtime(_GLM_RUNTIME)._asdict(),
        # Version 1 names the shape of the context_policy record. Its rule is a lower bound: the runtime context is at
        # least the measured context plus the producer's headroom. The reader only requires the number to be 1; nothing
        # chooses a rule by it.
        "context_policy_version": 1,
        "warmup_repeats": 5,
        "measurement_repeats": 10,
    }


@functools.cache
def _glm_input_record(generator_version: int) -> Mapping[str, Any] | None:
    """The seeded input fields that the producer of ``generator_version`` writes, as a read-only mapping.

    This collector can draw the stream of one version only, ``GENERATOR_VERSION`` of
    collector/glm53flash_attention_tokens.py, and None is returned for any other version. The fields come in the order
    in which the reader compares them. Every caller gets the one cached mapping, which no caller can change. The
    producer draws ``MAX_CONTEXT + MAX_BATCH * REQUEST_STRIDE`` tokens with that generator, and records the digest of
    their compact JSON list and the number of distinct tokens; this function draws the same stream once in a process.
    A later generator version must keep the function of every version that a stored campaign names, or the reader
    refuses that campaign with ``input_provenance.generator_version``.
    """
    seeded = glm53flash_attention_tokens
    if generator_version != seeded.GENERATOR_VERSION:
        return None
    count = MAX_CONTEXT + MAX_BATCH * seeded.REQUEST_STRIDE
    tokens = seeded.generate(seeded.SEED, count, seeded.VOCAB_LOW, seeded.VOCAB_HIGH)
    record = {
        "generator": seeded.GENERATOR,
        "seed": seeded.SEED,
        "count": count,
        "vocab_low": seeded.VOCAB_LOW,
        "vocab_high_exclusive": seeded.VOCAB_HIGH,
        "tokenizer_json_sha256": seeded.TOKENIZER_JSON_SHA256,
        "token_ids_sha256": hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
        "unique_token_count": len(set(tokens)),
    }
    return MappingProxyType(record)


_PRODUCER_DIGEST_FIELDS = GlmProducerDigests._fields
# PR #1005's receipt-v1 producer, before collector plans recorded the producer files.
_LEGACY_GLM_RECEIPT_DIGESTS = GlmProducerDigests(
    "8255d36806bfbcd757d0265eb507b2d8e3267a348acaafcba3be0226cfeebb10",
    "848f0826e4984e573f457cfa4b3fa8277ca38152949f880c951243a97920a9de",
)
_PRODUCER_RECEIPT_SCHEMA = "aic_fpm_producer_receipt"


def _glm_contract(cell: FPMCell) -> bool:
    """Whether the cell's execution identity selects the GLM-5.3-Flash producer contract.

    The rule of ``_validate_execution_provenance``: a configuration hash, and the Engram residency ``none``.
    """
    if not cell.execution_identity[0]:
        return False
    return dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True))["engram_residency"] == "none"


def write_producer_receipt(cell: FPMCell, cell_dir: Path, *, plan_sha256: str, attempt_id: str) -> Path | None:
    """Write the producer receipt of a cell whose rank artifacts passed the strict comparison of this checkout.

    A new or recovered attempt without a receipt must match the running producer. Its digests must also match the
    plan frozen before launch. Older plans used the receipt-v1 producer. Readers can validate both after an upgrade.
    """
    if not _glm_contract(cell):
        return None
    record = _glm_producer_record()
    digests = {field: record[field] for field in _PRODUCER_DIGEST_FIELDS}
    if digests != (cell.glm_producer_digests or _LEGACY_GLM_RECEIPT_DIGESTS)._asdict():
        raise ValueError("GLM producer files differ from the producer expected for this collection plan")
    receipt = {
        "attempt_id": attempt_id,
        "cell_id": cell.cell_id,
        "plan_sha256": plan_sha256,
        "producer": digests,
        "schema_name": _PRODUCER_RECEIPT_SCHEMA,
        "schema_version": 1,
    }
    path = cell_dir / PRODUCER_RECEIPT_FILENAME
    temporary = cell_dir / f".{path.name}.{secrets.token_hex(16)}"
    # Shared campaigns use the umask to grant read and group write access to these provenance identifiers and digests.
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 & ~stat.S_IWOTH)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _producer_receipt(cell: FPMCell, raw_root: Path, *, plan_sha256: str, attempt_id: str) -> dict[str, str] | None:
    """The two producer digests of the receipt in the cell folder of ``raw_root``, or None when it holds none.

    A receipt that is no regular file, is malformed, or names another plan, cell or attempt is refused. The refusal
    names the rule that the file breaks, or the binding that differs with its actual and expected value.
    """
    path = raw_root.parent / PRODUCER_RECEIPT_FILENAME
    if not path.exists() and not path.is_symlink():
        return None

    def invalid(rule: str) -> ValueError:
        return ValueError(f"invalid producer receipt: {rule}: {path}")

    if path.is_symlink():
        raise invalid("it must be a regular file, not a symbolic link")
    if not path.is_file():
        raise invalid("it must be a regular file")
    try:
        receipt = json.loads(path.read_text())
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise invalid("it must be JSON text in UTF-8") from None
    keys = ["attempt_id", "cell_id", "plan_sha256", "producer", "schema_name", "schema_version"]
    if not isinstance(receipt, dict) or sorted(receipt) != keys:
        raise invalid(f"it must be a JSON object with exactly the keys {keys}")
    if receipt["schema_name"] != _PRODUCER_RECEIPT_SCHEMA:
        raise invalid(f"schema_name must be {_PRODUCER_RECEIPT_SCHEMA!r}")
    if type(receipt["schema_version"]) is not int or receipt["schema_version"] != 1:
        raise invalid("schema_version must be the integer 1")
    producer = receipt["producer"]
    if not isinstance(producer, dict) or sorted(producer) != sorted(_PRODUCER_DIGEST_FIELDS):
        raise invalid(f"producer must be a JSON object with exactly the keys {sorted(_PRODUCER_DIGEST_FIELDS)}")
    for field in _PRODUCER_DIGEST_FIELDS:
        if not _is_hex(producer[field], 64):
            raise invalid(f"producer.{field} must be 64 lowercase hexadecimal characters")
    for key, name, expected in (
        ("plan_sha256", "plan", plan_sha256),
        ("cell_id", "cell", cell.cell_id),
        ("attempt_id", "attempt", attempt_id),
    ):
        if receipt[key] != expected:
            raise ValueError(
                f"producer receipt names another {name}: {key} actual={receipt[key]!r} expected={expected!r}: {path}"
            )
    expected = cell.glm_producer_digests or _LEGACY_GLM_RECEIPT_DIGESTS
    if producer != expected._asdict():
        raise invalid("producer digests differ from the producer expected for this collection plan")
    return expected._asdict()


_DISPATCH_FIELDS = ("runtime_mode", "num_unpadded_tokens", "num_padded_tokens", "num_paddings")


def _valid_dispatch(receipt: object) -> bool:
    if not isinstance(receipt, dict) or receipt.get("runtime_mode") not in ("NONE", "PIECEWISE", "FULL"):
        return False
    raw, padded, extra = (receipt.get(key) for key in ("num_unpadded_tokens", "num_padded_tokens", "num_paddings"))
    return all(type(value) is int and value >= 0 for value in (raw, padded, extra)) and padded - raw == extra


def _forward_interval(timing: object, wall_time: float) -> tuple[float | None, float]:
    """Check the recorded interval in the clock domain of this rank."""
    if not isinstance(timing, dict) or timing.get("basis") not in {"schedule_to_output", "inter_output"}:
        raise ValueError("benchmark_sample has invalid timing basis")
    start, end = timing.get("start_monotonic"), timing.get("end_monotonic")
    if (
        type(end) not in {int, float}
        or not math.isfinite(end)
        or (
            start is not None
            and (
                type(start) not in {int, float}
                or not math.isfinite(start)
                or start > end
                or not math.isclose(end - start, wall_time, rel_tol=1e-9, abs_tol=1e-9)
            )
        )
    ):
        raise ValueError("benchmark_sample contradicts its local timing interval")
    return start, end


def _observed_forward(sample: dict, wall_time: float, *, glm: bool, path: Path) -> tuple[str, dict, list[str]]:
    """Validate one process-local timing interval and its recorded graph dispatch."""
    reasons = []
    timing, graph = sample.get("timing"), sample.get("cudagraph")
    start, _ = _forward_interval(timing, wall_time)
    if start is None:
        if glm:
            raise ValueError(
                f"benchmark_sample.timing.start_monotonic of a GLM-5.3-Flash producer sample must be recorded: "
                f"expected a number, found None: {path}"
            )
        reasons.append("sample timing start is unavailable")
    if not isinstance(graph, dict) or graph.get("status") not in {"observed", "unavailable"}:
        raise ValueError("benchmark_sample has invalid graph observation status")
    if glm and graph["status"] != "observed":
        raise ValueError(
            "benchmark_sample.cudagraph.status of a GLM-5.3-Flash producer sample must be observed: "
            f"expected 'observed', found {graph['status']!r}: {path}"
        )
    values = [graph.get(name) for name in _DISPATCH_FIELDS]
    if graph["status"] == "unavailable":
        if any(value is not None for value in values):
            raise ValueError("unavailable graph observation contains observed values")
        reasons.append("per-sample CUDA graph dispatch is unavailable")
    elif not _valid_dispatch(graph):
        raise ValueError("benchmark_sample has invalid observed graph dispatch or padding")
    return timing["basis"], graph, reasons


def _same_glm_dispatch(graph: dict, receipt: dict) -> bool:
    return all(_same(graph.get(key), receipt.get(key)) for key in _DISPATCH_FIELDS)


def _glm_scheduled_counts(stage: dict, path: Path) -> list[int]:
    """The producer records every positive output, even when the graph receipt is unavailable."""
    counts, receipts = stage.get("scheduled_token_counts"), stage.get("dispatches")
    if not isinstance(counts, list) or any(type(count) is not int or count <= 0 for count in counts):
        raise ValueError(f"invalid GLM scheduled token counts: {path}")
    if not isinstance(receipts, list) or len(counts) != len(receipts):
        raise ValueError(f"GLM scheduled token counts must align with dispatch receipts: {path}")
    for count, receipt in zip(counts, receipts, strict=True):
        if receipt is None:
            continue
        if not _valid_dispatch(receipt) or receipt["num_unpadded_tokens"] <= 0:
            raise ValueError(f"invalid GLM preparation dispatch receipt or padding: {path}")
        if count != receipt["num_unpadded_tokens"]:
            raise ValueError(f"GLM dispatch contradicts its scheduled token count: {path}")
    return counts


def _glm_spec_lengths(specs: object, path: Path) -> list[list[int]]:
    if not isinstance(specs, list) or any(
        not isinstance(parts, list)
        or not parts
        or any(
            not isinstance(part, list)
            or len(part) != 2
            or type(part[0]) is not int
            or part[0] < 0
            or type(part[1]) is not int
            or part[1] <= 0
            for part in parts
        )
        for parts in specs
    ):
        raise ValueError(f"invalid GLM per-request prompt specs: {path}")
    return [[part[1] for part in parts] for parts in specs]


def _glm_request_lengths(
    record: dict,
    point: dict,
    seed: dict,
    block: int | None,
    path: Path,
    balanced_decode: bool,
    context_limit: int | None,
) -> tuple[list[list[int]], list[int] | None]:
    """Reconcile the per-slot lengths the producer writes before running the seed and repetitions."""
    batch = point["batch_size"]
    decode = point["point_type"] == "decode"
    if batch > MAX_BATCH:
        raise ValueError(f"GLM request batch exceeds the producer limit of {MAX_BATCH}: {path}")
    if decode:
        if point["total_kv_read_tokens"] < 3 * batch or (
            context_limit and point["total_kv_read_tokens"] > batch * context_limit
        ):
            raise ValueError(f"GLM decode contexts exceed the producer's per-request limits: {path}")
    elif (
        not CHUNK_ALIGN * batch <= point["total_prefill_tokens"] <= MAX_NEW
        or (context_limit and point["total_kv_read_tokens"] + point["total_prefill_tokens"] > batch * context_limit)
        or point["total_prefill_tokens"] % CHUNK_ALIGN
        or point["total_kv_read_tokens"] % (block or CHUNK_ALIGN)
    ):
        raise ValueError(f"GLM prefill point exceeds the producer's size or alignment limits: {path}")
    rows = record.get("rows")
    if not isinstance(rows, dict):
        raise ValueError(f"invalid GLM per-request rows: {path}")

    def lengths(value: object, minimum: int) -> list[int]:
        if not isinstance(value, list) or len(value) != batch or any(type(n) is not int or n < minimum for n in value):
            raise ValueError(f"invalid GLM per-request lengths: {path}")
        return value

    def balanced(total: int) -> list[int]:
        common, remainder = divmod(total, batch)
        return [common + int(slot < remainder) for slot in range(batch)]

    if decode:
        contexts = lengths(rows.get("context"), 3)
        prompts = lengths(rows.get("prompt"), 2)
        if sum(contexts) != point["total_kv_read_tokens"] or prompts != [n - 1 for n in contexts]:
            raise ValueError(f"GLM decode contexts disagree with the recorded prompts or point: {path}")
        if context_limit and max(contexts) > context_limit:
            raise ValueError(f"GLM request exceeds the producer's measured context limit: {path}")
        if balanced_decode and contexts != balanced(point["total_kv_read_tokens"]):
            raise ValueError(f"GLM decode prompts disagree with the producer's default context split: {path}")
        if not _same(rows.get("measured_decode_step"), 2):
            raise ValueError(f"GLM measured decode step must follow the first lockstep decode: {path}")
        expected = [[n] for n in prompts]
        seeds = [(n - 1) // block * block for n in prompts] if block is not None else None
    else:
        prefixes = lengths(rows.get("prefix"), 0)
        fresh = lengths(rows.get("new"), 1)
        if point.get("rows") is not None:
            pairs = point["rows"]
            if not isinstance(pairs, list) or any(not isinstance(pair, list) or len(pair) != 2 for pair in pairs):
                raise ValueError(f"invalid GLM prefill point rows: {path}")
            if lengths([p[0] for p in pairs], 1) != fresh or lengths([p[1] for p in pairs], 0) != prefixes:
                raise ValueError(f"GLM request lengths disagree with the explicit prefill point rows: {path}")
        elif point.get("partition") is not None:
            raise ValueError(f"GLM prefill partition requires explicit executed rows: {path}")
        if sum(prefixes) != point["total_kv_read_tokens"] or sum(fresh) != point["total_prefill_tokens"]:
            raise ValueError(f"GLM prefill rows disagree with the point's prefix or new token totals: {path}")
        if any(n % CHUNK_ALIGN for n in fresh) or any(p % (block or CHUNK_ALIGN) for p in prefixes):
            raise ValueError(f"GLM prefill prompt specs violate the producer's request alignment: {path}")
        if point.get("rows") is None and (
            fresh != balanced(point["total_prefill_tokens"]) or prefixes != balanced(point["total_kv_read_tokens"])
        ):
            raise ValueError(f"GLM request lengths disagree with the producer's default prefill split: {path}")
        if context_limit and any(n + p > context_limit for n, p in zip(fresh, prefixes, strict=True)):
            raise ValueError(f"GLM request exceeds the producer's measured context limit: {path}")
        seeds = prefixes
        expected = [[prefix, n] if prefix else [n] for prefix, n in zip(prefixes, fresh, strict=True)]
    if "lengths" in seed:
        supplied = lengths(seed["lengths"], 0)
        if seeds is not None and seeds != supplied:
            raise ValueError(f"GLM seed lengths disagree with the recorded requests: {path}")
        seeds = supplied
    if seeds is not None and block is not None and any(n % block for n in seeds):
        raise ValueError(f"GLM seed lengths must be aligned to the hash block: {path}")
    if "specs" in seed:
        segments = _glm_spec_lengths(seed["specs"], path)
        if any(len(parts) != 1 for parts in segments) or (
            seeds is not None
            and seed["specs"] != [[[131 * slot + 17 * point["benchmark_id"], n]] for slot, n in enumerate(seeds) if n]
        ):
            raise ValueError(f"GLM seed prompt specs disagree with the seed lengths or slot offsets: {path}")
    return expected, seeds


def _glm_attempt_specs(
    stage: dict,
    point: dict,
    expected: list[list[int]],
    seed: dict,
    seeds: list[int] | None,
    path: Path,
) -> None:
    parts = stage.get("prompt_specs")
    if _glm_spec_lengths(parts, path) != expected:
        raise ValueError(f"GLM prompt specs disagree with the recorded per-request lengths: {path}")
    salts = stage.get("salts")
    if not isinstance(salts, list) or len(salts) != len(expected) or not all(isinstance(salt, str) for salt in salts):
        raise ValueError(f"GLM cache salts do not match the recorded request slots: {path}")
    if point["point_type"] == "decode" and any(
        segments[0][0] != 131 * slot + 17 * point["benchmark_id"] for slot, segments in enumerate(parts)
    ):
        raise ValueError(f"GLM decode prompt rotation disagrees with its recorded slot: {path}")
    if point["point_type"] == "prefill" and type(stage.get("attempt")) is int:
        attempt = stage["attempt"]
        for slot, segments in enumerate(parts):
            if len(segments) == 2:
                (base, prefix), (suffix, _) = segments
                if suffix != base + prefix + 1 + 7 * (attempt + 1):
                    raise ValueError(f"GLM prefill suffix rotation disagrees with its recorded attempt: {path}")
            else:
                # The producer rotates an unseeded prompt and gives it a slot- and attempt-specific cache salt.
                base = 131 * slot + 17 * point["benchmark_id"]
                salt_suffix = f"-p{point['benchmark_id']}-s{slot}-r{attempt}"
                namespace = salts[slot].removesuffix(salt_suffix)
                if segments[0][0] != base + 53 * attempt or not namespace or namespace == salts[slot]:
                    raise ValueError(
                        f"GLM cold prefill rotation or cache salt disagrees with its recorded attempt: {path}"
                    )
                if "request_ids" in stage:
                    ids = stage["request_ids"]
                    stem = f"{namespace}-r{attempt}-"
                    if not (
                        isinstance(ids, list)
                        and len(ids) == len(parts)
                        and isinstance(ids[slot], str)
                        and ids[slot].startswith(stem)
                        and ids[slot][len(stem) :].isdecimal()
                    ):
                        raise ValueError(f"GLM cold prefill cache salt disagrees with its recorded request: {path}")
    if seeds is None:
        return
    slots = [i for i, n in enumerate(seeds) if n]
    if "specs" in seed and any(
        parts[slot][0][0] != seeded[0][0] for slot, seeded in zip(slots, seed["specs"], strict=True)
    ):
        raise ValueError(f"GLM prompt rotation disagrees with its seeded prefix: {path}")
    if "request_ids" not in seed:
        return
    ids = seed["request_ids"]
    if not isinstance(ids, list) or len(ids) != len(slots):
        raise ValueError(f"GLM cache salts do not match the seeded request slots: {path}")
    if not ids:
        return
    namespace, _, sequence = ids[0].rpartition("-seed-") if isinstance(ids[0], str) else ("", "", "")
    if not namespace or not sequence.isascii() or not sequence.isdecimal():
        raise ValueError(f"invalid GLM seed request IDs: {path}")
    # One injector allocates consecutive request IDs, first for the seed and then for each full attempt.
    first = int(sequence)
    if ids != [f"{namespace}-seed-{first + index}" for index in range(len(ids))]:
        raise ValueError(f"GLM seed request IDs disagree with the injected slot order: {path}")
    attempt = stage.get("attempt")
    for slot, length in enumerate(seeds):
        salt = f"{namespace}-p{point['benchmark_id']}-s{slot}"
        if point["point_type"] == "prefill" and not length:
            salt += f"-r{attempt}"
        if salts[slot] != salt:
            raise ValueError(f"GLM cache salt disagrees with its seeded prefix: {path}")
    if "request_ids" in stage and type(attempt) is int:
        start = first + len(ids) + attempt * len(seeds)
        if stage["request_ids"] != [f"{namespace}-r{attempt}-{start + slot}" for slot in range(len(seeds))]:
            raise ValueError(f"GLM repetition request IDs disagree with its seed and slot order: {path}")
    if "started_unix_ns" in stage and (
        type(stage["started_unix_ns"]) is not int or stage["started_unix_ns"] < seed["completed_unix_ns"]
    ):
        raise ValueError(f"GLM repetition start contradicts its recorded seed completion: {path}")


def _glm_prefill_routes_fit(parents: list[Counter[int]], available: dict[int, int], destinations: list[int]) -> bool:
    """Route one unit per destination to an eligible start without exceeding any recorded chunk count."""
    remaining = [edges.copy() for edges in parents]
    for destination in destinations:
        # A reverse edge lets a previous prompt use a different route to free a slot for this one.
        queue = [destination]
        previous: dict[int, int | None] = {destination: None}
        for node in queue:
            if available.get(node, 0):
                available[node] -= 1
                break
            for parent, count in remaining[node].items():
                if count and parent not in previous:
                    previous[parent] = node
                    queue.append(parent)
        else:
            return False
        while (child := previous[node]) is not None:
            remaining[child][node] -= 1
            remaining[node][child] += 1
            node = child
    return True


def _glm_prefill_starts_match(
    chunks: list[list[list[int]]], initial: Counter[int], requests: list[tuple[int, int]]
) -> bool:
    """Each recorded prompt must have its own reachable start within its cached prefix."""
    if all(start <= prefix or start >= end for end, prefix in requests for start in initial):
        return True

    # A node identifies a starting offset or a meeting of previously distinct routes. A single route
    # may continue through any number of chunks. Only a meeting introduces another choice of origin.
    live = {start: [node] * count for node, (start, count) in enumerate(initial.items())}
    origins = [{start} for start in initial]
    parents: list[Counter[int]] = [Counter() for _ in initial]
    for step in chunks:
        arrivals: dict[int, list[int]] = {}
        for start, size in step:
            arrivals.setdefault(start + size, []).append(live[start].pop())
            if not live[start]:
                del live[start]
        # Chunks recorded in the same scheduler step cannot continue each other.
        for end, arriving in arrivals.items():
            routes = live.setdefault(end, [])
            routes.extend(arriving)
            if any(route != routes[0] for route in routes[1:]):
                incoming = Counter(routes)
                live[end] = [len(parents)] * len(routes)
                parents.append(incoming)
                origins.append(set().union(*(origins[node] for node in incoming)))

    # Match individual starts, including repeated offsets, to the at-most-32 prompt slots.
    starts = list(initial.elements())
    candidates = [
        [index for index, start in enumerate(starts) if start <= prefix and start in origins[live[end][0]]]
        for end, prefix in requests
    ]
    matched = {}

    def assign(slot: int, seen: set[int]) -> bool:
        for index in candidates[slot]:
            if index in seen:
                continue
            seen.add(index)
            if index not in matched or assign(matched[index], seen):
                matched[index] = slot
                return True
        return False

    if not all(assign(slot, set()) for slot in range(len(requests))):
        return False
    # Several eligible starts can reach an endpoint through the same single chunk. For each prefix
    # limit, the prompts requiring it must also fit on distinct routes from starts within that limit.
    # Check the limits independently because the archived chunks omit request identities.
    if len(parents) > len(initial):
        for limit in {prefix for _, prefix in requests if prefix < max(initial)}:
            destinations = [live[end][0] for end, prefix in requests if prefix <= limit]
            available = {node: count for node, (start, count) in enumerate(initial.items()) if start <= limit}
            if len(destinations) > 1 and not _glm_prefill_routes_fit(parents, available, destinations):
                return False
    return True


def _validate_glm_chunks(
    stage: dict,
    path: Path,
    point: dict,
    *,
    counts: list[int] | None = None,
    seed: bool = False,
    expected: list[list[int]],
    seeds: list[int] | None = None,
    block: int | None = None,
) -> list[tuple[int, int]]:
    if "prefill_chunks" not in stage:
        raise ValueError(f"native GLM-5.3-Flash completed stage lacks prefill_chunks: {path}")
    chunks = stage["prefill_chunks"]
    if not isinstance(chunks, list) or any(
        not isinstance(step, list)
        or not step
        or any(
            not isinstance(chunk, list)
            or len(chunk) != 2
            or type(chunk[0]) is not int
            or chunk[0] < 0
            or chunk[0] % CHUNK_ALIGN
            or type(chunk[1]) is not int
            or chunk[1] <= 0
            for chunk in step
        )
        for step in chunks
    ):
        raise ValueError(f"native GLM-5.3-Flash prefill_chunks require aligned starts and positive lengths: {path}")

    # The compact records omit request IDs and empty scheduler steps.
    limits = sorted((seeds or []) if seed else (sum(parts) for parts in expected), reverse=True)
    accepted_decode = point["point_type"] == "decode" and "repetition" in stage
    chunk_totals = []
    for step in chunks:
        ends = sorted((start + tokens for start, tokens in step), reverse=True)
        if len(step) > len(limits) or any(end > limit for end, limit in zip(ends, limits, strict=False)):
            raise ValueError(f"native GLM-5.3-Flash prefill chunk exceeds the recorded prompt: {path}")
        chunk_totals.append(sum(tokens for _, tokens in step))

    minimums = chunk_totals.copy()
    maximums = (
        chunk_totals
        if accepted_decode
        else [total + point["batch_size"] - len(step) for total, step in zip(chunk_totals, chunks, strict=True)]
    )
    if point["point_type"] == "prefill" and "fpms" in stage:
        # The producer records one FPM for every forward with prefill requests, including rejected attempts.
        fpms = stage["fpms"]
        if not isinstance(fpms, list) or len(fpms) != len(chunks):
            raise ValueError(f"GLM prefill chunk steps must match the recorded prefill forwards: {path}")
        for pos, (step, total, fpm) in enumerate(zip(chunks, chunk_totals, fpms, strict=True)):
            scheduled = fpm.get("scheduled_requests") if isinstance(fpm, dict) else None
            if not isinstance(scheduled, dict) or not all(
                (
                    _same(scheduled.get("num_prefill_requests"), len(step)),
                    _same(scheduled.get("sum_prefill_kv_tokens"), sum(start for start, _ in step)),
                    _same(scheduled.get("sum_prefill_tokens"), total),
                )
            ):
                raise ValueError(
                    f"GLM prefill chunks disagree with the prefix or new tokens read by that forward: {path}"
                )
            decodes = scheduled.get("num_decode_requests")
            if type(decodes) is not int or not 0 <= decodes <= point["batch_size"] - len(step):
                raise ValueError(f"GLM prefill forward has an invalid count of decode requests: {path}")
            minimums[pos] = maximums[pos] = total + decodes

    bounds = list(zip(minimums, maximums, strict=True))
    # The caller removed both pure-decode outputs of an accepted decode attempt.
    if (
        counts is not None
        and (point["point_type"] == "prefill" or "repetition" in stage)
        and (
            len(counts) != len(chunks)
            or any(not low <= count <= high for count, (low, high) in zip(counts, bounds, strict=False))
        )
    ):
        raise ValueError(f"native GLM-5.3-Flash prefill chunk contradicts the scheduled token counts: {path}")

    if accepted_decode or "rejection_reason" in stage or seed:
        # Offsets are anonymous. At each offset count how many ends could continue in a later step.
        # A matching start can also be another request's cache hit at a completed prompt length.
        ends: Counter[int] = Counter()
        initial: Counter[int] = Counter()
        continuations: Counter[int] = Counter()
        for step in chunks:
            starts = Counter(start for start, _ in step)
            initial.update(starts - ends)
            continuations.update(starts & ends)
            ends -= starts
            ends.update(start + count for start, count in step)
        terminals = Counter(n for n in limits if n)
        if not ends <= terminals <= ends + continuations:
            raise ValueError(f"GLM preparation chunks must finish the prompts recorded for this stage: {path}")
        initial.update(terminals - ends)
        if seed and any(initial):
            raise ValueError(f"GLM seed chunks must start each fresh prompt at zero and continue it: {path}")
        if not seed and (
            (block is not None and any(start % block for start in initial))
            or (
                seeds is not None
                and any(
                    start > available
                    for start, available in zip(
                        sorted(initial.elements(), reverse=True), sorted(seeds, reverse=True), strict=False
                    )
                )
            )
        ):
            raise ValueError(f"GLM initial chunk exceeds or misaligns the available cached prefix: {path}")
        if not seed and seeds is not None and point["point_type"] == "prefill":
            requests = [(sum(parts), prefix) for parts, prefix in zip(expected, seeds, strict=True)]
            if not _glm_prefill_starts_match(chunks, initial, requests):
                raise ValueError(f"GLM prefill chunks cannot match each prompt to its available cached prefix: {path}")
    elif point["point_type"] == "prefill" and "repetition" in stage:
        requested = Counter((parts[-2] if len(parts) > 1 else 0, parts[-1]) for parts in expected)
        if len(chunks) != 1 or Counter(tuple(part) for part in chunks[0]) != requested:
            raise ValueError(f"GLM prefill chunks disagree with the recorded per-request prefix or new tokens: {path}")

    return bounds


def _glm_decode_context_possible(prompts: list[int], count: int, total: int, *, first_step: bool = False) -> bool:
    """Each of these distinct requests reads its prompt length or that length plus one."""
    return _glm_subset_sum_possible(prompts, count, total if first_step else total - count, total)


def _glm_subset_sum_possible(prompts: list[int], count: int, low: int, high: int) -> bool:
    if high < sum(prompts[:count]) or low > sum(prompts[-count:]):
        return False
    if count == len(prompts) or prompts[-1] - prompts[0] <= 1:
        return True
    if count == 1:
        return any(low <= prompt <= high for prompt in prompts)
    # Match subset sums on two halves of the producer's at-most-32-request batch.
    middle = len(prompts) // 2
    for left_count in range(max(0, count - (len(prompts) - middle)), min(count, middle) + 1):
        right = sorted(map(sum, combinations(prompts[middle:], count - left_count)))
        for left in combinations(prompts[:middle], left_count):
            subtotal = sum(left)
            position = bisect_left(right, low - subtotal)
            if position < len(right) and right[position] <= high - subtotal:
                return True
    return False


def _glm_observed_variances(fpm: dict, path: Path) -> None:
    """The scheduled metrics are native evidence. Older records can omit queue observations."""
    for name in ("scheduled_requests", "queued_requests"):
        if name == "queued_requests" and name not in fpm:
            continue
        metrics = fpm.get(name)
        if not isinstance(metrics, dict):
            raise ValueError(f"invalid GLM {name} observations: {path}")
        for count_key, field in (
            ("num_prefill_requests", "var_prefill_length"),
            ("num_decode_requests", "var_decode_kv_tokens"),
        ):
            if name == "queued_requests" and field not in metrics:
                continue
            count, value = metrics.get(count_key), metrics.get(field)
            if (
                type(value) not in (int, float)
                or not 0 <= value <= sys.float_info.max
                or (count_key in metrics and (type(count) is not int or count < 0 or (count <= 1 and value != 0)))
            ):
                raise ValueError(f"GLM {name}.{field} contradicts its request count or population variance: {path}")


def _glm_variance_possible(
    prompts: list[int], count: int, variance: float, *, total: int | None = None, advance: bool = False
) -> bool:
    """Prefill measures full prompts. Each decode request reads its prompt or one additional token."""
    span = prompts[-1] - prompts[0] + int(advance)
    upper_bound = span**2 / 4
    if total is not None:
        upper_bound = (count * (prompts[-1] + int(advance)) - total) * (total - count * prompts[0]) / count**2
    if variance > upper_bound * (1 + 1e-9):
        return False
    if variance == 0:
        if total is None:
            return max(Counter(prompts).values()) >= count
        value, remainder = divmod(total, count)
        return remainder == 0 and prompts.count(value) + (prompts.count(value - 1) if advance else 0) >= count
    if count == 1:
        return False
    distinct = len(set(prompts))
    if min(count, len(prompts) - count) <= 2:
        groups = combinations(prompts, count)
    elif distinct <= 2:
        low, high = prompts[0], prompts[-1]
        least = max(0, count - prompts.count(low))
        most = min(count, prompts.count(high)) if low != high else 0
        groups = ((low,) * (count - n) + (high,) * n for n in range(least, most + 1))
    else:
        # The archive omits request IDs for chunks. Avoid enumerating large anonymous subsets.
        if not advance:
            # A minimum-variance subset is consecutive in sorted prompt order. Scan its windows in linear time;
            # integer sums keep the bound exact even when the prompts share a large cached prefix.
            window_sum = sum(prompts[:count])
            window_squares = sum(p * p for p in prompts[:count])
            minimum = count * window_squares - window_sum**2
            for previous, following in zip(prompts, prompts[count:], strict=False):
                window_sum += following - previous
                window_squares += following**2 - previous**2
                minimum = min(minimum, count * window_squares - window_sum**2)
            lower_bound = minimum / count**2
            if variance < lower_bound and not math.isclose(variance, lower_bound, rel_tol=1e-9):
                return False
        return True
    for group in groups:
        original = sum(group)
        observed_total = original if total is None else total
        advanced = observed_total - original
        if not 0 <= advanced <= (count if advance else 0):
            continue
        # Advancing a request of length p adds 2*p + 1 to the sum of squares.
        base = count * (sum(p * p for p in group) + advanced) - observed_total**2
        lower, upper = sum(group[:advanced]), sum(group[count - advanced :])
        if lower == upper:
            shifts = (lower,)
        elif len(set(group)) == 2:
            shifts = range(lower, upper + 1, group[-1] - group[0])
        elif min(advanced, count - advanced) <= 2:
            shifts = map(sum, combinations(group, advanced))
        elif count == len(prompts):
            # For a known full batch the reported variance determines the sum of the advanced prompts.
            target = (variance * count**2 - base) / (2 * count)
            margin = variance * 1e-9 * count
            nearby = range(max(lower, math.floor(target - margin) - 1), min(upper, math.ceil(target + margin) + 1) + 1)
            sums = [s for s in nearby if math.isclose(variance, (base + 2 * count * s) / count**2, rel_tol=1e-9)]
            if sums and _glm_subset_sum_possible(prompts, advanced, sums[0], sums[-1]):
                return True
            continue
        else:
            # Which requests advanced is also anonymous. Their smallest and largest sums bound the variance.
            low_var, high_var = ((base + 2 * count * s) / count**2 for s in (lower, upper))
            if low_var <= variance <= high_var or any(
                math.isclose(variance, v, rel_tol=1e-9) for v in (low_var, high_var)
            ):
                return True
            continue
        if any(math.isclose(variance, (base + 2 * count * shift) / count**2, rel_tol=1e-9) for shift in shifts):
            return True
    return False


def _validate_glm_rejected_outputs(
    stage: dict,
    path: Path,
    point: dict,
    counts: list[int],
    chunks: list[tuple[int, int]],
    specs: list[list[int]],
) -> set[int | None]:
    """Match the producer's ordered FPMs and prefill chunks to the same positive scheduler outputs."""
    events = []
    decode = point["point_type"] == "decode"
    prompts = sorted(sum(parts) for parts in specs)
    available_contexts = Counter(p + step for p in prompts for step in (0, 1)) if decode else Counter()
    remaining = 2 * point["batch_size"]
    if decode and sum(counts) - sum(low for low, _ in chunks) != remaining:
        raise ValueError(
            f"GLM rejected decode must contain two decode tokens per request across all dispatches: {path}"
        )
    if not isinstance(stage.get("fpms"), list):
        raise ValueError(f"invalid GLM rejected forwards: {path}")
    all_advanced = False
    for fpm in stage["fpms"]:
        scheduled = fpm.get("scheduled_requests") if isinstance(fpm, dict) else None
        if not isinstance(scheduled, dict):
            raise ValueError(f"GLM rejected forward lacks its scheduled requests: {path}")
        prefills, decodes, fresh = (
            scheduled.get(k) for k in ("num_prefill_requests", "num_decode_requests", "sum_prefill_tokens")
        )
        if (
            any(type(n) is not int or n < 0 for n in (prefills, decodes, fresh))
            or not 0 < prefills + decodes <= point["batch_size"]
            or (prefills == 0) != decode
            or (fresh == 0) != decode
        ):
            raise ValueError(f"GLM rejected forward contradicts its recorded phase or scheduled requests: {path}")
        _glm_observed_variances(fpm, path)
        remaining -= decodes
        if decode:
            if remaining < 0:
                raise ValueError(f"GLM rejected forward contradicts its request count: {path}")
            # Each request gets two pure or mixed decode steps, reading p or p+1 cached tokens.
            context = scheduled.get("sum_decode_kv_tokens")
            if type(context) is not int:
                raise ValueError(f"GLM rejected decode context contradicts the recorded prompts: {path}")
            base_total = context - decodes if all_advanced else context
            if not _glm_decode_context_possible(prompts, decodes, base_total, first_step=all_advanced):
                raise ValueError(f"GLM rejected decode context contradicts the recorded prompts: {path}")
            if not _glm_variance_possible(
                prompts, decodes, scheduled["var_decode_kv_tokens"], total=base_total, advance=not all_advanced
            ):
                raise ValueError(f"GLM rejected decode variance contradicts its recorded prompts and context: {path}")
            # After a full-batch decode, every request that can still run is on its second decode step.
            all_advanced = all_advanced or decodes == len(prompts)
            if prompts[0] == prompts[-1]:
                advanced = context - decodes * prompts[0]
                available_contexts[prompts[0]] -= decodes - advanced
                available_contexts[prompts[0] + 1] -= advanced
            elif decodes == 1:
                available_contexts[context] -= 1
            elif decodes == len(prompts) and context in (sum(prompts), sum(prompts) + decodes):
                offset = int(context != sum(prompts))
                available_contexts.subtract(p + offset for p in prompts)
            if any(value < 0 for value in available_contexts.values()):
                raise ValueError(f"GLM rejected decode contexts contradict the remaining request steps: {path}")
        elif not _glm_variance_possible(prompts, prefills, scheduled["var_prefill_length"]):
            raise ValueError(f"GLM rejected prefill variance contradicts the recorded prompt lengths: {path}")
        tokens = fresh + decodes
        sample = fpm.get("benchmark_sample")
        graph = sample.get("cudagraph") if isinstance(sample, dict) else None
        if graph is not None and (
            not isinstance(graph, dict) or graph.get("status") not in ("observed", "unavailable")
        ):
            raise ValueError(f"invalid GLM rejected forward graph observation: {path}")
        observed = graph if graph is not None and graph["status"] == "observed" else None
        if graph is not None and observed is None and any(graph.get(key) is not None for key in _DISPATCH_FIELDS):
            raise ValueError(f"GLM unavailable rejected forward dispatch contains observed values: {path}")
        if observed is not None and (not _valid_dispatch(observed) or observed["num_unpadded_tokens"] != tokens):
            raise ValueError(f"GLM rejected forward contradicts its dispatch or scheduled token count: {path}")
        forward = sample.get("forward_index") if isinstance(sample, dict) else None
        events.append((tokens, graph, forward))
    receipts = stage["dispatches"]
    last_full = max((i for i, (tokens, _, _) in enumerate(events) if tokens == len(prompts)), default=-1)
    completed_prompts = [0]
    if decode:
        # A decode request needs a prompt endpoint in an earlier preparation output. The chunks omit request IDs;
        # cap each endpoint by the number of prompts of that length, including when a prompt spans several chunks.
        pending = Counter(prompts)
        for step in stage["prefill_chunks"]:
            pending -= Counter(start + size for start, size in step)
            completed_prompts.append(len(prompts) - pending.total())

    def matches(event: int, output: int) -> bool:
        if event >= len(events):
            return False
        tokens, graph, _ = events[event]
        if counts[output] != tokens:
            return False
        if decode and tokens > completed_prompts[output - event]:
            return False
        # A later full-batch decode needs every request still alive. Earlier decodes can only be first steps.
        # At the first pure forward, earlier chunks that spent every token also leave every request unadvanced.
        if decode and (
            event < last_full
            or (event == 0 and all(count == low for count, (low, _) in zip(counts[:output], chunks, strict=False)))
        ):
            scheduled = stage["fpms"][event]["scheduled_requests"]
            context = scheduled["sum_decode_kv_tokens"]
            if not _glm_decode_context_possible(
                prompts, tokens, context, first_step=True
            ) or not _glm_variance_possible(prompts, tokens, scheduled["var_decode_kv_tokens"], total=context):
                return False
        if graph is None:
            return True
        receipt = receipts[output]
        if graph["status"] == "unavailable":
            return receipt is None
        return receipt is not None and _same_glm_dispatch(graph, receipt)

    if not decode:
        # A one-token prefill request has one FPM for every positive scheduler output.
        indices = {forward - i for i, (_, _, forward) in enumerate(events) if type(forward) is int}
        if (
            len(events) != len(counts)
            or any(not matches(i, i) for i in range(len(counts)))
            or (len(indices) > 1 or any(start < 0 for start in indices))
        ):
            raise ValueError(f"GLM rejected prefill forward contradicts its dispatch: {path}")
        return indices or {None}

    # Each positive output is either a prefill/mixed step (one chunk list), or pure decode
    # (one FPM). Equal token counts can make the ordering ambiguous, especially with a missing receipt.
    positions = {(0, None)}
    for output, count in enumerate(counts):
        following = set()
        for chunk, offset in positions:
            event = output - chunk
            if matches(event, output):
                forward = events[event][2]
                base = forward - output if type(forward) is int else offset
                if (base is None or base >= 0) and (offset is None or base == offset):
                    following.add((chunk, base))
            if chunk < len(chunks) and chunks[chunk][0] <= count <= chunks[chunk][1]:
                following.add((chunk + 1, offset))
        positions = following
    starts = {offset for chunk, offset in positions if chunk == len(chunks)}
    if len(counts) != len(chunks) + len(events) or not starts:
        raise ValueError(
            f"GLM rejected decode forwards or chunks contradict their dispatches or scheduled token counts: {path}"
        )
    return starts


def _glm_rejection_reason(attempt: dict, point: dict) -> str | None:
    """Replay the sealed scheduler's rejection of real-KV forwards in its original order."""
    forwards = attempt["fpms"]
    prefill = point["point_type"] == "prefill"
    wanted = 1 if prefill else 2
    if len(forwards) != wanted:
        return f"recorded {len(forwards)} native FPMs, expected {wanted}"
    last = forwards[-1]["scheduled_requests"]
    if last.get("num_prefill_requests" if prefill else "num_decode_requests") != point["batch_size"]:
        return "measured_batch_size_mismatch"
    if prefill:
        if last.get("sum_prefill_tokens") != point["total_prefill_tokens"]:
            return "measured_prefill_tokens_mismatch"
        if type(last.get("sum_prefill_kv_tokens")) is not int or last["sum_prefill_kv_tokens"] < 0:
            raise ValueError("GLM rejected forward lacks its measured prefill KV token count")
        if last["sum_prefill_kv_tokens"] != point["total_kv_read_tokens"]:
            return "measured_kv_read_mismatch"
        if last["num_decode_requests"]:
            return "measured prefill step is mixed with decode"
    else:
        if type(last.get("sum_decode_kv_tokens")) is not int or last["sum_decode_kv_tokens"] < 0:
            raise ValueError("GLM rejected forward lacks its measured decode context")
        if last["sum_decode_kv_tokens"] != point["total_kv_read_tokens"]:
            return "measured_decode_context_mismatch"
        first = forwards[0]["scheduled_requests"]
        if type(first.get("sum_decode_kv_tokens")) is not int or first["sum_decode_kv_tokens"] < 0:
            raise ValueError("GLM rejected forward lacks its first decode context")
        if (
            first.get("num_decode_requests") != point["batch_size"]
            or first.get("sum_decode_kv_tokens") != point["total_kv_read_tokens"] - point["batch_size"]
        ):
            return "first decode step is not the all-B lockstep step"
    if any(receipt is None for receipt in attempt["dispatches"][-wanted:]):
        return "missing actual graph dispatch receipt"
    return None


def _glm_discarded_forwards(
    attempt: dict, point: dict, rank: object, path: Path
) -> list[tuple[int, float | None, float, str]]:
    """Collect each discarded model-runner output in its rank's sequence and monotonic clock."""
    benchmark_id = point["benchmark_id"]
    error = f"native GLM-5.3-Flash result lacks valid repetition_evidence for benchmark_id={benchmark_id}"
    observations = []
    for step, fpm in enumerate(attempt.get("fpms", [])):
        sample = fpm.get("benchmark_sample")
        if not (
            isinstance(sample, dict)
            and {"dp_rank", "counter_id", "wall_time"} <= fpm.keys()
            and {"forward_index", "sample_index", "timing", "cudagraph"} <= sample.keys()
            and isinstance(sample["timing"], dict)
            and "start_monotonic" in sample["timing"]
        ):
            raise ValueError(f"{error}: discarded forward lacks its recorded identity or timing: {path}")
        if (
            not _same(fpm["dp_rank"], rank)
            or not _same(fpm["counter_id"], benchmark_id)
            or not _same(sample["sample_index"], step)
            or type(sample["forward_index"]) is not int
            or not isinstance(sample["cudagraph"], dict)
        ):
            raise ValueError(f"{error}: discarded forward disagrees with its rank, point or sample index: {path}")
        wall = fpm["wall_time"]
        if type(wall) not in (int, float) or not math.isfinite(wall) or wall < 0:
            raise ValueError(f"{error}: discarded forward lacks a valid wall time: {path}")
        timing = sample["timing"]
        start, completion = _forward_interval(timing, wall)
        if start is None and (timing["basis"] != "schedule_to_output" or wall != 0):
            raise ValueError(f"{error}: discarded forward lacks the clock required by its measured interval: {path}")
        if timing["basis"] == "inter_output" and (point["point_type"] == "prefill" or step == 0):
            raise ValueError(f"{error}: discarded forward has an invalid timing basis for its phase or step: {path}")
        observations.append((sample["forward_index"], start, completion, timing["basis"]))
    return observations


def _validate_glm_repetitions(
    record: dict[str, Any],
    row: dict[str, Any],
    rank: object,
    producer: dict[str, Any],
    path: Path,
    previous: tuple[int, float] = (-1, -math.inf),
    block: int | None = None,
    *,
    balanced_decode: bool = False,
    context_limit: int | None = None,
) -> tuple[int, float]:
    """Verify the accepted forwards and match the measured forwards to the saved rank samples."""
    point = row["point"]
    repetitions = record.get("repetitions")
    warmups, measured = producer["warmup_repeats"], producer["measurement_repeats"]
    error = f"native GLM-5.3-Flash result lacks valid repetition_evidence for benchmark_id={point['benchmark_id']}"
    if (
        record.get("point_type") != point.get("point_type")
        or not isinstance(repetitions, list)
        or len(repetitions) != warmups + measured
    ):
        raise ValueError(f"{error}: expected {warmups} warmups and {measured} measurements: {path}")
    retained = row.get("fpms")
    measurement = (
        retained[0].get("benchmark_measurement")
        if isinstance(retained, list) and len(retained) == 1 and isinstance(retained[0], dict)
        else None
    )
    raw = measurement.get("raw_fpms") if isinstance(measurement, dict) else None
    if not isinstance(raw, list) or len(raw) != measured:
        raise ValueError(f"{error}: expected {measured} saved raw samples: {path}")
    scheduled = _expected_scheduled(point)
    steps = [scheduled]
    if point["point_type"] == "decode":
        # The first decode advances every request by one token before the measured step.
        steps.insert(0, {**scheduled, "sum_decode_kv_tokens": scheduled["sum_decode_kv_tokens"] - point["batch_size"]})
    seed = record.get("seed", {})
    if not isinstance(seed, dict):
        raise ValueError(f"{error}: invalid prefix seed evidence: {path}")
    expected_specs, seeds = _glm_request_lengths(record, point, seed, block, path, balanced_decode, context_limit)
    # The writer skips the seed stage when no request has a prefix to seed.
    start = seed.get("started_unix_ns")
    if "started_unix_ns" in seed and (type(start) is not int or start <= 0):
        raise ValueError(f"{error}: invalid prefix seed start: {path}")
    if seeds and any(seeds):
        end = seed.get("completed_unix_ns")
        if (
            not {"lengths", "specs", "request_ids", "prefill_chunks"} <= seed.keys()
            or start is None
            or type(end) is not int
            or end < start
        ):
            raise ValueError(f"{error}: positive prefix seed lacks its recorded requests or completion: {path}")
    if "prefill_chunks" in seed or "completed_unix_ns" in seed:
        if seeds is not None and not any(seeds):
            raise ValueError(f"{error}: zero-length prefix seed claims a completed preparation stage: {path}")
        _validate_glm_chunks(seed, path, point, expected=expected_specs, seed=True, seeds=seeds)
    rejected = record.get("rejected_repetitions", [])
    if not isinstance(rejected, list) or any(not isinstance(attempt, dict) for attempt in rejected):
        raise ValueError(f"{error}: invalid rejected repetitions: {path}")
    discarded_forwards = {}
    for attempt in rejected:
        counts = _glm_scheduled_counts(attempt, path)
        _glm_attempt_specs(attempt, point, expected_specs, seed, seeds, path)
        chunks = _validate_glm_chunks(
            attempt, path, point, counts=counts, expected=expected_specs, seeds=seeds, block=block
        )
        starts = _validate_glm_rejected_outputs(attempt, path, point, counts, chunks, expected_specs)
        attempt_id = attempt.get("attempt")
        if type(attempt_id) is not int or attempt_id < 0 or attempt_id in discarded_forwards:
            raise ValueError(f"{error}: invalid or duplicate rejected attempt ID: {path}")
        if not isinstance(attempt.get("rejection_reason"), str) or not attempt["rejection_reason"].strip():
            raise ValueError(f"{error}: discarded attempt lacks its rejection reason: {path}")
        if attempt["rejection_reason"] != _glm_rejection_reason(attempt, point):
            raise ValueError(f"{error}: the recorded forwards do not support the rejection reason: {path}")
        discarded_forwards[attempt_id] = (starts, len(counts), _glm_discarded_forwards(attempt, point, rank, path))
    previous_forward, previous_output = previous
    last_dispatch = previous_forward
    # The GLM scheduler drains the preceding attempt before starting the next one.
    previous_attempt = -1
    variance_field = "var_decode_kv_tokens" if point["point_type"] == "decode" else "var_prefill_length"
    # The producer fixes each request length for the point. Advancing every decode by one preserves variance.
    variance = statistics.pvariance(sum(parts) for parts in expected_specs)
    for index, repetition in enumerate(repetitions):
        role = "warmup" if index < warmups else "measurement"
        if (
            not isinstance(repetition, dict)
            or not _same(repetition.get("repetition"), index)
            or repetition.get("role") != role
            or type(repetition.get("attempt")) is not int
            or repetition["attempt"] <= previous_attempt
            or repetition["attempt"] in discarded_forwards
            or "rejection_reason" in repetition
        ):
            raise ValueError(f"{error}: invalid accepted {role} at repetition {index}: {path}")
        for attempt_id in sorted(discarded_forwards):
            if previous_attempt < attempt_id < repetition["attempt"]:
                starts, count, observations = discarded_forwards[attempt_id]
                # A discarded decode can include preparation before, between, or after its observed forwards.
                # Keep the earliest feasible full dispatch interval when equal counts leave its position ambiguous.
                if None in starts:
                    last_dispatch += count
                else:
                    first = min((index for index in starts if index > last_dispatch), default=None)
                    if first is None:
                        raise ValueError(
                            f"{error}: repeated or unordered discarded forward or preparation dispatch: {path}"
                        )
                    last_dispatch = first + count - 1
                for forward, start, completion, basis in observations:
                    overlaps = start is not None and start < previous_output
                    if basis == "inter_output" and (
                        overlaps
                        or (
                            forward == previous_forward + 1
                            and math.isfinite(previous_output)
                            and start != previous_output
                        )
                    ):
                        raise ValueError(
                            f"{error}: discarded inter-output interval disagrees with the preceding output: {path}"
                        )
                    if forward <= previous_forward:
                        raise ValueError(f"{error}: repeated or unordered discarded forward: {path}")
                    if completion < previous_output:
                        raise ValueError(f"{error}: discarded completion precedes an earlier forward: {path}")
                    if overlaps:
                        raise ValueError(f"{error}: discarded forward starts before the preceding output: {path}")
                    previous_forward, previous_output = forward, completion
        previous_attempt = repetition["attempt"]
        fpms = repetition.get("fpms")
        if not isinstance(fpms, list) or len(fpms) != len(steps):
            raise ValueError(f"{error}: missing or invalid forward for {role} {index}: {path}")
        dispatches = repetition.get("dispatches")
        if (
            not isinstance(dispatches, list)
            or len(dispatches) < len(steps)
            or (point["point_type"] == "prefill" and len(dispatches) != len(steps))
        ):
            raise ValueError(f"{error}: missing dispatch receipt for {role} {index}: {path}")
        # Earlier dispatches can build the prefix. Only the final ones are the forwards of this repetition.
        receipts = dispatches[-len(steps) :]
        counts = _glm_scheduled_counts(repetition, path)
        chunk_counts = counts
        if point["point_type"] == "decode":
            chunk_counts = chunk_counts[: -len(steps)]
            if not chunk_counts:
                raise ValueError(f"{error}: seeded decode lacks a preparation dispatch for the uncached suffix: {path}")
        _glm_attempt_specs(repetition, point, expected_specs, seed, seeds, path)
        _validate_glm_chunks(
            repetition, path, point, counts=chunk_counts, expected=expected_specs, seeds=seeds, block=block
        )
        for step, (fpm, expected) in enumerate(zip(fpms, steps, strict=True)):
            if (
                not isinstance(fpm, dict)
                or not _same(fpm.get("dp_rank"), rank)
                or not _same(fpm.get("counter_id"), point["benchmark_id"])
                or type(fpm.get("wall_time")) not in {int, float}
                or not math.isfinite(fpm["wall_time"])
                or fpm["wall_time"] <= 0
                or not isinstance(fpm.get("scheduled_requests"), dict)
                or any(not _same(fpm["scheduled_requests"].get(key), value) for key, value in expected.items())
            ):
                raise ValueError(f"{error}: missing or invalid forward for {role} {index}: {path}")
            _glm_observed_variances(fpm, path)
            observed = fpm["scheduled_requests"][variance_field]
            if not math.isclose(observed, variance, rel_tol=1e-9):
                raise ValueError(f"{error}: {variance_field} contradicts the recorded per-request lengths: {path}")
            if index == len(repetitions) - 1 and step == len(steps) - 1:
                _glm_observed_variances(retained[0], path)
                for group in ("scheduled_requests", "queued_requests"):
                    saved, last = retained[0].get(group, {}), fpm.get(group, {})
                    for field in ("var_prefill_length", "var_decode_kv_tokens"):
                        if field in saved and field in last and not _same(saved[field], last[field]):
                            raise ValueError(f"{error}: retained {field} differs from the final measurement: {path}")
            sample = fpm.get("benchmark_sample")
            forward = sample.get("forward_index") if isinstance(sample, dict) else None
            if type(forward) is not int or forward <= previous_forward or not _same(sample.get("sample_index"), step):
                raise ValueError(f"{error}: missing, repeated or unordered forward at repetition {index}: {path}")
            if step == 0 and forward - last_dispatch <= len(dispatches) - len(steps):
                raise ValueError(f"{error}: forward indices do not account for the preparation dispatches: {path}")
            if step and forward != previous_forward + 1:
                raise ValueError(f"{error}: lockstep decode forwards must have consecutive indices: {path}")
            if index >= warmups and step == len(steps) - 1:
                position = index - warmups
                expected_raw = {**fpm, "benchmark_sample": {**sample, "sample_index": position}}
                if json.dumps(raw[position], sort_keys=True) != json.dumps(expected_raw, sort_keys=True):
                    raise ValueError(f"{error}: measurement {position} differs from its saved raw sample: {path}")
            basis, graph, _ = _observed_forward(sample, fpm["wall_time"], glm=True, path=path)
            timing = sample["timing"]
            if not step and timing["start_monotonic"] < previous_output:
                raise ValueError(f"{error}: accepted forward starts before the preceding output: {path}")
            if step and timing["start_monotonic"] != previous_output:
                raise ValueError(f"{error}: inter-output interval must start at the preceding output: {path}")
            previous_output = timing["end_monotonic"]
            receipt = receipts[step]
            if (
                basis != ("schedule_to_output" if step == 0 else "inter_output")
                or not isinstance(receipt, dict)
                or not _same_glm_dispatch(graph, receipt)
            ):
                raise ValueError(f"{error}: invalid timing basis or dispatch receipt for {role} {index}: {path}")
            # Only newly scheduled tokens reach the GPU. The first decode step and the steady step each
            # schedule one token per request, independent of the amount of prefix KV they read.
            tokens = expected["sum_prefill_tokens"] + expected["num_decode_requests"]
            if graph["num_unpadded_tokens"] != tokens or (counts[step - len(steps)] != tokens):
                raise ValueError(
                    f"{error}: dispatch differs from the scheduled token count {tokens} for {role} {index}: {path}"
                )
            previous_forward = forward
            last_dispatch = forward
    # Attempt IDs include every rejection.
    if previous_attempt + 1 - len(repetitions) > _GLM_MAX_REJECTED_REPETITIONS:
        raise ValueError(
            f"{error}: exceeds the producer limit of {_GLM_MAX_REJECTED_REPETITIONS} rejected repetitions: {path}"
        )
    if (
        "rejected_repetitions" not in record
        or previous_attempt != len(repetitions) + len(discarded_forwards) - 1
        or any(attempt > previous_attempt for attempt in discarded_forwards)
    ):
        raise ValueError(f"{error}: the complete attempt history must end at the last accepted repetition: {path}")
    return previous_forward, previous_output


def _validate_glm_provenance(
    cell: FPMCell, payload: dict[str, Any], path: Path, *, producer_digests: dict[str, str] | None = None
) -> dict[str, Any]:
    """Require the evidence that the GLM-5.3-Flash vLLM producer writes beside its graph-timed measurements.

    The producer builds every prefix and decode state from seeded tokens through vLLM's own scheduler, repeats each
    point and keeps the evidence of the repetitions in a sidecar file next to the artifact. Its ``producer`` record
    must equal the record of the supported producer (``_glm_producer_record``). A refusal names the first item that is
    absent or malformed. ``producer_digests``, the two digests of the cell's producer receipt, replace the two digests
    of that record. The digest of a row whose benchmark_id is an integer (and not a bool) must be that of the sidecar
    line with that benchmark_id; a row with any other ID is left to the check of the row IDs. The seeded input must be
    the record of a generator version that this collector can draw. The caller has already checked that
    the rows are mappings with mapping points.
    """

    def lacks(field: str) -> ValueError:
        return ValueError(f"native GLM-5.3-Flash result lacks valid {field}: {path}")

    if payload.get("execution_identity") != dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True)):
        raise lacks("execution_identity")
    evidence = payload.get("input_provenance")
    if not isinstance(evidence, dict):
        raise lacks("input_provenance")
    if not _same(evidence.get("source"), "seeded_tokens"):
        raise lacks("input_provenance.source")
    if evidence.get("decode_contexts_sha256") is not None and not _is_hex(evidence["decode_contexts_sha256"], 64):
        raise lacks("input_provenance.decode_contexts_sha256")
    for key in ("generator", "sampling"):
        if not isinstance(evidence.get(key), str) or not evidence[key]:
            raise lacks(f"input_provenance.{key}")
    # The generator version is an integer in the producer's record, like the seed and the token count.
    for key in ("generator_version", "seed", "count"):
        if type(evidence.get(key)) is not int:
            raise lacks(f"input_provenance.{key}")
    # The producer draws a nonempty token stream, so a count below 1 contradicts the input that it records.
    if evidence["count"] < 1:
        raise lacks("input_provenance.count")
    # The generator encodes the seed with int(seed).to_bytes(8, "big") (collector/glm53flash_attention_tokens.py:72), so
    # an unsigned 64-bit integer is the only seed that can have drawn the stream.
    if not 0 <= evidence["seed"] < 2**64:
        raise lacks("input_provenance.seed")
    # The generator draws ids from the half-open range [vocab_low, vocab_high_exclusive). It requires
    # 0 <= vocab_low < vocab_high_exclusive and at most 2**63 ids in the range
    # (collector/glm53flash_attention_tokens.py:68, 80), so the range holds vocab_high_exclusive - vocab_low ids. The
    # producer records both bounds in every artifact.
    low, high = evidence.get("vocab_low"), evidence.get("vocab_high_exclusive")
    if type(low) is not int or low < 0:
        raise lacks("input_provenance.vocab_low")
    if type(high) is not int or not 0 < high - low <= 2**63:
        raise lacks("input_provenance.vocab_high_exclusive")
    # A stream holds at most as many distinct tokens as tokens and as ids to draw from, and a nonempty one holds at
    # least one. The producer records this number in every artifact, so a record without it is refused like any other
    # absent item.
    unique = evidence.get("unique_token_count")
    if type(unique) is not int or not 1 <= unique <= min(evidence["count"], high - low):
        raise lacks("input_provenance.unique_token_count")
    for key in ("tokenizer_json_sha256", "token_ids_sha256"):
        if not _is_hex(evidence.get(key), 64):
            raise lacks(f"input_provenance.{key}")
    if not _is_hex(evidence.get("tokenizer_revision"), 40):
        raise lacks("input_provenance.tokenizer_revision")
    if not _same(evidence.get("chunk_start_alignment"), 4):
        raise lacks("input_provenance.chunk_start_alignment")

    # The sidecar is bound by its name, its digest and its record count, one record per measured point, and each row
    # whose benchmark_id is an integer by the digest of the line with that ID.
    sidecar = path.with_name(f"{path.stem}.repetitions.jsonl")
    manifest = evidence.get("repetition_evidence_manifest")
    raw = sidecar.read_bytes() if sidecar.is_file() else None
    if (
        not isinstance(manifest, dict)
        or raw is None
        or not _same(manifest.get("schema_version"), 1)
        or manifest.get("file") != sidecar.name
        or manifest.get("sha256") != hashlib.sha256(raw).hexdigest()
        or type(manifest.get("records")) is not int
        or manifest.get("records") != len(raw.splitlines())
        or manifest.get("records") != len(payload["results"])
    ):
        raise lacks("repetition_evidence_manifest")

    kvwarm = payload.get("kvwarm")
    kvwarm = kvwarm if isinstance(kvwarm, dict) else {}
    expected_kvwarm = (
        ("enabled", True),
        ("warm_eligible", True),
        ("skip_reason", None),
        ("method", "native_prefix_cache_real_seed"),
        ("state_protocol", "glm53flash_prefix_cache_real_seed_v1"),
    )
    for key, value in expected_kvwarm:
        if not _same(kvwarm.get(key), value):
            raise lacks(f"kvwarm.{key}")
    context_limit = kvwarm.get("max_context")
    if context_limit is not None and (type(context_limit) is not int or not 0 < context_limit <= MAX_CONTEXT):
        raise lacks("kvwarm.max_context")
    for document in (evidence, payload):
        policy = document.get("context_policy")
        if isinstance(policy, dict) and "measured_context_limit" in policy:
            measured_limit = policy["measured_context_limit"]
            if (
                type(measured_limit) is not int
                or not 0 < measured_limit <= MAX_CONTEXT
                or context_limit not in (None, measured_limit)
            ):
                raise lacks("context_policy.measured_context_limit")
            context_limit = measured_limit
            runtime = policy.get("runtime_context_length")
            if "runtime_context_length" in policy and (
                type(runtime) is not int or runtime < measured_limit + CONTEXT_HEADROOM
            ):
                raise lacks("context_policy.runtime_context_length")
            if "native_admission_headroom" in policy and not _same(
                policy["native_admission_headroom"], CONTEXT_HEADROOM
            ):
                raise lacks("context_policy.native_admission_headroom")
    if not _same(payload.get("timing_boundary"), GLM_TIMING_BOUNDARY):
        raise lacks("timing_boundary")
    serving = payload.get("serving_config")
    serving = serving if isinstance(serving, dict) else {}
    for key, value in (("enable_prefix_caching", True), ("async_scheduling", False)):
        if not _same(serving.get(key), value):
            raise lacks(f"serving_config.{key}")
    # The producer's point rules assume Mamba state in align mode, a scheduler block that is the hash block, and
    # prefill chunks that the scheduler splits at block boundaries.
    if not _same(serving.get("mamba_cache_mode"), "align"):
        raise lacks("serving_config.mamba_cache_mode")
    block = serving.get("block_size")
    if type(block) is not int or block <= 0 or block % CHUNK_ALIGN or not _same(serving.get("hash_block_size"), block):
        raise lacks("serving_config.block_size")
    if serving.get("need_mamba_block_aligned_split") is not True:
        raise lacks("serving_config.need_mamba_block_aligned_split")
    # The producer record must be the one that the supported producer writes, field by field and with the same JSON
    # types. A field that the record lacks or adds is refused too.
    producer = payload.get("producer")
    if not isinstance(producer, dict):
        raise ValueError(
            f"native GLM-5.3-Flash result lacks valid producer: expected a mapping, found {producer!r}: {path}"
        )
    expected_producer = {**_glm_producer_record(), **(producer_digests or {})}
    for key, value in expected_producer.items():
        if not _same(producer.get(key), value):
            source = " (the value of the producer receipt of the cell)" if key in (producer_digests or {}) else ""
            raise ValueError(
                f"native GLM-5.3-Flash result lacks valid producer.{key}: expected {value!r}{source}, "
                f"found {producer.get(key)!r}: {path}"
            )
    if (
        producer_digests is None
        and cell.glm_producer_digests is not None
        and any(producer[key] != value for key, value in cell.glm_producer_digests._asdict().items())
    ):
        raise lacks("producer digests of the frozen collection plan")
    # Both receipt-v1 and plan-bound producers use this Dynamo 1.7 evidence format.
    if "decode_contexts_sha256" not in evidence:
        raise lacks("input_provenance.decode_contexts_sha256")
    added = sorted(set(producer) - set(expected_producer))
    if added:
        raise ValueError(
            f"native GLM-5.3-Flash result lacks valid producer.{added[0]}: expected no such field, "
            f"found {producer[added[0]]!r}: {path}"
        )

    # The producer hashes each sidecar line without its line break and stores the digest in the row of the point with
    # the line's benchmark_id. The lines follow the order in which the points ran. A row whose benchmark_id is no
    # integer is left to the check of the row IDs in validate_native_collection.
    rows_by_id = {
        row["point"]["benchmark_id"]: row for row in payload["results"] if type(row["point"].get("benchmark_id")) is int
    }
    rank = payload.get("dp")
    rank = rank.get("rank") if isinstance(rank, dict) else None
    line_digests: dict[int, str] = {}
    previous = (-1, -math.inf)
    for line in raw.splitlines():
        try:
            record = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise lacks("repetition_evidence") from None
        benchmark_id = record.get("benchmark_id") if isinstance(record, dict) else None
        if type(benchmark_id) is not int or benchmark_id in line_digests:
            raise lacks("repetition_evidence")
        line_digests[benchmark_id] = hashlib.sha256(line).hexdigest()
        row = rows_by_id.get(benchmark_id)
        if row is not None and row.get("repetition_evidence_sha256") == line_digests[benchmark_id]:
            try:
                previous = _validate_glm_repetitions(
                    record,
                    row,
                    rank,
                    expected_producer,
                    path,
                    previous,
                    block,
                    balanced_decode=(
                        "decode_contexts_sha256" in evidence and evidence["decode_contexts_sha256"] is None
                    ),
                    context_limit=context_limit or MAX_CONTEXT,
                )
            except ValueError as error:
                raise _InvalidGlmMeasurement(str(error)) from error
    for row in payload["results"]:
        point = row["point"]
        if not _is_hex(row.get("repetition_evidence_sha256"), 64):
            raise lacks("repetition_evidence_sha256")
        benchmark_id = point.get("benchmark_id")
        if type(benchmark_id) is int and row["repetition_evidence_sha256"] != line_digests.get(benchmark_id):
            raise lacks("repetition_evidence_sha256")
        if point.get("point_type") == "decode":
            regime = "real_kv"
        elif _require_int(point, "total_kv_read_tokens") > 0:
            regime = "real_prefix"
        else:
            regime = "not_applicable"
        if row.get("kv_seed_regime") != regime:
            raise lacks("kv_seed_regime")

    # The seeded input must be the one that the producer of the recorded generator version draws, field by field and
    # with the same JSON types.
    expected_input = _glm_input_record(evidence["generator_version"])
    if expected_input is None:
        raise lacks("input_provenance.generator_version")
    for key, value in expected_input.items():
        if not _same(evidence.get(key), value):
            raise lacks(f"input_provenance.{key}")
    return evidence


def _validate_token_streams(payload: dict[str, Any], path: Path) -> None:
    """Verify archived real request histories and completed-forward witnesses."""
    manifest = payload["input_provenance"].get("token_stream_manifest")
    if not isinstance(manifest, dict):
        raise ValueError(f"V4.1 native result lacks token-stream manifest: {path}")
    name = manifest.get("file")
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".token-streams.jsonl"):
        raise ValueError(f"V4.1 token-stream path must be an adjacent JSONL file: {path}")
    raw = path.with_name(name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.get("sha256"):
        raise ValueError(f"V4.1 token-stream manifest SHA mismatch: {path}")
    lines = raw.splitlines()
    schema = manifest.get("schema_version", 1)
    if type(schema) is not int or schema not in (1, 2):
        raise ValueError(f"V4.1 token-stream schema is unsupported: {path}")
    warmups = payload.get("warmup_results", [])
    if not isinstance(warmups, list) or (schema == 1 and warmups):
        raise ValueError(f"V4.1 warmup histories require token-stream schema 2: {path}")
    measured = payload["results"]
    if any(
        not isinstance(row, dict)
        or not isinstance(row.get("point"), dict)
        or type(row["point"].get("benchmark_id")) is not int
        or row["point"].get("point_type") not in ("prefill", "decode")
        or not isinstance(row["point"].get("sample_reasons", []), list)
        for row in measured + warmups
    ):
        raise ValueError(f"V4.1 native result has malformed token-stream points: {path}")
    warmup_ids = set()
    for row in warmups:
        point = row.get("point", {})
        benchmark_id = point.get("benchmark_id")
        if (
            type(benchmark_id) is not int
            or benchmark_id <= len(measured)
            or benchmark_id in warmup_ids
            or "eager_warmup" not in point.get("sample_reasons", [])
        ):
            raise ValueError(f"V4.1 warmup point is not a distinct native eager replica: {path}")
        warmup_ids.add(benchmark_id)
    if schema == 2 and manifest.get("warmup_benchmark_ids") != sorted(warmup_ids):
        raise ValueError(f"V4.1 native eager warmup coverage mismatch: {path}")
    if any("eager_warmup" in row["point"].get("sample_reasons", []) for row in measured):
        raise ValueError(f"V4.1 warmup timing cannot enter measured results: {path}")
    all_results = measured + warmups
    if manifest.get("records") != len(lines) or len(lines) != len(all_results):
        raise ValueError(f"V4.1 token-stream coverage mismatch: {path}")
    streams = {}
    for line in lines:
        stream = json.loads(line)
        if not isinstance(stream, dict):
            raise ValueError(f"V4.1 token-stream record must be an object: {path}")
        benchmark_id = stream.get("benchmark_id")
        if type(benchmark_id) is not int or benchmark_id in streams:
            raise ValueError(f"V4.1 token-stream benchmark ID is invalid or duplicated: {path}")
        expected_role = "warmup" if benchmark_id in warmup_ids else "measurement"
        if schema == 2 and stream.get("sampling_role") != expected_role:
            raise ValueError(f"V4.1 token-stream sampling role mismatch: {path}")
        streams[benchmark_id] = (stream, hashlib.sha256(line).hexdigest())
    if set(streams) != {row["point"]["benchmark_id"] for row in all_results}:
        raise ValueError(f"V4.1 token-stream point identity coverage mismatch: {path}")
    for row in all_results:
        point = row["point"]
        witness = row.get("real_kv_witness")
        stream, digest = streams.get(point["benchmark_id"], ({}, None))
        batch = _require_int(point, "batch_size")
        decode = point["point_type"] == "decode"
        expected_seed = _require_int(point, "total_kv_read_tokens") - (batch if decode else 0)
        if (
            not isinstance(witness, dict)
            or witness.get("same_request") is not True
            or witness.get("allocated_fake_tokens") != 0
            or witness.get("completed_seed_tokens") != expected_seed
            or witness.get("token_stream_sha256") != digest
        ):
            raise ValueError(f"V4.1 native result has invalid completed real-KV witness: {path}")
        requests = stream.get("requests")
        if not isinstance(requests, list) or len(requests) != batch:
            raise ValueError(f"V4.1 token-stream request count mismatch: {path}")
        prompt_total = 0
        for index, request in enumerate(requests):
            if not isinstance(request, dict) or request.get("request_index") != index:
                raise ValueError(f"V4.1 token-stream request order mismatch: {path}")
            for field in ("prompt_token_ids", "output_token_ids"):
                ids = request.get(field)
                if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
                    raise ValueError(f"V4.1 token-stream has invalid real token IDs: {path}")
            prompt_length = len(request["prompt_token_ids"])
            prompt_total += prompt_length
            if request.get("computed_tokens") != prompt_length + (2 if decode else 0):
                raise ValueError(f"V4.1 token-stream computed-token witness mismatch: {path}")
        expected_prompt = expected_seed + (0 if decode else _require_int(point, "total_prefill_tokens"))
        if prompt_total != expected_prompt:
            raise ValueError(f"V4.1 token-stream prompt history differs from the measured point: {path}")


def _without_sidecar_names(evidence: dict[str, Any]) -> dict[str, Any]:
    """Input evidence without the file names of its sidecar manifests, which differ per rank.

    Each rank's repetition file contains its own timings. Its digest is checked against its own artifact; the
    seeded inputs, the record counts and the token-stream digest must agree across ranks.
    """
    sidecar_manifests = ("token_stream_manifest", "repetition_evidence_manifest")
    for key in sidecar_manifests:
        if key in evidence and not isinstance(evidence[key], dict):
            raise ValueError(f"native input provenance {key} must be a mapping, found {evidence[key]!r}")
    return {
        key: {
            name: item
            for name, item in value.items()
            if name != "file" and not (key == "repetition_evidence_manifest" and name == "sha256")
        }
        if key in sidecar_manifests
        else value
        for key, value in evidence.items()
    }


def _validate_collector_provenance(
    cell: FPMCell,
    raw_root: Path,
    rank_payloads: list[tuple[Path, dict[str, Any]]],
    *,
    expected_plan_sha256: str | None,
    expected_attempt_id: str | None,
) -> tuple[str, str, str]:
    pod_names = set()
    for path, _payload in rank_payloads:
        relative = path.relative_to(raw_root)
        if len(relative.parts) < 2:
            raise ValueError(f"native rank artifact is not scoped to a collected pod: {path}")
        pod_names.add(relative.parts[0])

    canonical: dict[str, Any] | None = None
    for pod_name in sorted(pod_names):
        path = raw_root / pod_name / COLLECTOR_PROVENANCE_FILENAME
        if not path.is_file():
            raise ValueError(f"native result is missing Collector provenance: {path}")
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict):
            raise TypeError(f"Collector provenance must be a mapping: {path}")
        if payload.get("schema_name") != "aic_fpm_collector_provenance" or payload.get("schema_version") != 1:
            raise ValueError(f"unsupported Collector provenance schema: {path}")
        if payload.get("cell_id") != cell.cell_id:
            raise ValueError(
                f"Collector provenance cell mismatch: actual={payload.get('cell_id')!r} expected={cell.cell_id!r}"
            )
        plan_sha256 = payload.get("plan_sha256")
        attempt_id = payload.get("attempt_id")
        if not isinstance(plan_sha256, str) or not plan_sha256:
            raise ValueError(f"Collector provenance has no plan identity: {path}")
        if not isinstance(attempt_id, str) or not attempt_id:
            raise ValueError(f"Collector provenance has no attempt identity: {path}")
        if expected_plan_sha256 is not None and plan_sha256 != expected_plan_sha256:
            raise ValueError(
                f"Collector provenance plan mismatch: actual={plan_sha256!r} expected={expected_plan_sha256!r}"
            )
        if expected_attempt_id is not None and attempt_id != expected_attempt_id:
            raise ValueError(
                f"Collector provenance attempt mismatch: actual={attempt_id!r} expected={expected_attempt_id!r}"
            )
        runtime = payload.get("runtime")
        if (
            not isinstance(runtime, dict)
            or runtime.get("backend") != "vllm"
            or not isinstance(runtime.get("backend_version"), str)
            or not runtime["backend_version"]
        ):
            raise ValueError(f"Collector provenance has invalid runtime identity: {path}")
        # Dynamo package/release strings are provenance only. Backend identity
        # and every attempt binding still have to agree across all ranks.
        comparable = {
            **{key: value for key, value in payload.items() if key != "dynamo_version"},
            "runtime": {key: value for key, value in runtime.items() if key != "dynamo_version"},
        }
        if canonical is None:
            canonical = comparable
        elif comparable != canonical:
            raise ValueError(f"Collector provenance differs across pods: {path}")

    assert canonical is not None
    return str(canonical["runtime"]["backend_version"]), str(canonical["attempt_id"]), str(canonical["plan_sha256"])


def _require_int(point: dict[str, Any], key: str) -> int:
    """Native grid coordinates are integers by contract (PR11509 declares int
    fields); a float or bool here means a noncompliant engine build or a
    tampered artifact, and silent truncation would publish a wrong-coordinate
    database row."""

    value = point.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        # ValueError, matching the module's other point-contract violations.
        raise ValueError(f"native point field {key!r} must be an integer, got {value!r}")
    return value


def _expected_scheduled(point: dict[str, Any]) -> dict[str, int]:
    phase = str(point["point_type"])
    batch = _require_int(point, "batch_size")
    total_prefill = _require_int(point, "total_prefill_tokens")
    total_kv = _require_int(point, "total_kv_read_tokens")
    if batch < 1 or min(total_prefill, total_kv) < 0:
        raise ValueError(f"native point has invalid totals: {point}")
    if phase == "prefill":
        # Every scheduled prefill request contributes at least one token, so a
        # total below the request count is a physically impossible coordinate.
        if total_prefill < batch:
            raise ValueError(f"native prefill point schedules fewer tokens than requests: {point}")
        return {
            "num_prefill_requests": batch,
            "sum_prefill_tokens": total_prefill,
            "sum_prefill_kv_tokens": total_kv,
            "num_decode_requests": 0,
            "sum_decode_kv_tokens": 0,
        }
    if phase == "decode":
        if total_prefill != 0:
            raise ValueError(f"native decode point carries prefill tokens: {point}")
        # Every decode request reads at least one KV token of context.
        if total_kv < batch:
            raise ValueError(f"native decode point reads fewer KV tokens than requests: {point}")
        return {
            "num_prefill_requests": 0,
            "sum_prefill_tokens": 0,
            "sum_prefill_kv_tokens": 0,
            "num_decode_requests": batch,
            "sum_decode_kv_tokens": total_kv,
        }
    raise ValueError(f"unknown native point type: {phase!r}")


_POWER_KEYS = frozenset(
    {
        "status",
        "unavailable_reason",
        "gpu_energy",
        "window_s",
        "window_iterations",
        "kv_drift_tokens",
        "step_wall_times_s",
    }
)


def _validate_power(point: dict[str, Any], power: object) -> dict[str, Any] | None:
    """Validate one rank's schema-3 power block; None is a well-formed failure report.

    The step timings are checked by the decode latency gate, which leaves the
    point unpowered instead of failing the cell.
    """
    if not isinstance(power, dict) or set(power) != _POWER_KEYS:
        raise ValueError(f"native FPM power block must have exactly the keys {sorted(_POWER_KEYS)}: {power!r}")
    window = (power["window_s"], power["window_iterations"], power["kv_drift_tokens"], power["step_wall_times_s"])
    if power["status"] == "unavailable":
        reason = power["unavailable_reason"]
        if not isinstance(reason, str) or not reason.strip() or power["gpu_energy"] != [] or window != (None,) * 4:
            raise ValueError(f"native FPM power block is a malformed unavailable report: {power!r}")
        return None
    if power["status"] != "measured" or power["unavailable_reason"] is not None:
        raise ValueError(f"native FPM power block has an invalid status: {power!r}")
    energy = power["gpu_energy"]
    if not isinstance(energy, list) or not energy:
        raise ValueError(f"native FPM measured power has no GPU energy: {power!r}")
    for entry in energy:
        value = entry.get("energy_wms") if isinstance(entry, dict) else None
        if (
            not isinstance(entry, dict)
            or set(entry) != {"gpu_uuid", "energy_wms"}
            or not isinstance(entry["gpu_uuid"], str)
            or not entry["gpu_uuid"]
            or isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"native FPM power has an invalid GPU energy entry: {entry!r}")
    window_s, iterations, drift, _step_wall_times = window
    if (
        isinstance(window_s, bool)
        or not isinstance(window_s, int | float)
        or not math.isfinite(window_s)
        or window_s < FPM_POWER_MIN_WINDOW_S
    ):
        raise ValueError(f"native FPM measured power window must be at least {FPM_POWER_MIN_WINDOW_S}s: {power!r}")
    if type(iterations) is not int or iterations < 1:
        raise ValueError(f"native FPM power window_iterations must be a positive integer: {power!r}")
    if type(drift) is not int or drift < 0 or (point["point_type"] == "prefill" and drift != 0):
        raise ValueError(f"native FPM power kv_drift_tokens is invalid for {point['point_type']}: {power!r}")
    return power


def _decode_latency_gate(step_wall_times: object, window_iterations: int) -> str | None:
    """Decode power gate on one rank's window step wall times.

    Accepts (None) when the median of the last FPM_POWER_LATENCY_GATE_EDGE_STEPS
    steps is within FPM_POWER_MAX_LATENCY_DRIFT_FRAC of the median of the first
    ones, inclusive; otherwise returns why the point keeps latency without
    power. A decode window completes one step per repeat, so a list whose
    length differs from ``window_iterations`` is invalid evidence. Latency
    stability is a proxy: a power change at constant latency, or an excursion
    that recovers before the window ends, is not detected.
    """
    if (
        not isinstance(step_wall_times, list)
        or len(step_wall_times) != window_iterations
        or any(
            isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0
            for value in step_wall_times
        )
    ):
        return "latency_evidence_invalid"
    if len(step_wall_times) < FPM_POWER_LATENCY_GATE_MIN_STEPS:
        return "latency_evidence_insufficient"
    first = statistics.median(step_wall_times[:FPM_POWER_LATENCY_GATE_EDGE_STEPS])
    last = statistics.median(step_wall_times[-FPM_POWER_LATENCY_GATE_EDGE_STEPS:])
    change, bound = abs(last - first), FPM_POWER_MAX_LATENCY_DRIFT_FRAC * first
    # Exactly the bound passes; isclose keeps that true under float rounding.
    if change > bound and not math.isclose(change, bound, rel_tol=1e-9):
        return "latency_drift"
    return None


def _point_power_w(
    cell: FPMCell, point: dict[str, Any], powers: list[dict[str, Any] | None]
) -> tuple[float | None, str]:
    """Combine every rank's power block of one synchronized point.

    Returns ``(power_w, status)``: W per GPU averaged over all GPUs, or None
    with the reason. Malformed cross-rank evidence raises.
    """
    benchmark_id = point["benchmark_id"]
    measured = [power for power in powers if power is not None]
    if len(measured) < len(powers):
        if measured:
            logger.warning(
                "FPM %s benchmark_id=%s: %d of %d ranks measured power; the point has no power",
                cell.cell_id,
                benchmark_id,
                len(measured),
                len(powers),
            )
        return None, "unavailable"
    uuids = [entry["gpu_uuid"] for power in measured for entry in power["gpu_energy"]]
    if len(set(uuids)) != len(uuids):
        raise ValueError(f"native power reports a GPU twice for benchmark_id={benchmark_id}: {sorted(uuids)}")
    if len(uuids) != cell.topology.total_gpus:
        raise ValueError(
            f"native power covers {len(uuids)} GPUs, expected {cell.topology.total_gpus} "
            f"for benchmark_id={benchmark_id}"
        )
    # Every rank ran the same synchronized window (D1); disagreement is a
    # broken contract, never averaged away.
    if len({power["window_iterations"] for power in measured}) != 1:
        raise ValueError(f"native power window_iterations differ across ranks for benchmark_id={benchmark_id}")
    window_s = max(power["window_s"] for power in measured)
    if any(not math.isclose(power["window_s"], window_s, rel_tol=FPM_POWER_WINDOW_REL_TOL) for power in measured):
        raise ValueError(f"native power window_s differs across ranks for benchmark_id={benchmark_id}")
    # Decode repeats append KV (D2); the window qualifies by its measured step
    # latency on every rank, and the KV growth stays a diagnostic. Prefill
    # repeats are identical requests.
    if point["point_type"] == "decode":
        for power in measured:
            reason = _decode_latency_gate(power["step_wall_times_s"], power["window_iterations"])
            if reason is not None:
                return None, reason
    energy_wms = sum(entry["energy_wms"] for power in measured for entry in power["gpu_energy"])
    return energy_wms / cell.topology.total_gpus / (window_s * 1000.0), "measured"


def _validate_fpm(
    point: dict[str, Any], fpm: object, *, rank: int, schema_version: int
) -> tuple[float, dict[str, Any] | None]:
    """Return the FPM's wall time and, for schema 3, its measured power block."""
    if not isinstance(fpm, dict):
        raise TypeError("native FPM sample must be a mapping")
    benchmark_id = _require_int(point, "benchmark_id")
    if int(fpm.get("counter_id", -1)) != benchmark_id:
        raise ValueError(
            f"native FPM counter mismatch: counter_id={fpm.get('counter_id')!r}, benchmark_id={benchmark_id}"
        )
    if int(fpm.get("dp_rank", -1)) != rank:
        raise ValueError(f"native FPM rank mismatch: fpm={fpm.get('dp_rank')!r}, artifact={rank}")
    wall_time = float(fpm.get("wall_time", 0.0))
    if not math.isfinite(wall_time) or wall_time <= 0:
        raise ValueError(f"native FPM has invalid wall_time={wall_time}")
    scheduled = fpm.get("scheduled_requests")
    if not isinstance(scheduled, dict):
        raise TypeError("native FPM scheduled_requests must be a mapping")
    expected = _expected_scheduled(point)
    mismatches = {key: (scheduled.get(key), value) for key, value in expected.items() if scheduled.get(key) != value}
    if mismatches:
        raise ValueError(f"native FPM workload mismatch: {mismatches}")
    if schema_version != FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION:
        if "power" in fpm:
            raise ValueError(f"native FPM carries power in a schema-{schema_version} artifact")
        return wall_time, None
    if "power" not in fpm:
        raise ValueError("native FPM lacks its power block in a schema-3 artifact")
    return wall_time, _validate_power(point, fpm["power"])


def _rank_artifacts(raw_root: Path) -> list[tuple[Path, dict[str, Any]]]:
    artifacts = []
    for path in sorted(raw_root.glob(f"**/{FPM_BENCHMARK_RESULT_GLOB}")):
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict):
            raise TypeError(f"native benchmark artifact is not a mapping: {path}")
        if path.stem.endswith("_merged_worker_probe"):
            # Dynamo retains post-run RPC evidence separately from timing rows.
            if payload.get("schema") != "dynamo.fpm.benchmark_worker_probe" or payload.get("schema_version") != 1:
                raise ValueError(f"unsupported native worker probe sidecar: {path}")
            continue
        if payload.get("artifact_type") == "merged" or path.stem.endswith("_merged"):
            continue
        artifacts.append((path, payload))
    return artifacts


def validate_native_collection(
    cell: FPMCell,
    raw_root: Path,
    *,
    expected_plan_sha256: str | None = None,
    expected_attempt_id: str | None = None,
    deployment: FpmDeploymentProfile | None = None,
) -> NativeCollection:
    """Validate a complete native rank set and return synchronized measurements."""

    rank_payloads = _rank_artifacts(raw_root)
    if not rank_payloads:
        raise ValueError(f"integrated runtime emitted no benchmark results for {cell.cell_id}")
    backend_version, collector_attempt_id, collector_plan_sha256 = _validate_collector_provenance(
        cell,
        raw_root,
        rank_payloads,
        expected_plan_sha256=expected_plan_sha256,
        expected_attempt_id=expected_attempt_id,
    )
    producer_digests = (
        _producer_receipt(cell, raw_root, plan_sha256=collector_plan_sha256, attempt_id=collector_attempt_id)
        if _glm_contract(cell)
        else None
    )
    expected_ranks = list(range(cell.topology.dp))
    seen_ranks: set[int] = set()
    canonical_points: list[dict[str, Any]] | None = None
    canonical_groups: list[dict[str, Any]] | None = None
    run_identity: tuple[str, str] | None = None
    kvwarm_meta: dict[str, Any] | None = None
    kvwarm_seen: object = _KVWARM_UNSEEN
    checkpoint_evidence: list[object] = []
    input_provenance: dict[str, Any] | None = None
    execution_mode: str | None = None
    local_fpms: dict[tuple[int, int], dict[str, Any]] = {}
    seed_regimes: dict[int, str | None] = {}
    rank_timings: list[tuple[int, float, float]] = []
    schema_version: int | None = None

    for path, payload in rank_payloads:
        version = payload.get("schema_version")
        if (
            type(version) is not int
            or version not in FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSIONS
            or payload.get("artifact_type") != "rank"
        ):
            raise ValueError(f"result is not a PR11509 native rank artifact: {path}")
        if schema_version is None:
            schema_version = version
        elif version != schema_version:
            raise ValueError(f"native DP ranks have different artifact schema versions: {path}")
        if (
            payload.get("status") != "complete"
            or payload.get("valid") is not True
            or payload.get("usable") is not True
            or payload.get("timing_valid") is not True
            or payload.get("stop_reason") is not None
            or payload.get("error") is not None
        ):
            raise ValueError(f"invalid native terminal result envelope: {path}")
        if payload.get("skipped_points") != [] or payload.get("missing_phases") != []:
            raise ValueError(f"native result skipped work: {path}")

        config = payload.get("config")
        if not isinstance(config, dict) or config.get("mode") != cell.workload_kind:
            raise ValueError(f"native benchmark mode mismatch: {path}")
        coverage = payload.get("coverage")
        rows = payload.get("results")
        groups = payload.get("iteration_groups")
        if not isinstance(coverage, dict) or not isinstance(rows, list) or not isinstance(groups, list):
            raise ValueError(f"native result is missing coverage/results/iteration_groups: {path}")
        if any(not isinstance(row, dict) or not isinstance(row.get("point"), dict) for row in rows):
            raise ValueError(f"native result has malformed result points: {path}")
        evidence = _validate_execution_provenance(cell, payload, path, producer_digests=producer_digests)
        # The validation above has proven that the artifact's mode is the mode of the cell's contract.
        execution_mode = payload.get("execution_mode") if evidence is not None else None
        if execution_mode == "eager":
            _validate_token_streams(payload, path)
        elif execution_mode == "native_graph_policy" and payload["producer"]["vllm_package_version"] != backend_version:
            # The producer reports the vLLM that it ran on. The Collector provenance binds the launch to its runtime.
            raise ValueError(
                "native GLM-5.3-Flash producer.vllm_package_version differs from the Collector provenance runtime: "
                f"expected {backend_version!r}, found {payload['producer']['vllm_package_version']!r}: {path}"
            )
        if input_provenance is None:
            input_provenance = evidence
        elif _without_sidecar_names(evidence) != _without_sidecar_names(input_provenance):
            raise ValueError(f"native DP ranks disagree on input provenance: {path}")
        # One launch shares one scheduler configuration, so the ranks must agree on the checkpoint evidence of it.
        serving = payload.get("serving_config")
        if execution_mode == "native_graph_policy" and deployment is not None:
            memory = deployment.resources.runtime_memory
            expected_block = memory.hash_block_size_tokens if memory is not None else None
            if expected_block is not None and serving["hash_block_size"] != expected_block:
                raise ValueError(
                    f"native GLM-5.3-Flash serving_config.hash_block_size differs from the accepted deployment: "
                    f"expected {expected_block}, found {serving['hash_block_size']}: {path}"
                )
        checkpoint = (
            serving.get("mamba_prefill_checkpoint", _NO_CHECKPOINT_EVIDENCE)
            if isinstance(serving, dict)
            else _NO_CHECKPOINT_EVIDENCE
        )
        checkpoint_evidence.append(checkpoint)
        if checkpoint != checkpoint_evidence[0]:
            raise ValueError(f"native ranks disagree on serving_config.mamba_prefill_checkpoint: {path}")
        expected = coverage.get("expected_points")
        if (
            not isinstance(expected, int)
            or expected < 1
            or coverage.get("completed_points") != expected
            or coverage.get("skipped_points") != 0
            or len(rows) != expected
            or len(groups) != expected
        ):
            raise ValueError(f"native benchmark coverage is incomplete: {path}")

        dp = payload.get("dp")
        if not isinstance(dp, dict) or dp.get("size") != cell.topology.dp or not isinstance(dp.get("rank"), int):
            raise ValueError(f"native DP metadata mismatch: {path}")
        rank = int(dp["rank"])
        if rank in seen_ranks:
            raise ValueError(f"duplicate native dp_rank={rank}: {path}")
        seen_ranks.add(rank)

        identity = (payload.get("run_id"), payload.get("grid_digest"))
        if not all(isinstance(value, str) and value for value in identity):
            raise ValueError(f"native run identity is missing: {path}")
        typed_identity = (str(identity[0]), str(identity[1]))
        if run_identity is None:
            run_identity = typed_identity
        elif typed_identity != run_identity:
            raise ValueError(f"native DP ranks have different run identities: {path}")

        # Engine-reported KV warm-up envelope. Absent on artifacts predating
        # the kvwarm-enabled runtime (legacy); when present, the regime facts
        # (warm_eligible/skip_reason) must agree across DP ranks -- they
        # describe one shared measurement protocol, not per-rank state.
        kvwarm = _validate_kvwarm_contract(cell, payload.get("kvwarm"), path)
        kvwarm_regime = (
            None if kvwarm is None else (kvwarm.get("enabled"), kvwarm.get("warm_eligible"), kvwarm.get("skip_reason"))
        )
        if kvwarm_seen is _KVWARM_UNSEEN:
            kvwarm_seen = kvwarm_regime
            kvwarm_meta = kvwarm
        elif kvwarm_regime != kvwarm_seen:
            raise ValueError(f"native DP ranks disagree on the KV warm-up regime (warm_eligible/skip_reason): {path}")

        timing = payload.get("timing")
        if not isinstance(timing, dict):
            raise TypeError(f"native result has no timing object: {path}")
        elapsed = float(timing.get("benchmark_elapsed_seconds", -1))
        measured = float(timing.get("measured_iteration_seconds", -1))
        if (
            not math.isfinite(elapsed)
            or not math.isfinite(measured)
            or min(elapsed, measured) < 0
            or measured > elapsed + 1e-12
        ):
            raise ValueError(f"native result has invalid timing: {path}")
        rank_timings.append((rank, elapsed, measured))

        points = []
        seen_ids = set()
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("point"), dict):
                raise TypeError(f"native result entry is malformed: {path}")
            point = row["point"]
            required = {
                "point_type",
                "benchmark_id",
                "total_prefill_tokens",
                "total_kv_read_tokens",
                "batch_size",
            }
            if not required.issubset(point) or point["point_type"] != cell.workload_kind:
                raise ValueError(f"native point contract mismatch: {point}")
            benchmark_id = int(point["benchmark_id"])
            if benchmark_id in seen_ids:
                raise ValueError(f"native benchmark IDs are duplicated: {path}")
            seen_ids.add(benchmark_id)
            _expected_scheduled(point)
            fpms = row.get("fpms")
            if not isinstance(fpms, list) or len(fpms) != 1:
                raise ValueError(f"native point must contain exactly one local FPM: {path}")
            _validate_fpm(point, fpms[0], rank=rank, schema_version=version)
            seed_regime = _validate_seed_regime(row, path)
            if (
                seed_regime == "real_kv"
                and cell.workload_kind == "decode"
                and kvwarm is not None
                and (not kvwarm["enabled"] or not kvwarm["warm_eligible"])
            ):
                raise ValueError(f"native real KV seed regime disagrees with warm-up eligibility: {path}")
            if benchmark_id in seed_regimes and seed_regimes[benchmark_id] != seed_regime:
                raise ValueError(f"native DP ranks disagree on per-point KV seed regime: {path}")
            seed_regimes[benchmark_id] = seed_regime
            local_fpms[(benchmark_id, rank)] = fpms[0]
            points.append(point)
        # The engine writes results in execution order, and KV warm-up's
        # point reordering (batch/kv-depth descending for warm-chain reuse,
        # fake points last) deliberately decouples that order from
        # benchmark_id -- so validate the ID set, not file positions, then
        # canonicalize by ID.
        if seen_ids != set(range(1, expected + 1)):
            raise ValueError(f"native benchmark IDs are not contiguous: {path}")
        points.sort(key=lambda item: int(item["benchmark_id"]))
        if canonical_points is None:
            canonical_points = points
        elif points != canonical_points:
            raise ValueError(f"native DP ranks generated different grids: {path}")
        if canonical_groups is None:
            canonical_groups = groups
        elif groups != canonical_groups:
            raise ValueError(f"native DP ranks have different synchronized iteration groups: {path}")

    if seen_ranks != set(expected_ranks):
        raise ValueError(f"native DP rank set mismatch: actual={sorted(seen_ranks)} expected={expected_ranks}")
    assert canonical_points is not None and canonical_groups is not None and run_identity is not None
    assert schema_version is not None

    measurements = []
    measured_iteration_seconds = 0.0
    power_statuses: dict[str, int] = {}
    # iteration_groups are written in execution order too; canonicalize by
    # benchmark_id so the positional pairing with the ID-sorted points holds.
    for group in canonical_groups:
        if not isinstance(group, dict):
            raise TypeError("native iteration group is not a mapping")
    try:
        canonical_groups = sorted(canonical_groups, key=lambda group: int(group["benchmark_id"]))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"native iteration group benchmark_id is invalid: {error}") from error
    for benchmark_id, (point, group) in enumerate(zip(canonical_points, canonical_groups, strict=True), start=1):
        if (
            group.get("benchmark_id") != benchmark_id
            or group.get("point") != point
            or group.get("expected_dp_ranks") != expected_ranks
            or group.get("complete") is not True
        ):
            raise ValueError(f"native iteration group contract mismatch for benchmark_id={benchmark_id}")
        rank_results = group.get("rank_results")
        if (
            not isinstance(rank_results, list)
            or not all(isinstance(item, dict) for item in rank_results)
            or [item.get("dp_rank") for item in rank_results] != expected_ranks
        ):
            raise ValueError(f"native iteration group rank mismatch for benchmark_id={benchmark_id}")
        wall_times = []
        powers = []
        for rank_result in rank_results:
            rank = int(rank_result["dp_rank"])
            fpms = rank_result.get("fpms")
            if not isinstance(fpms, list) or len(fpms) != 1:
                raise ValueError(f"native iteration group has invalid FPM count for rank={rank}")
            wall_time, power = _validate_fpm(point, fpms[0], rank=rank, schema_version=schema_version)
            if fpms[0] != local_fpms[(benchmark_id, rank)]:
                raise ValueError(f"native local result differs from synchronized group for rank={rank}")
            wall_times.append((rank, wall_time))
            powers.append(power)
        power_w = None
        if schema_version == FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION:
            power_w, power_status = _point_power_w(cell, point, powers)
            power_statuses[power_status] = power_statuses.get(power_status, 0) + 1
        group_wall_time = float(group.get("wall_time", -1))
        expected_wall_time = max(value for _, value in wall_times)
        if not math.isfinite(group_wall_time) or not math.isclose(
            group_wall_time, expected_wall_time, rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(f"native iteration wall_time mismatch for benchmark_id={benchmark_id}")
        measured_iteration_seconds += group_wall_time
        measurements.append(
            NativePointMeasurement(
                point=dict(point),
                rank_wall_times=tuple(wall_times),
                kv_seed_regime=seed_regimes[benchmark_id],
                power_w=power_w,
            )
        )

    # Power-window iterations are not latency samples: each rank's measured
    # time must still be exactly the sum of the latency-sample group walls.
    for rank, _elapsed, measured in rank_timings:
        if not math.isclose(measured, measured_iteration_seconds, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"native measured timing mismatch for rank={rank}")
    if power_statuses:
        skipped = {status: count for status, count in sorted(power_statuses.items()) if status != "measured"}
        logger.info(
            "FPM %s: power measured for %d of %d points (without power: %s)",
            cell.cell_id,
            power_statuses.get("measured", 0),
            len(measurements),
            ", ".join(f"{count} {status}" for status, count in skipped.items()) or "none",
        )
    return NativeCollection(
        points=tuple(measurements),
        rank_timings=tuple(sorted(rank_timings)),
        backend_version=backend_version,
        collector_attempt_id=collector_attempt_id,
        runtime_run_id=run_identity[0],
        runtime_grid_digest=run_identity[1],
        kvwarm_meta=kvwarm_meta,
        input_provenance=input_provenance,
        artifact_schema_version=schema_version,
        execution_mode=execution_mode,
    )
