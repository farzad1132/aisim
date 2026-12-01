# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native collection accepts the rank artifacts of the GLM-5.3-Flash vLLM producer.

The artifacts are built in the shape of ``Glm53FlashPrefixSeedScheduler._glm_enrich``: a native rank artifact plus the
producer's execution, input, serving and evidence blocks and a repetition-evidence sidecar next to it.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import stat
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest
from collector import glm53flash_attention_tokens as seeded
from collector.fpm_forward import database, native_artifact
from collector.fpm_forward.capabilities import GENERIC_RUNTIME_TEMPLATE_ID
from collector.fpm_forward.native_artifact import (
    NativeCollection,
    _expected_scheduled,
    _validate_execution_provenance,
    select_native_measurements,
    validate_native_collection,
)
from collector.fpm_forward.planner import FPMCell, GlmProducerDigests
from collector.fpm_forward.runtime_memory import cell_from_dict

from aisim.fpm_contract import fpm_benchmark_result_name
from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS, execution_identity
from aisim_core.sdk.glm53flash import MODEL_REVISIONS
from aisim_core.sdk.utils import get_model_config_from_model_path

from .test_fpm_forward import _write_v41_token_streams
from .test_fpm_glm53flash_prefix_seed import load_producer
from .test_fpm_runner import _cell, _native_payload, _write_provenance

pytestmark = pytest.mark.unit

GLM_MODEL = "zai-org/GLM-5.3-Flash"
PLAN_SHA256 = "plan-sha"
ATTEMPT_ID = "a1"
EVIDENCE_FILE = "benchmark.repetitions.jsonl"
# The producer files that the collector ships and the launch mounts. The producer records their digests.
PRODUCER_DIR = Path(native_artifact.__file__).parent / "runtime" / "glm53flash"

PREFILL_COLD = {
    "batch_size": 1,
    "total_prefill_tokens": 64,
    "total_kv_read_tokens": 0,
    "sample_reasons": ["explicit"],
}
# Synthetic accepted forwards follow room for the ten permitted retries in a producer run.
_FIRST_ACCEPTED_FORWARD = 36
PREFILL_CACHED = {
    "batch_size": 1,
    "total_prefill_tokens": 64,
    "total_kv_read_tokens": 2176,
    "sample_reasons": ["explicit", "prefill_real_seed"],
}
DECODE_POINTS = [
    {
        "batch_size": 1,
        "total_prefill_tokens": 0,
        "total_kv_read_tokens": 4096,
        "sample_reasons": ["explicit", "kvwarm_real_kv"],
    },
    {
        "batch_size": 2,
        "total_prefill_tokens": 0,
        "total_kv_read_tokens": 8192,
        "sample_reasons": ["explicit", "kvwarm_real_kv"],
    },
]


@functools.cache
def glm_identity() -> tuple[str, ...]:
    """The execution identity that the producer computes from the loaded checkpoint configuration."""
    raw_config = get_model_config_from_model_path(GLM_MODEL)["raw_config"]
    return execution_identity(raw_config, backend="vllm", input_modality="text")


def glm_cell(phase: str, *, dp: int = 1) -> FPMCell:
    """A pure-TP cell that carries the real GLM-5.3-Flash execution identity."""
    return replace(
        _cell(phase=phase, dp=dp, strategy="pure_tp"),
        execution_identity=glm_identity(),
        glm_producer_digests=GlmProducerDigests.from_runtime(PRODUCER_DIR),
    )


def _glm_forward_sample(point, wall, forward, step):
    tokens = point["total_prefill_tokens"] or point["batch_size"]
    start = 100.0 * forward
    return {
        "sample_index": step,
        "forward_index": forward,
        "timing": {
            "basis": "schedule_to_output" if step == 0 else "inter_output",
            "start_monotonic": start,
            "end_monotonic": start + wall,
        },
        "cudagraph": {
            "status": "observed",
            "runtime_mode": "FULL",
            "num_unpadded_tokens": tokens,
            "num_padded_tokens": tokens,
            "num_paddings": 0,
        },
    }


def _glm_scheduled(point):
    batch = point["batch_size"]
    decode = point["point_type"] == "decode"
    total = point["total_prefill_tokens"] + point["total_kv_read_tokens"]
    common, remainder = divmod(total, batch)
    lengths = (
        [sum(row) for row in point["rows"]]
        if point.get("rows")
        else [common + int(slot < remainder) for slot in range(batch)]
    )
    return {
        **_expected_scheduled(point),
        "var_prefill_length": 0.0 if decode else statistics.pvariance(lengths),
        "var_decode_kv_tokens": statistics.pvariance(lengths) if decode else 0.0,
    }


def glm_native_payload(phase: str, *, points: list[dict], rank: int = 0, dp: int = 1) -> dict:
    """The rank artifact that the producer writes for ``points`` of one phase.

    A point gives ``batch_size``, ``total_prefill_tokens``, ``total_kv_read_tokens`` and ``sample_reasons``. Each
    row holds one FPM that schedules exactly what its point asks for. The evidence manifest and the per-row digests
    stay empty until ``write_glm_rank`` writes the sidecar that they describe.
    """
    payload = _native_payload(phase=phase, rank=rank, dp=dp)
    rows, groups = [], []
    for benchmark_id, spec in enumerate(points, start=1):
        point = {"point_type": phase, "benchmark_id": benchmark_id, **copy.deepcopy(spec)}
        fpms = [
            {
                "counter_id": benchmark_id,
                "dp_rank": dp_rank,
                "wall_time": 0.01 * benchmark_id + dp_rank / 1000,
                "scheduled_requests": _glm_scheduled(point),
            }
            for dp_rank in range(dp)
        ]
        steps = 2 if phase == "decode" else 1
        for fpm in fpms:
            fpm["benchmark_measurement"] = {
                "raw_fpms": [
                    {
                        **copy.deepcopy(fpm),
                        "benchmark_sample": {
                            **_glm_forward_sample(
                                point,
                                fpm["wall_time"],
                                _FIRST_ACCEPTED_FORWARD
                                + ((benchmark_id - 1) * 15 + i + 6) * (3 if phase == "decode" else 1)
                                - 1,
                                steps - 1,
                            ),
                            "sample_index": i,
                        },
                    }
                    for i in range(10)
                ]
            }
        if phase == "decode":
            regime = "real_kv"
        else:
            regime = "real_prefix" if point["total_kv_read_tokens"] > 0 else "not_applicable"
        rows.append(
            {"point": point, "fpms": [fpms[rank]], "kv_seed_regime": regime, "repetition_evidence_sha256": None}
        )
        groups.append(
            {
                "benchmark_id": benchmark_id,
                "point": point,
                "expected_dp_ranks": list(range(dp)),
                "complete": True,
                "wall_time": max(fpm["wall_time"] for fpm in fpms),
                "rank_results": [{"dp_rank": fpm["dp_rank"], "fpms": [fpm]} for fpm in fpms],
                # The producer stamps every group with the decode regime, whatever its phase.
                "kv_seed_regime": "real_kv",
            }
        )
    measured = sum(group["wall_time"] for group in groups)
    context_policy = {
        "measured_context_limit": 131072,
        "runtime_context_length": 131079,
        "native_admission_headroom": 7,
    }
    payload.update(
        coverage={"expected_points": len(rows), "completed_points": len(rows), "skipped_points": 0},
        results=rows,
        iteration_groups=groups,
        timing={"benchmark_elapsed_seconds": measured + 1.0, "measured_iteration_seconds": measured},
        context_policy=context_policy,
        execution_identity=dict(zip(EXECUTION_COLUMNS, glm_identity(), strict=True)),
        execution_mode="native_graph_policy",
        observation_purpose="fpm",
        ops_instrumented=False,
        timing_boundary="dynamo_vllm_instrumented_scheduler_fpm_wall_time",
        input_provenance={
            "source": "seeded_tokens",
            "generator": seeded.GENERATOR,
            "generator_version": seeded.GENERATOR_VERSION,
            "seed": seeded.SEED,
            "count": 131072 + 32 * seeded.REQUEST_STRIDE,
            "vocab_low": seeded.VOCAB_LOW,
            "vocab_high_exclusive": seeded.VOCAB_HIGH,
            "tokenizer_json_sha256": seeded.TOKENIZER_JSON_SHA256,
            "tokenizer_revision": MODEL_REVISIONS[GLM_MODEL],
            "pinned_model": GLM_MODEL,
            "pinned_revision": MODEL_REVISIONS[GLM_MODEL],
            "checkpoint_dir": f"/hf-hub/models--zai-org--GLM-5.3-Flash/snapshots/{MODEL_REVISIONS[GLM_MODEL]}",
            # The digest and the distinct-token count of the real stream of seed 53, generator version 2.
            "token_ids_sha256": "b72027be2cc23b86e212485dc13b24b62969b583eae6ee40ac0124429f7cc15e",
            "unique_token_count": 126303,
            "sampling": "prompt = concatenated [offset, length] rotations of the seeded stream (see prompt specs)",
            "chunk_start_alignment": 4,
            "decode_contexts_sha256": None,
            "context_policy": context_policy,
            "repetition_evidence_manifest": {
                "schema_version": 1,
                "file": Path(fpm_benchmark_result_name("benchmark.json", rank)).with_suffix(".repetitions.jsonl").name,
                "sha256": None,
                "records": 0,
            },
        },
        serving_config={
            "enable_prefix_caching": True,
            "mamba_cache_mode": "align",
            "prefix_match_unit": None,
            "hash_block_size": 2176,
            "block_size": 2176,
            "need_mamba_block_aligned_split": True,
            "cache_dtype": "fp8_e4m3",
            "async_scheduling": False,
            "mamba_prefill_checkpoint": {"blocks": True, "alignment": 16},
        },
        kvwarm={
            "enabled": True,
            "warm_eligible": True,
            "skip_reason": None,
            "method": "native_prefix_cache_real_seed",
            "state_protocol": "glm53flash_prefix_cache_real_seed_v1",
            "max_batch": 32,
            "max_context": 131072,
        },
        producer={
            "instrumentation_revision": "54960177085413259859c88bd34ed0734d4c2ea9",
            "runtime_scheduler_revision": "9abd2ef0d908c4bb323e1b8956ea76a5772a1d41",
            "runtime_distribution": "ai-dynamo 1.7.0.dev20261109",
            "real_seed_port_source": "ai-dynamo/dynamo@99dae1f53e5a0534c274223ff9daa97f0b1fc2ea "
            "instrumented_scheduler._bench_realseed_*",
            "queued_metrics_port_source": "ai-dynamo/dynamo@9abd2ef0d908c4bb323e1b8956ea76a5772a1d41 "
            "instrumented_scheduler._compute_queued",
            "vllm_package_version": "0.33.0",
            "reviewed_scheduler_api_revision": "4ba787ec9959e566d3b587a796dff07673324da5",
            "runtime_source_manifest_sha256": hashlib.sha256(
                (PRODUCER_DIR / "runtime-source-sha256.json").read_bytes()
            ).hexdigest(),
            "overlay_sha256": hashlib.sha256(
                (PRODUCER_DIR / "glm53flash_prefix_scheduler.py").read_bytes()
            ).hexdigest(),
            "context_policy_version": 1,
            "warmup_repeats": 5,
            "measurement_repeats": 10,
        },
    )
    return payload


def _glm_seed_record(benchmark_id, lengths):
    slots = [slot for slot, length in enumerate(lengths) if length]
    seed = {
        "lengths": lengths,
        "specs": [[[131 * slot + 17 * benchmark_id, lengths[slot]]] for slot in slots],
        "request_ids": [f"run-seed-{i}" for i in range(len(slots))],
        "started_unix_ns": 1,
    }
    if slots:
        seed.update(completed_unix_ns=2, prefill_chunks=[[[0, lengths[slot]] for slot in slots]])
    return seed


def write_glm_rank(directory: Path, payload: dict) -> Path:
    """Write ``payload`` as ``benchmark.json`` and its sidecar of repetition evidence next to it.

    The sidecar holds one line per result row. As in the producer, a row's digest is the digest of its line without
    the line break, and the manifest holds the digest of the whole file. ``payload`` is updated in place with these
    values and the path of the artifact is returned. Rank 0 writes ``benchmark.json``. Another rank writes
    ``benchmark_dp<rank>.json`` with a sidecar of the same stem, as the engine names them.
    """
    directory.mkdir(parents=True, exist_ok=True)
    lines = []
    forward = _FIRST_ACCEPTED_FORWARD - 1
    for row in payload["results"]:
        point = row["point"]
        fpm = row["fpms"][0]
        raw = fpm.get("benchmark_measurement", {}).get("raw_fpms")
        repetitions = []
        batch = point["batch_size"]
        if point["point_type"] == "decode":
            context, remainder = divmod(point["total_kv_read_tokens"], batch)
            chunks = [[0, context + int(i < remainder) - 1] for i in range(batch)]
        elif point.get("rows"):
            chunks = [[prefix, fresh] for fresh, prefix in point["rows"]]
        else:
            prefix, kv_remainder = divmod(point["total_kv_read_tokens"], batch)
            fresh, new_remainder = divmod(point["total_prefill_tokens"], batch)
            chunks = [[prefix + int(i < kv_remainder), fresh + int(i < new_remainder)] for i in range(batch)]
        if point["point_type"] == "decode":
            rows = {"prompt": [n for _, n in chunks], "context": [n + 1 for _, n in chunks], "measured_decode_step": 2}
            block = payload["serving_config"]["hash_block_size"]
            seed_lengths = [(n - 1) // block * block for n in rows["prompt"]]
        else:
            rows = {"prefix": [prefix for prefix, _ in chunks], "new": [n for _, n in chunks]}
            seed_lengths = rows["prefix"]
        for index in range(15):
            observed = raw[index - 5] if isinstance(raw, list) and 5 <= index < 5 + len(raw) else None
            steps = 2 if point["point_type"] == "decode" else 1
            observed = observed if isinstance(observed, dict) else {}
            sample = observed.get("benchmark_sample")
            sample = sample if isinstance(sample, dict) else {}
            forward = sample.get("forward_index", forward + (3 if steps == 2 else 1))
            if not sample:
                sample = _glm_forward_sample(point, fpm["wall_time"], forward, steps - 1)
            measured = {
                "counter_id": point["benchmark_id"],
                "dp_rank": payload["dp"]["rank"],
                "scheduled_requests": _glm_scheduled(point),
                "wall_time": fpm["wall_time"],
                **observed,
                "benchmark_sample": {**sample, "forward_index": forward, "sample_index": steps - 1},
            }
            fpms = [measured]
            if steps == 2:
                first = copy.deepcopy(measured)
                first["scheduled_requests"] = {
                    **_glm_scheduled(point),
                    "sum_decode_kv_tokens": point["total_kv_read_tokens"] - point["batch_size"],
                }
                first["benchmark_sample"] = _glm_forward_sample(point, first["wall_time"], forward - 1, 0)
                boundary = measured["benchmark_sample"].get("timing", {}).get("start_monotonic")
                if type(boundary) in (int, float):
                    first["benchmark_sample"]["timing"].update(
                        start_monotonic=boundary - first["wall_time"], end_monotonic=boundary
                    )
                fpms.insert(0, first)
            specs = []
            salts = []
            for slot, (prefix, fresh) in enumerate(chunks):
                base = 131 * slot + 17 * point["benchmark_id"]
                salt = f"run-p{point['benchmark_id']}-s{slot}"
                if steps == 2:
                    specs.append([[base, fresh]])
                elif prefix:
                    specs.append([[base, prefix], [base + prefix + 1 + 7 * (index + 1), fresh]])
                else:
                    specs.append([[base + 53 * index, fresh]])
                    salt += f"-r{index}"
                salts.append(salt)
            repetitions.append(
                {
                    "attempt": index,
                    "repetition": index,
                    "role": "warmup" if index < 5 else "measurement",
                    "prompt_specs": specs,
                    "salts": salts,
                    "fpms": fpms,
                    "prefill_chunks": [chunks],
                    "scheduled_token_counts": [
                        item["scheduled_requests"]["sum_prefill_tokens"]
                        + item["scheduled_requests"]["num_decode_requests"]
                        for item in fpms
                    ],
                    "dispatches": [
                        {
                            key: value
                            for key, value in item["benchmark_sample"].get("cudagraph", {}).items()
                            if key != "status"
                        }
                        for item in fpms
                    ],
                }
            )
            if steps == 2:
                # Every seeded prompt has an uncached suffix before the two pure decode outputs.
                total = point["total_kv_read_tokens"] - point["batch_size"]
                repetitions[-1]["scheduled_token_counts"].insert(0, total)
                repetitions[-1]["dispatches"].insert(
                    0,
                    {
                        "runtime_mode": "NONE",
                        "num_padded_tokens": total,
                        "num_unpadded_tokens": total,
                        "num_paddings": 0,
                    },
                )
        record = {
            "benchmark_id": point["benchmark_id"],
            "point_type": point["point_type"],
            "rows": rows,
            "seed": _glm_seed_record(point["benchmark_id"], seed_lengths),
            "repetitions": repetitions,
            "rejected_repetitions": [],
        }
        lines.append(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
    for row, line in zip(payload["results"], lines, strict=True):
        row["repetition_evidence_sha256"] = hashlib.sha256(line).hexdigest()
    sidecar = b"".join(line + b"\n" for line in lines)
    manifest = payload["input_provenance"]["repetition_evidence_manifest"]
    manifest.update(sha256=hashlib.sha256(sidecar).hexdigest(), records=len(lines))
    (directory / manifest["file"]).write_bytes(sidecar)
    artifact = directory / fpm_benchmark_result_name("benchmark.json", payload["dp"]["rank"])
    artifact.write_text(json.dumps(payload))
    return artifact


def _glm_producer_shape(tmp_path, breakage=None):
    """Rewrite a GLM-5.3-Flash rank artifact into the shape that the producer writes on Dynamo 1.7.

    The fake of the native scheduler runs the producer once for each phase. Its measurement protocol and the
    ``benchmark_sample`` of its first measured repetition are the templates. Each point then gets the record of the
    native save as the producer rewrites it: ten raw samples of the point's own FPM, each numbered by its position and
    with its own timing interval, and the producer's upper median of samples 1 to 9 as the retained wall time. With no
    global warm-up, Dynamo records an empty warm-up list. ``breakage`` moves the timing interval of one raw sample
    (``interval``) or moves the retained wall time to the slowest repetition (``median``), in the first point of each
    artifact.
    """
    from collector.fpm_forward.measurement_evidence import _content_key

    from .test_fpm_glm53flash_prefix_seed import Engine, Point, _run_prefill_point, make_scheduler
    from .test_fpm_glm53flash_prefix_seed import run as run_producer

    templates, estimates = {}, {}
    with pytest.MonkeyPatch.context() as patch:
        module = load_producer(patch)
        for phase, point in (
            ("prefill", Point("prefill", 1, 1, 32, 120, rows=[[32, 120]])),
            ("decode", Point("decode", 1, 3, 0, 3 * 201)),
        ):
            (tmp_path / f"producer-{phase}").mkdir(parents=True)
            scheduler = make_scheduler(module, tmp_path / f"producer-{phase}", [point])
            if phase == "prefill":
                _run_prefill_point(scheduler, measured_walls=[0.4] * 10)
            else:
                run_producer(scheduler, Engine(scheduler), "decode")
            ((produced,),) = [result.fpms for result in scheduler._bench_results]
            measurement = produced["benchmark_measurement"]
            assert (measurement["expected_internal_samples"], measurement["estimate"]["method"]) == (
                10,
                "adjacent_upper_median",
            )
            templates[phase] = measurement["raw_fpms"][0]["benchmark_sample"]
            estimates[phase] = measurement["estimate"]
        protocol = scheduler._bench_measurement_protocol()

    def shape(phase, payload):
        payload["measurement_protocol"] = copy.deepcopy(protocol)
        payload["warmup_evidence"] = {"status": "recorded", "records": []}
        forward = _FIRST_ACCEPTED_FORWARD
        for position, (row, group) in enumerate(zip(payload["results"], payload["iteration_groups"], strict=True)):
            fpm = group["rank_results"][0]["fpms"][0]
            assert row["fpms"][0] is fpm
            del fpm["benchmark_measurement"]
            walls = [fpm["wall_time"] * (1 + 0.01 * (index - 4)) for index in range(10)]
            tokens = row["point"]["total_prefill_tokens"] or row["point"]["batch_size"]
            samples = []
            forward += 17 if phase == "decode" else 5
            for index, wall in enumerate(walls):
                sample = copy.deepcopy(templates[phase])
                start = 100.0 * forward
                # The producer numbers each raw sample by its position, as Dynamo's merge requires.
                sample["sample_index"] = index
                sample["forward_index"] = forward
                sample["timing"].update(start_monotonic=start, end_monotonic=start + wall)
                sample["cudagraph"].update(num_unpadded_tokens=tokens, num_padded_tokens=tokens, num_paddings=0)
                # A decode repetition has one preparation and two pure decode forwards.
                forward += 3 if phase == "decode" else 1
                raw = {**copy.deepcopy(fpm), "wall_time": wall, "benchmark_sample": sample}
                if phase == "decode":
                    raw["kvwarm_steady_sample"] = True
                samples.append(raw)
            if phase == "decode":
                fpm["kvwarm_steady_sample"] = True
            # The producer's reduction: the upper median of the samples that its estimate names.
            chosen = sorted(walls[index] for index in estimates[phase]["raw_sample_indices"])
            fpm["wall_time"] = group["wall_time"] = chosen[len(chosen) // 2]
            fpm["benchmark_measurement"] = {
                "schema_version": 1,
                "point_key": _content_key(row["point"]),
                "dp_rank": 0,
                # The producer injects no prompt hashes.
                "prompts": {"status": "unavailable", "sha256": None, "requests": []},
                "preparation": {
                    "grid_digest": payload["grid_digest"],
                    "completed_points_before": position,
                    "kv_seed_regime": row["kv_seed_regime"],
                    "warmup_records_before": 0,
                },
                "expected_internal_samples": 10,
                "raw_fpms": samples,
                "estimate": copy.deepcopy(estimates[phase]),
            }
        first = payload["iteration_groups"][0]["rank_results"][0]["fpms"][0]
        if breakage == "interval":
            first["benchmark_measurement"]["raw_fpms"][3]["benchmark_sample"]["timing"]["start_monotonic"] -= 0.1
        elif breakage == "median":
            # The slowest repetition instead of the median.
            first["wall_time"] = max(sample["wall_time"] for sample in first["benchmark_measurement"]["raw_fpms"])
            payload["iteration_groups"][0]["wall_time"] = first["wall_time"]
        groups = payload["iteration_groups"]
        payload["timing"]["measured_iteration_seconds"] = sum(group["wall_time"] for group in groups)

    return shape


def _pod(tmp_path: Path, cell: FPMCell, *, backend_version: str = "0.33.0") -> Path:
    """The pod folder of a launch whose Collector provenance names the vLLM runtime ``backend_version``."""
    pod = tmp_path / "raw" / "node0000"
    pod.mkdir(parents=True)
    provenance = pod / "collector-provenance.json"
    _write_provenance(provenance, cell_id=cell.cell_id, plan_sha256=PLAN_SHA256, attempt_id=ATTEMPT_ID)
    record = json.loads(provenance.read_text())
    record["runtime"]["backend_version"] = backend_version
    provenance.write_text(json.dumps(record))
    return pod


def _validate(tmp_path: Path, cell: FPMCell):
    return validate_native_collection(
        cell, tmp_path / "raw", expected_plan_sha256=PLAN_SHA256, expected_attempt_id=ATTEMPT_ID
    )


def _glm_plan() -> SimpleNamespace:
    """The parts of a collection plan that publication reads, for the GLM-5.3-Flash checkpoint."""
    return SimpleNamespace(
        sha256=PLAN_SHA256,
        aic_revision="test-revision",
        model_path=GLM_MODEL,
        system="gb300",
        backend="vllm",
        options=SimpleNamespace(warmup_iterations=0),
        capability=SimpleNamespace(
            support_level="native_runtime",
            template_id=GENERIC_RUNTIME_TEMPLATE_ID,
            template_version=1,
            aic_database_version="0.33.0",
        ),
    )


def _restamp(measurement, stamps: list[str], regime: str):
    """The measurement of a point that carries ``stamps`` and whose row reports ``regime``."""
    return replace(
        measurement, point={**measurement.point, "sample_reasons": ["explicit", *stamps]}, kv_seed_regime=regime
    )


def _publish(monkeypatch, tmp_path: Path, cell: FPMCell, collection: NativeCollection, plan=None) -> list[dict]:
    """Publish ``collection`` as if the native validator had returned it.

    The validator refuses artifacts that the producer never writes, such as a GLM decode artifact with a warm-up
    skip. A test starts from a collection that the validator accepted and changes it, to reach the publication rules.
    The tests of this helper write plain artifacts without measurement records, which the measurement record reader
    refuses. The reader also refuses a collection whose points, row regimes or wall times differ from the artifact, as
    a restamped point with a new stamp or regime does. So it is replaced too, and other tests of this file publish
    through the real reader.
    """
    monkeypatch.setattr(database, "validate_native_collection", lambda *_args, **_kwargs: collection)
    monkeypatch.setattr(database, "extract_measurement_evidence", lambda *_args, **_kwargs: {})
    return database.aggregate_cell(plan or _glm_plan(), cell, tmp_path, expected_attempt_id=ATTEMPT_ID)


def test_glm_producer_artifact_validates_and_selects_its_points(tmp_path):
    cell = glm_cell("prefill")
    write_glm_rank(_pod(tmp_path, cell), glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED]))
    collection = _validate(tmp_path, cell)
    assert [m.kv_seed_regime for m in collection.points] == ["not_applicable", "real_prefix"]
    assert collection.input_provenance["source"] == "seeded_tokens"
    selected = select_native_measurements(collection, cell_id=cell.cell_id)
    assert [m.point["total_kv_read_tokens"] for m in selected] == [0, 2176]


def test_glm_producer_decode_artifact_validates(tmp_path):
    cell = glm_cell("decode")
    write_glm_rank(_pod(tmp_path, cell), glm_native_payload("decode", points=DECODE_POINTS))
    collection = _validate(tmp_path, cell)
    assert [m.point["batch_size"] for m in collection.points] == [1, 2]
    assert {m.kv_seed_regime for m in collection.points} == {"real_kv"}
    assert collection.kvwarm_meta["method"] == "native_prefix_cache_real_seed"


def test_glm_producer_artifact_without_repetition_evidence_is_refused(tmp_path):
    cell = glm_cell("prefill")
    pod = _pod(tmp_path, cell)
    write_glm_rank(pod, glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED]))
    (pod / EVIDENCE_FILE).unlink()
    with pytest.raises(ValueError, match="native GLM-5.3-Flash result lacks valid repetition_evidence_manifest"):
        _validate(tmp_path, cell)


@pytest.mark.parametrize("count", [None, 9, 10, 11])
def test_glm_collection_requires_all_ten_saved_raw_samples_for_each_point(tmp_path, count):
    from collector.fpm_forward.runner import _recover_completed_attempt, _runtime_collection_summary

    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=DECODE_POINTS)
    _glm_producer_shape(tmp_path)("decode", payload)
    record = payload["results"][-1]["fpms"][0]["benchmark_measurement"]
    if count is None:
        del record["raw_fpms"]
    else:
        record["raw_fpms"] = (record["raw_fpms"] * 2)[:count]
    cell_dir = tmp_path / "cells" / cell.cell_id
    write_glm_rank(_pod(cell_dir, cell), payload)
    entry = {"status": "failed", "attempt_id": ATTEMPT_ID}
    recovered = _recover_completed_attempt(_glm_plan(), cell, tmp_path, entry)
    if count == 10:
        assert recovered["status"] == "passed"
        return
    assert recovered is None
    with pytest.raises(ValueError, match="expected 10 saved raw samples"):
        _runtime_collection_summary(
            cell, cell_dir / "raw", expected_plan_sha256=PLAN_SHA256, expected_attempt_id=ATTEMPT_ID
        )


def test_glm_producer_row_regime_must_follow_its_point(tmp_path):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=DECODE_POINTS)
    payload["results"][0]["kv_seed_regime"] = "real_prefix"
    write_glm_rank(_pod(tmp_path, cell), payload)
    with pytest.raises(ValueError, match="native GLM-5.3-Flash result lacks valid kv_seed_regime"):
        _validate(tmp_path, cell)


def test_unknown_execution_mode_is_refused(tmp_path):
    cell = glm_cell("prefill")
    payload = glm_native_payload("prefill", points=[PREFILL_COLD])
    payload["execution_mode"] = "graph"
    write_glm_rank(_pod(tmp_path, cell), payload)
    with pytest.raises(ValueError, match="native execution identity cell has an unaudited execution mode: 'graph'"):
        _validate(tmp_path, cell)


def test_v41_artifacts_keep_their_contract(tmp_path):
    identity = ("c" * 64, "full", "hbm_tp_sharded", "text")
    cell = replace(_cell(phase="prefill", strategy="pure_tp"), execution_identity=identity, input_text_sha256="a" * 64)
    payload = _native_payload(phase="prefill", rank=0, dp=1)
    payload.update(
        execution_identity=dict(zip(EXECUTION_COLUMNS, identity, strict=True)),
        execution_mode="eager",
        input_provenance={
            "source": "tokenizer_text",
            "text_sha256": "a" * 64,
            "token_ids_sha256": "b" * 64,
            "tokenizer_revision": "pinned",
            "token_count": 100,
            "unique_token_count": 20,
        },
    )
    (_pod(tmp_path, cell) / "benchmark.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="V4.1 native result lacks token-stream manifest"):
        _validate(tmp_path, cell)


_V41_IDENTITY = ("c" * 64, "full", "hbm_tp_sharded", "text")


def test_v41_cell_refuses_an_artifact_that_declares_the_glm_contract(tmp_path):
    # The frozen cell, not the artifact, selects the producer contract. A V4.1 artifact that declares the GLM mode
    # with its own execution identity and the GLM provenance would otherwise skip the V4.1 eager and text checks.
    cell = replace(
        _cell(phase="prefill", strategy="pure_tp"), execution_identity=_V41_IDENTITY, input_text_sha256="a" * 64
    )
    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    payload["execution_identity"] = dict(zip(EXECUTION_COLUMNS, _V41_IDENTITY, strict=True))
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)
    with pytest.raises(ValueError) as error:
        _validate(tmp_path, cell)
    assert str(error.value) == (
        f"native execution identity cell expects execution mode 'eager', found 'native_graph_policy': {artifact}"
    )


def test_glm_cell_refuses_an_artifact_that_declares_the_v41_contract(tmp_path):
    # The reverse case: the GLM cell accepts only the GLM producer's mode, whatever V4.1 evidence the artifact holds.
    cell = glm_cell("prefill")
    payload = _native_payload(phase="prefill", rank=0, dp=1)
    payload.update(
        execution_identity=dict(zip(EXECUTION_COLUMNS, glm_identity(), strict=True)),
        execution_mode="eager",
        input_provenance={
            "source": "tokenizer_text",
            "text_sha256": "a" * 64,
            "token_ids_sha256": "b" * 64,
            "tokenizer_revision": "pinned",
            "token_count": 100,
            "unique_token_count": 20,
        },
    )
    artifact = _pod(tmp_path, cell) / "benchmark.json"
    _write_v41_token_streams(payload, artifact)
    artifact.write_text(json.dumps(payload))
    with pytest.raises(ValueError) as error:
        _validate(tmp_path, cell)
    assert str(error.value) == (
        f"native execution identity cell expects execution mode 'native_graph_policy', found 'eager': {artifact}"
    )


def test_cell_without_an_audited_contract_refuses_an_audited_mode(tmp_path):
    # An execution identity whose Engram residency no producer contract has stays refused, whatever mode it declares.
    identity = ("c" * 64, "full", "cpu_offloaded", "text")
    cell = SimpleNamespace(execution_identity=identity, input_text_sha256="a" * 64)
    payload = {"execution_identity": dict(zip(EXECUTION_COLUMNS, identity, strict=True)), "execution_mode": "eager"}
    path = tmp_path / "benchmark.json"
    with pytest.raises(ValueError) as error:
        _validate_execution_provenance(cell, payload, path)
    assert str(error.value) == (
        f"native execution identity cell has no audited producer contract: 'cpu_offloaded': {path}"
    )


def _drop_a_line(payload: dict, sidecar: Path) -> None:
    lines = sidecar.read_bytes().splitlines(keepends=True)[:-1]
    sidecar.write_bytes(b"".join(lines))
    payload["input_provenance"]["repetition_evidence_manifest"]["sha256"] = hashlib.sha256(b"".join(lines)).hexdigest()


def _add_a_line(payload: dict, sidecar: Path) -> None:
    raw = sidecar.read_bytes() + b'{"benchmark_id":99}\n'
    sidecar.write_bytes(raw)
    manifest = payload["input_provenance"]["repetition_evidence_manifest"]
    manifest.update(sha256=hashlib.sha256(raw).hexdigest(), records=len(raw.splitlines()))


def _evidence(payload: dict) -> dict:
    return payload["input_provenance"]


def _rewrite_sidecar(payload: dict, sidecar: Path, lines: list[bytes]) -> None:
    """Write ``lines`` as the sidecar, each with a line break, and give the manifest their digest and their count."""
    raw = b"".join(line + b"\n" for line in lines)
    sidecar.write_bytes(raw)
    manifest = payload["input_provenance"]["repetition_evidence_manifest"]
    manifest.update(sha256=hashlib.sha256(raw).hexdigest(), records=len(lines))


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda record: record.pop("repetitions"), "5 warmups and 10 measurements"),
        (lambda record: record["repetitions"].pop(4), "5 warmups and 10 measurements"),
        (lambda record: record["repetitions"][4].update(role="measurement"), "invalid accepted warmup"),
        (lambda record: record["repetitions"][5].update(repetition=4), "invalid accepted measurement"),
        (lambda record: record["repetitions"][5].update(attempt=4), "invalid accepted measurement"),
        (
            lambda record: record["repetitions"][4].update(rejection_reason="missing dispatch"),
            "invalid accepted warmup",
        ),
        (lambda record: record["repetitions"][4].update(fpms=[]), "invalid forward for warmup"),
        (lambda record: record["repetitions"][4]["fpms"].append({}), "invalid forward for warmup"),
        (
            lambda record: record["repetitions"][5]["fpms"][-1]["benchmark_sample"]["cudagraph"].update(
                runtime_mode="NONE"
            ),
            "differs from its saved raw sample",
        ),
        (
            lambda record: record["repetitions"][4]["fpms"][-1]["scheduled_requests"].update(sum_prefill_tokens=0),
            "prefix or new tokens",
        ),
        (
            lambda record: record["repetitions"][4]["fpms"][-1]["benchmark_sample"].update(forward_index=3),
            "repeated or unordered forward",
        ),
        (
            lambda record: record["repetitions"][5]["fpms"][-1].update(wall_time=9.0),
            "differs from its saved raw sample",
        ),
        (lambda record: record.update(point_type="decode"), "5 warmups and 10 measurements"),
    ],
)
def test_glm_publication_checks_the_contents_of_each_repetition(tmp_path, change, expected):
    cell = glm_cell("prefill")
    payload = glm_native_payload("prefill", points=[PREFILL_COLD])
    _glm_producer_shape(tmp_path)("prefill", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)
    _check_altered_repetition(tmp_path, cell, payload, artifact, change, expected)


@pytest.mark.parametrize(
    "change",
    [
        lambda record: record["repetitions"][4]["fpms"].pop(0),
        lambda record: record["repetitions"][4]["fpms"][0]["scheduled_requests"].update(num_decode_requests=2),
        lambda record: record["repetitions"][4]["fpms"][0]["scheduled_requests"].update(sum_decode_kv_tokens=4096),
    ],
    ids=["missing-first-step", "wrong-first-batch", "wrong-first-kv-count"],
)
def test_glm_publication_requires_both_decode_steps(tmp_path, change):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=[DECODE_POINTS[0]])
    _glm_producer_shape(tmp_path)("decode", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)
    _check_altered_repetition(tmp_path, cell, payload, artifact, change, "invalid forward for warmup")


@pytest.mark.parametrize(
    ("phase", "step", "change", "expected"),
    [
        ("prefill", 0, "wall", "contradicts its local timing interval"),
        ("prefill", 0, "dispatch", "dispatch receipt"),
        ("decode", 0, "interval", "contradicts its local timing interval"),
        ("decode", 0, "dispatch", "dispatch receipt"),
        ("decode", 0, "shifted", "inter-output interval must start at the preceding output"),
        ("decode", 1, "basis", "timing basis or dispatch receipt"),
    ],
)
def test_glm_publication_checks_unretained_forward_evidence(tmp_path, phase, step, change, expected):
    cell = glm_cell(phase)
    payload = glm_native_payload(phase, points=[PREFILL_COLD if phase == "prefill" else DECODE_POINTS[0]])
    _glm_producer_shape(tmp_path)(phase, payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def corrupt(record):
        # Exercise the prefill warmup, the first decode of a measurement, and the steady decode of a warmup.
        repetition = record["repetitions"][5 if phase == "decode" and step == 0 else 0]
        fpm = repetition["fpms"][step]
        if change == "wall":
            fpm["wall_time"] = 3600.0
        elif change == "dispatch":
            repetition["dispatches"][-len(repetition["fpms"]) + step] = None
        elif change == "shifted":
            timing = fpm["benchmark_sample"]["timing"]
            timing["start_monotonic"] += 3600
            timing["end_monotonic"] += 3600
        elif change == "interval":
            fpm["benchmark_sample"]["timing"]["end_monotonic"] += 90
        else:
            fpm["benchmark_sample"]["timing"]["basis"] = "schedule_to_output"

    _check_altered_repetition(tmp_path, cell, payload, artifact, corrupt, expected)


@pytest.mark.parametrize(
    ("phase", "repetition_index", "step", "fault"),
    [
        ("prefill", 0, 0, "dispatch"),
        ("prefill", 5, 0, "dispatch"),
        ("decode", 5, 0, "dispatch"),
        ("decode", 0, 1, "dispatch"),
        ("prefill", 0, 0, "scheduled"),
        ("decode", 5, 0, "scheduled"),
        ("decode", 0, 1, "short-list"),
        ("decode", 0, 1, "boolean"),
    ],
)
def test_glm_publication_matches_each_dispatch_to_its_scheduled_tokens(tmp_path, phase, repetition_index, step, fault):
    cell = glm_cell(phase)
    payload = glm_native_payload(phase, points=[PREFILL_COLD if phase == "prefill" else DECODE_POINTS[0]])
    _glm_producer_shape(tmp_path)(phase, payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)
    assert len(database.aggregate_cell(_glm_plan(), cell, tmp_path, expected_attempt_id=ATTEMPT_ID)) == 1

    def corrupt(record):
        repetition = record["repetitions"][repetition_index]
        wrong = 1 if phase == "prefill" else 64
        if fault == "short-list":
            repetition["scheduled_token_counts"].pop()
        elif fault == "scheduled":
            repetition["scheduled_token_counts"][step] = wrong
        elif fault == "boolean":
            repetition["scheduled_token_counts"][step] = True
        else:
            fpm = repetition["fpms"][step]
            graph = fpm["benchmark_sample"]["cudagraph"]
            receipt = {
                "runtime_mode": "FULL" if wrong == 1 else "PIECEWISE",
                "num_unpadded_tokens": wrong,
                "num_padded_tokens": wrong,
                "num_paddings": 0,
            }
            graph.update(receipt)
            output = step - len(repetition["fpms"])
            repetition["dispatches"][output] = receipt
            repetition["scheduled_token_counts"][output] = wrong
            if phase == "prefill" and repetition_index == 5:
                # All three copies of the retained observation can agree while naming the wrong workload.
                payload["results"][0]["fpms"][0]["benchmark_measurement"]["raw_fpms"][0]["benchmark_sample"][
                    "cudagraph"
                ].update(receipt)

    expected = "scheduled token count"
    if fault == "dispatch":
        expected = (
            "prefill chunk contradicts the scheduled token counts"
            if phase == "prefill"
            else "dispatch differs from the scheduled token count 1 for"
        )
    _check_altered_repetition(tmp_path, cell, payload, artifact, corrupt, expected)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("prefix", "prefix or new tokens"),
        ("rejected-chunk", "scheduled token counts|prefix or new tokens"),
        ("reused-id", "invalid accepted"),
        ("missing-id", "complete attempt history"),
        ("trailing-reject", "complete attempt history"),
        ("rejected-dispatch", "unavailable rejected forward dispatch"),
        ("absent-dispatch", "contradicts its dispatch"),
        ("observed-dispatch", "contradicts its dispatch"),
        ("discarded-rank", "rank, point or sample"),
        ("discarded-forward", "repeated or unordered"),
        ("discarded-completed-late", "starts before the preceding output"),
        ("discarded-without-index", "lacks its recorded identity"),
        ("discarded-without-timing", "lacks its recorded identity"),
        ("discarded-prefill-basis", "invalid timing basis"),
        ("discarded-unknown-start", "clock required"),
        ("discarded-unknown-zero", None),
        ("discarded-unknown-inter-output", "clock required"),
        ("discarded-without-start", "lacks its recorded identity"),
        ("discarded-missing-kv", "prefix or new tokens"),
        ("accepted-missing-chunks", "prefill_chunks"),
        ("repeated-suffix", "suffix rotation"),
        ("singleton-variance", "variance"),
        ("partial-cache-hit", "cached prefix"),
        ("discarded-missing-chunks", "prefill_chunks"),
        ("discarded-unfinished", "finish the prompts"),
        ("overlapping-discarded", "starts before the preceding output"),
        ("false-rejection", "do not support the rejection reason"),
        ("missing-reason", "rejection reason"),
        ("extra-prefill-dispatch", "invalid|missing dispatch"),
    ],
)
def test_glm_publication_accounts_for_each_attempt_and_its_measured_chunks(tmp_path, fault, reason):
    cell = glm_cell("prefill")
    payload = glm_native_payload("prefill", points=[PREFILL_CACHED])
    _glm_producer_shape(tmp_path)("prefill", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def corrupt(record):
        warmup = record["repetitions"][0]
        warmup["prefill_chunks"] = [[[PREFILL_CACHED["total_kv_read_tokens"], PREFILL_CACHED["total_prefill_tokens"]]]]
        if fault == "repeated-suffix":
            record["repetitions"][1]["prompt_specs"][0][1][0] = warmup["prompt_specs"][0][1][0]
            return
        if fault == "accepted-missing-chunks":
            del warmup["prefill_chunks"]
            return
        if fault == "prefix":
            warmup["prefill_chunks"][0][0][0] = 0
            return
        if fault == "extra-prefill-dispatch":
            warmup["scheduled_token_counts"].insert(0, 1)
            warmup["dispatches"].insert(
                0, {"runtime_mode": "NONE", "num_padded_tokens": 1, "num_unpadded_tokens": 1, "num_paddings": 0}
            )
            return
        rejected = copy.deepcopy(warmup)
        for repetition in record["repetitions"]:
            repetition["attempt"] += 1
            repetition["prompt_specs"][0][1][0] += 7
        rejected.pop("role")
        rejected.pop("repetition")
        fpm = rejected["fpms"][0]
        sample = fpm["benchmark_sample"]
        sample.update(forward_index=0, cudagraph={"status": "unavailable"})
        timing = sample["timing"]
        accepted_start = timing["start_monotonic"]
        timing.update(start_monotonic=accepted_start - fpm["wall_time"], end_monotonic=accepted_start)
        rejected["dispatches"][0] = None
        rejected.update(attempt=0, rejection_reason="missing actual graph dispatch receipt")
        record["rejected_repetitions"] = [rejected]
        if fault == "singleton-variance":
            rejected["fpms"][0]["scheduled_requests"]["var_prefill_length"] = 99
        elif fault == "partial-cache-hit":
            rejected["prefill_chunks"][0][0] = [4, 2236]
            rejected["fpms"][0]["scheduled_requests"].update(sum_prefill_kv_tokens=4, sum_prefill_tokens=2236)
            rejected["scheduled_token_counts"][0] = 2236
        elif fault == "rejected-chunk":
            rejected["prefill_chunks"][0][0][1] = 4
        elif fault == "reused-id":
            rejected["attempt"] = warmup["attempt"]
            rejected["prompt_specs"][0][1][0] += 7
        elif fault == "missing-id":
            record["repetitions"][-1]["attempt"] += 1
            record["repetitions"][-1]["prompt_specs"][0][1][0] += 7
        elif fault == "trailing-reject":
            rejected["attempt"] = len(record["repetitions"]) + 1
            rejected["prompt_specs"][0][1][0] += 7 * rejected["attempt"]
        elif fault in {"absent-dispatch", "false-rejection"}:
            rejected["fpms"][0]["benchmark_sample"]["cudagraph"] = warmup["fpms"][0]["benchmark_sample"]["cudagraph"]
            if fault == "false-rejection":
                rejected["dispatches"] = warmup["dispatches"]
        elif fault == "observed-dispatch":
            rejected["dispatches"] = warmup["dispatches"]
        elif fault == "discarded-rank":
            rejected["fpms"][0]["dp_rank"] = 1
        elif fault == "discarded-forward":
            rejected["fpms"][0]["benchmark_sample"]["forward_index"] = warmup["fpms"][0]["benchmark_sample"][
                "forward_index"
            ]
        elif fault in {"discarded-completed-late", "overlapping-discarded"}:
            end = accepted_start + (1 if fault == "discarded-completed-late" else fpm["wall_time"] / 2)
            timing.update(start_monotonic=end - fpm["wall_time"], end_monotonic=end)
        elif fault == "discarded-prefill-basis":
            rejected["fpms"][0]["benchmark_sample"]["timing"]["basis"] = "inter_output"
        elif fault in {"discarded-without-index", "discarded-without-timing"}:
            del rejected["fpms"][0]["benchmark_sample"]["forward_index" if fault.endswith("index") else "timing"]
        elif fault in {
            "discarded-unknown-start",
            "discarded-unknown-zero",
            "discarded-unknown-inter-output",
            "discarded-without-start",
        }:
            timing = rejected["fpms"][0]["benchmark_sample"]["timing"]
            if fault == "discarded-without-start":
                del timing["start_monotonic"]
            else:
                timing["start_monotonic"] = None
                if fault != "discarded-unknown-start":
                    rejected["fpms"][0]["wall_time"] = 0
                if fault == "discarded-unknown-inter-output":
                    timing["basis"] = "inter_output"
        elif fault == "discarded-missing-chunks":
            del rejected["prefill_chunks"]
        elif fault == "discarded-missing-kv":
            del rejected["fpms"][0]["scheduled_requests"]["sum_prefill_kv_tokens"]
            rejected["rejection_reason"] = "measured_kv_read_mismatch"
        elif fault == "discarded-unfinished":
            rejected["prefill_chunks"][0][0][0] = 0
            rejected["fpms"][0]["scheduled_requests"]["sum_prefill_kv_tokens"] = 0
            rejected["rejection_reason"] = "measured_kv_read_mismatch"
        elif fault == "missing-reason":
            del rejected["rejection_reason"]
        else:
            rejected["fpms"][0]["benchmark_sample"]["cudagraph"].update(
                num_padded_tokens=1, num_unpadded_tokens=1, num_paddings=0
            )

    _check_altered_repetition(tmp_path, cell, payload, artifact, corrupt, reason)


@pytest.mark.parametrize("start_offset", [-0.5, 0, 0.5], ids=["overlap", "touching", "gap"])
def test_discarded_schedule_starts_at_or_after_the_previous_output(tmp_path, start_offset):
    cell = glm_cell("prefill")
    payload = glm_native_payload("prefill", points=[PREFILL_CACHED])
    _glm_producer_shape(tmp_path)("prefill", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def insert_rejection(record):
        repetitions = record["repetitions"]
        previous = repetitions[0]["fpms"][0]["benchmark_sample"]
        previous["forward_index"] -= 1  # Leave room for the discarded forward between the first two warmups.
        rejected = copy.deepcopy(repetitions[1])
        for repetition in repetitions[1:]:
            repetition["attempt"] += 1
            repetition["prompt_specs"][0][1][0] += 7
        rejected.pop("role")
        rejected.pop("repetition")
        rejected["rejection_reason"] = "missing actual graph dispatch receipt"
        rejected["dispatches"][0] = None
        fpm = rejected["fpms"][0]
        sample = fpm["benchmark_sample"]
        sample.update(forward_index=previous["forward_index"] + 1, cudagraph={"status": "unavailable"})
        start = previous["timing"]["end_monotonic"] + start_offset * fpm["wall_time"]
        sample["timing"].update(start_monotonic=start, end_monotonic=start + fpm["wall_time"])
        record["rejected_repetitions"] = [rejected]

    reason = "discarded forward starts before the preceding output" if start_offset < 0 else None
    _check_altered_repetition(tmp_path, cell, payload, artifact, insert_rejection, reason)


@pytest.mark.parametrize(
    ("rows", "explicit", "partition", "error"),
    [
        ([[64, 0], [64, 0]], False, False, None),
        ([[32, 0], [96, 0]], False, False, "default prefill split"),
        ([[32, 0], [96, 0]], True, False, None),
        ([[64, 2176], [64, 2176]], False, False, None),
        ([[64, 0], [64, 4352]], False, False, "default prefill split"),
        ([[64, 0], [64, 4352]], True, False, None),
        ([[32, 0], [96, 0]], False, True, "partition requires explicit"),
        ([[64, 0], [64, 0]], False, True, "partition requires explicit"),
        ([[32, 0], [96, 0]], True, True, None),
    ],
)
def test_glm_publication_reconciles_default_and_explicit_prefill_rows(tmp_path, rows, explicit, partition, error):
    from collector.fpm_forward.measurement_evidence import _content_key

    cell = glm_cell("prefill")
    cached = sum(prefix for _, prefix in rows)
    point = {**(PREFILL_CACHED if cached else PREFILL_COLD), "batch_size": 2, "total_prefill_tokens": 128}
    payload = glm_native_payload("prefill", points=[{**point, "total_kv_read_tokens": cached, "rows": rows}])
    _glm_producer_shape(tmp_path)("prefill", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def declare_point(_record):
        row = payload["results"][0]
        if not explicit:
            del row["point"]["rows"]
        if partition:
            row["point"]["partition"] = {"axis": "new", "high_count": 1, "fraction": 0.75}
        row["fpms"][0]["benchmark_measurement"]["point_key"] = _content_key(row["point"])

    _check_altered_repetition(tmp_path, cell, payload, artifact, declare_point, error)


@pytest.mark.parametrize(
    ("phase", "point", "field", "error"),
    [
        ("prefill", PREFILL_COLD, "seed", None),
        ("prefill", PREFILL_COLD, "cold-completion", "prefix seed"),
        ("prefill", PREFILL_COLD, "invalid-start", "prefix seed"),
        ("decode", {**DECODE_POINTS[0], "total_kv_read_tokens": 64}, "seed", None),
        ("prefill", PREFILL_CACHED, "seed", "prefix seed"),
        ("decode", DECODE_POINTS[0], "seed", "prefix seed"),
        ("prefill", PREFILL_CACHED, "lengths", "prefix seed"),
        ("prefill", PREFILL_CACHED, "specs", "prefix seed"),
        ("prefill", PREFILL_CACHED, "request_ids", "prefix seed"),
        ("prefill", PREFILL_CACHED, "started_unix_ns", "prefix seed"),
        ("prefill", PREFILL_CACHED, "completed_unix_ns", "prefix seed"),
        ("prefill", PREFILL_CACHED, "prefill_chunks", "prefix seed"),
        ("prefill", PREFILL_CACHED, "reversed", "prefix seed"),
    ],
)
def test_glm_publication_requires_completion_for_each_positive_seed(tmp_path, phase, point, field, error):
    cell = glm_cell(phase)
    payload = glm_native_payload(phase, points=[point])
    _glm_producer_shape(tmp_path)(phase, payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def remove_evidence(record):
        if field == "seed":
            del record["seed"]
        elif field == "cold-completion":
            record["seed"].update(completed_unix_ns=2, prefill_chunks=[])
        elif field == "invalid-start":
            record["seed"]["started_unix_ns"] = True
        elif field == "reversed":
            record["seed"]["started_unix_ns"] = record["seed"]["completed_unix_ns"] + 1
        else:
            del record["seed"][field]

    _check_altered_repetition(tmp_path, cell, payload, artifact, remove_evidence, error)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize(
    "fault", [None, "duplicate-id", "skipped-id", "swapped-ids", "different-namespace", "offset", "attempt-id", "clock"]
)
def test_glm_seed_matches_the_injected_requests_of_its_slots(tmp_path, phase, fault):
    cell = glm_cell(phase)
    prefill = {**PREFILL_CACHED, "batch_size": 2, "total_prefill_tokens": 128, "total_kv_read_tokens": 4352}
    payload = glm_native_payload(phase, points=[prefill if phase == "prefill" else DECODE_POINTS[1]])
    _glm_producer_shape(tmp_path)(phase, payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def alter(record):
        seed = record["seed"]
        seed["request_ids"] = ["run-seed-12", "run-seed-13"]
        for stage in record["repetitions"]:
            attempt = stage["attempt"]
            stage["request_ids"] = [f"run-r{attempt}-{14 + 2 * attempt + slot}" for slot in range(2)]
            stage["started_unix_ns"] = 3 + attempt
        if fault == "duplicate-id":
            seed["request_ids"][1] = seed["request_ids"][0]
        elif fault == "skipped-id":
            seed["request_ids"][1] = "run-seed-14"
        elif fault == "swapped-ids":
            seed["request_ids"].reverse()
        elif fault == "different-namespace":
            seed["request_ids"][1] = "other-seed-13"
            for stage in record["repetitions"]:
                stage["salts"][1] = f"other-p{record['benchmark_id']}-s1"
        elif fault == "offset":
            shift = seed["specs"][1][0][0] - seed["specs"][0][0][0]
            seed["specs"][1][0][0] -= shift
            for stage in record["repetitions"]:
                for segment in stage["prompt_specs"][1]:
                    segment[0] -= shift
        elif fault == "attempt-id":
            record["repetitions"][5]["request_ids"][1] = "run-r5-24"
        elif fault == "clock":
            seed["completed_unix_ns"] = record["repetitions"][0]["started_unix_ns"] + 1

    _check_altered_repetition(tmp_path, cell, payload, artifact, alter, "seed" if fault else None)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("changed_slot", [None, 0, -1])
@pytest.mark.parametrize("discarded", [False, True])
def test_glm_unseeded_decode_checks_every_prompt_rotation(tmp_path, batch, changed_slot, discarded):
    cell = glm_cell("decode")
    point = {**DECODE_POINTS[0], "batch_size": batch, "total_kv_read_tokens": 5 * batch}
    payload = glm_native_payload("decode", points=[point])
    payload["serving_config"].update(hash_block_size=4, block_size=4)
    _glm_producer_shape(tmp_path)("decode", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def rotate(record):
        assert record["seed"]["request_ids"] == []
        stage = _insert_discarded_decode(record) if discarded else record["repetitions"][0]
        if changed_slot is not None:
            stage["prompt_specs"][changed_slot][0][0] += 1

    _check_altered_repetition(
        tmp_path, cell, payload, artifact, rotate, "rotation" if changed_slot is not None else None
    )


@pytest.mark.parametrize("variance", [32 / 3, (32 / 3) * (1 - 1e-10), 1])
def test_glm_larger_partial_prefill_checks_the_minimum_possible_variance(tmp_path, variance):
    cell = glm_cell("prefill")
    prompts = [4, 8, 12, 16, 20, 24]
    point = {**PREFILL_COLD, "batch_size": 6, "total_prefill_tokens": sum(prompts), "rows": [[n, 0] for n in prompts]}
    payload = glm_native_payload("prefill", points=[point])
    _glm_producer_shape(tmp_path)("prefill", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def insert_discard(record):
        dropped = copy.deepcopy(record["repetitions"][0])
        dropped.pop("role")
        dropped.pop("repetition")
        for accepted in record["repetitions"]:
            accepted["attempt"] += 1
            for slot, segments in enumerate(accepted["prompt_specs"]):
                segments[0][0] += 53
                accepted["salts"][slot] = f"run-p{record['benchmark_id']}-s{slot}-r{accepted['attempt']}"
        dropped["prefill_chunks"] = [[[0, n] for n in group] for group in (prompts[:3], prompts[3:])]
        dropped["rejection_reason"] = "recorded 2 native FPMs, expected 1"
        (template,) = dropped["fpms"]
        dropped.update(fpms=[], dispatches=[], scheduled_token_counts=[])
        for index, chunks in enumerate(dropped["prefill_chunks"]):
            fpm = copy.deepcopy(template)
            count = sum(n for _, n in chunks)
            fpm["scheduled_requests"].update(
                num_prefill_requests=3,
                sum_prefill_tokens=count,
                var_prefill_length=variance if index == 0 else statistics.pvariance(prompts[3:]),
            )
            sample = fpm["benchmark_sample"]
            sample.update(sample_index=index, forward_index=index)
            sample["timing"].update(start_monotonic=float(index), end_monotonic=index + fpm["wall_time"])
            sample["cudagraph"].update(num_padded_tokens=count, num_unpadded_tokens=count)
            dropped["fpms"].append(fpm)
            dropped["dispatches"].append({k: v for k, v in sample["cudagraph"].items() if k != "status"})
            dropped["scheduled_token_counts"].append(count)
        record["rejected_repetitions"] = [dropped]

    _check_altered_repetition(tmp_path, cell, payload, artifact, insert_discard, "variance" if variance == 1 else None)


@pytest.mark.parametrize(
    ("partial", "variance", "error"),
    [
        (False, 1280, None),
        (False, 1279, "variance"),
        (False, -3, "variance"),
        (True, 256, None),
        (True, 1024, None),
        (True, 2304, None),
        (True, 0, "variance"),
        (True, 1, "variance"),
        (True, 257, "variance"),
        (True, 2305, "variance"),
        (True, float("inf"), "variance"),
        (True, float("nan"), "variance"),
        (True, False, "variance"),
    ],
)
def test_glm_discarded_prefill_variance_uses_whole_prompt_lengths(tmp_path, partial, variance, error):
    cell = glm_cell("prefill")
    fresh = [160, 192, 224, 256]
    point = {
        **PREFILL_CACHED,
        "batch_size": 4,
        "total_prefill_tokens": sum(fresh),
        "total_kv_read_tokens": 4 * 2176,
        "rows": [[n, 2176] for n in fresh],
    }
    payload = glm_native_payload("prefill", points=[point])
    _glm_producer_shape(tmp_path)("prefill", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def insert_discard(record):
        dropped = copy.deepcopy(record["repetitions"][0])
        dropped.pop("role")
        dropped.pop("repetition")
        for accepted in record["repetitions"]:
            accepted["attempt"] += 1
            for segments in accepted["prompt_specs"]:
                segments[1][0] += 7
        # Any two slots could own the first two chunks. All four finish in the last forward.
        pair = [[2176, 32], [2176, 32]]
        dropped["prefill_chunks"] = [pair, pair, [[2208, n - 32] for n in fresh]]
        dropped["rejection_reason"] = "recorded 3 native FPMs, expected 1"
        (template,) = dropped["fpms"]
        dropped.update(fpms=[], dispatches=[], scheduled_token_counts=[])
        variances = [variance, variance, 1280] if partial else [256, 256, variance]
        for index, chunks in enumerate(dropped["prefill_chunks"]):
            fpm = copy.deepcopy(template)
            count = sum(n for _, n in chunks)
            fpm["scheduled_requests"].update(
                num_prefill_requests=len(chunks),
                sum_prefill_kv_tokens=sum(start for start, _ in chunks),
                sum_prefill_tokens=count,
                var_prefill_length=variances[index],
            )
            sample = fpm["benchmark_sample"]
            sample.update(sample_index=index, forward_index=index)
            sample["timing"].update(start_monotonic=float(index), end_monotonic=index + fpm["wall_time"])
            sample["cudagraph"].update(num_padded_tokens=count, num_unpadded_tokens=count)
            dropped["fpms"].append(fpm)
            dropped["dispatches"].append({k: v for k, v in sample["cudagraph"].items() if k != "status"})
            dropped["scheduled_token_counts"].append(count)
        record["rejected_repetitions"] = [dropped]

    _check_altered_repetition(tmp_path, cell, payload, artifact, insert_discard, error)


@pytest.mark.parametrize("reused", [None, "offset", "salt"])
def test_glm_cold_prefill_identifies_the_prompt_of_each_measurement(tmp_path, reused):
    cell = glm_cell("prefill")
    point = {**PREFILL_CACHED, "batch_size": 2, "total_prefill_tokens": 5064, "total_kv_read_tokens": 4352}
    point["rows"] = [[5000, 0], [64, 4352]]
    payload = glm_native_payload("prefill", points=[point])
    _glm_producer_shape(tmp_path)("prefill", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def repeat_measurement(record):
        previous, current = record["repetitions"][6:8]
        if reused == "offset":
            current["prompt_specs"][0] = previous["prompt_specs"][0]
        elif reused == "salt":
            current["salts"][0] = previous["salts"][0]

    _check_altered_repetition(tmp_path, cell, payload, artifact, repeat_measurement, "cold prefill" if reused else None)


def _insert_discarded_decode(record, overlap=False):
    repetitions = record["repetitions"]
    for fpm in repetitions[0]["fpms"]:
        fpm["benchmark_sample"]["forward_index"] -= 3  # Make room before the next accepted warmup.
    previous = repetitions[0]["fpms"][-1]["benchmark_sample"]
    rejected = copy.deepcopy(repetitions[1])
    for repetition in repetitions[1:]:
        repetition["attempt"] += 1
    rejected.pop("role")
    rejected.pop("repetition")
    rejected["rejection_reason"] = "missing actual graph dispatch receipt"
    rejected["dispatches"][-1] = None
    rejected["fpms"][-1]["benchmark_sample"]["cudagraph"] = {"status": "unavailable"}
    start = previous["timing"]["end_monotonic"]
    for step, fpm in enumerate(rejected["fpms"]):
        sample = fpm["benchmark_sample"]
        sample["forward_index"] = previous["forward_index"] + 2 - int(overlap) + step
        sample["timing"].update(start_monotonic=start, end_monotonic=start + fpm["wall_time"])
        start += fpm["wall_time"]
    record["rejected_repetitions"] = [rejected]
    return rejected


@pytest.mark.parametrize("overlap", [False, True])
def test_discarded_decode_reserves_its_preparation_forward_after_the_previous_attempt(tmp_path, overlap):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=[DECODE_POINTS[0]])
    _glm_producer_shape(tmp_path)("decode", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)
    _check_altered_repetition(
        tmp_path,
        cell,
        payload,
        artifact,
        lambda r: _insert_discarded_decode(r, overlap),
        "discarded forward" if overlap else None,
    )


@pytest.mark.parametrize("step", [0, 1])
@pytest.mark.parametrize(
    ("context", "variance", "error"),
    [
        (8192, 0, None),
        (8192, 1, "variance"),
        (8192, -1, "variance"),
        (8192, "omit", "variance"),
        (8193, 0.25, None),
        (8193, 0, "variance"),
        (8193, 7, "variance"),
    ],
)
def test_glm_discarded_decode_variance_matches_the_context_step(tmp_path, step, context, variance, error):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=[{**DECODE_POINTS[1], "total_kv_read_tokens": context}])
    _glm_producer_shape(tmp_path)("decode", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def alter(record):
        scheduled = _insert_discarded_decode(record)["fpms"][step]["scheduled_requests"]
        if variance == "omit":
            del scheduled["var_decode_kv_tokens"]
        else:
            scheduled["var_decode_kv_tokens"] = variance

    _check_altered_repetition(tmp_path, cell, payload, artifact, alter, error)


@pytest.mark.parametrize("completed_prompts", [0, 1, 2])
def test_discarded_decode_requires_completed_prompts_at_its_output(tmp_path, completed_prompts):
    cell = glm_cell("decode")
    # Two four-token prompts, followed by two all-batch decode steps.
    payload = glm_native_payload("decode", points=[{**DECODE_POINTS[1], "total_kv_read_tokens": 10}])
    _glm_producer_shape(tmp_path)("decode", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def reorder_preparation(record):
        rejected = _insert_discarded_decode(record)
        assert rejected["scheduled_token_counts"] == [8, 2, 2]
        assert rejected["prefill_chunks"] == [[[0, 4], [0, 4]]]
        if completed_prompts == 0:
            # Keep the final missing graph receipt and its valid rejection reason in both histories.
            for field in ("scheduled_token_counts", "dispatches"):
                rejected[field][:2] = reversed(rejected[field][:2])
            rejected["fpms"][0]["benchmark_sample"]["forward_index"] -= 1
        elif completed_prompts == 1:
            # One completed prompt cannot supply a two-request decode, even though preparation has begun.
            receipt = {**rejected["dispatches"][0], "num_unpadded_tokens": 4, "num_padded_tokens": 4}
            rejected["dispatches"][0] = receipt
            rejected["dispatches"].insert(2, receipt.copy())
            rejected["scheduled_token_counts"] = [4, 2, 4, 2]
            rejected["prefill_chunks"] = [[[0, 4]], [[0, 4]]]
            # Reserve another output for the extra preparation dispatch before the next accepted repetition.
            for fpm in record["repetitions"][0]["fpms"] + rejected["fpms"]:
                fpm["benchmark_sample"]["forward_index"] -= 1
            rejected["fpms"][1]["benchmark_sample"]["forward_index"] += 1

    _check_altered_repetition(
        tmp_path,
        cell,
        payload,
        artifact,
        reorder_preparation,
        "forwards or chunks contradict" if completed_prompts < 2 else None,
    )


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize(
    ("location", "population", "field", "count", "value", "error"),
    [
        ("warmup", "scheduled", "inactive", 0, 0, None),
        ("warmup", "scheduled", "inactive", 0, 1, "variance"),
        ("warmup", "scheduled", "inactive", 0, "omit", "variance"),
        ("warmup", "scheduled", "inactive", 0, None, "variance"),
        ("retained", "scheduled", "inactive", 0, -1, "variance"),
        ("warmup", "queued", "prefill", 0, 0, None),
        ("warmup", "queued", "prefill", 0, 2, "variance"),
        ("warmup", "queued", "decode", 1, 1, "variance"),
        ("warmup", "queued", "decode", 1, 0, None),
        ("warmup", "queued", "prefill", 2, 1, None),
        ("warmup", "queued", "decode", 2, -1, "variance"),
        ("warmup", "queued", "prefill", 2, float("nan"), "variance"),
        ("warmup", "queued", "decode", 2, float("inf"), "variance"),
        ("warmup", "queued", "prefill", 2, "1", "variance"),
        ("warmup", "queued", "decode", 2, False, "variance"),
        ("warmup", "queued", "prefill", 2, "omit", None),
        ("warmup", "no-queue", "decode", 0, "omit", None),
        ("retained", "queued", "prefill", 1, 3, "variance"),
        ("retained-copy", "queued", "decode", 2, 1, None),
        ("retained-copy", "queued", "decode", 2, 4, "retained var_decode_kv_tokens"),
    ],
)
def test_glm_validates_recorded_population_variances(tmp_path, phase, location, population, field, count, value, error):
    cell = glm_cell(phase)
    payload = glm_native_payload(phase, points=[PREFILL_CACHED if phase == "prefill" else DECODE_POINTS[1]])
    _glm_producer_shape(tmp_path)(phase, payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def alter(record):
        fpm = (
            payload["results"][0]["fpms"][0] if location.startswith("retained") else record["repetitions"][0]["fpms"][0]
        )
        if population == "no-queue":
            fpm.pop("queued_requests", None)
            return
        if population == "scheduled":
            metrics = fpm["scheduled_requests"]
            key = "var_decode_kv_tokens" if phase == "prefill" else "var_prefill_length"
        else:
            key = "var_prefill_length" if field == "prefill" else "var_decode_kv_tokens"
            metrics = fpm["queued_requests"] = {
                "num_prefill_requests": 0,
                "sum_prefill_tokens": 0,
                "var_prefill_length": 0,
                "num_decode_requests": 0,
                "sum_decode_kv_tokens": 0,
                "var_decode_kv_tokens": 0,
            }
            metrics[f"num_{field}_requests"] = count
            metrics["sum_prefill_tokens" if field == "prefill" else "sum_decode_kv_tokens"] = 64 * count
        if value == "omit":
            del metrics[key]
        else:
            metrics[key] = value
        if location == "retained-copy":
            measured = {**metrics, key: 1}
            record["repetitions"][-1]["fpms"][-1]["queued_requests"] = measured
            fpm["benchmark_measurement"]["raw_fpms"][-1]["queued_requests"] = measured

    _check_altered_repetition(tmp_path, cell, payload, artifact, alter, error)


def test_glm_decode_variance_accounts_for_each_possible_advanced_context():
    possible = native_artifact._glm_variance_possible
    # With three equal prompts, a total one token above their sum identifies one advanced request.
    assert possible([4095] * 4, 3, 2 / 9, total=3 * 4095 + 1, advance=True)
    assert not possible([4095] * 4, 3, 0, total=3 * 4095 + 1, advance=True)
    # Advancing either one of these two distinct prompts leaves the same sum and two possible variances.
    for variance in (0, 1):
        assert possible([4095, 4096, 8192], 2, variance, total=8192, advance=True)
        assert not possible([4095, 4096, 8192], 2, variance, total=8192)
    assert not possible([4095, 4096, 8192], 2, 0.25, total=8192, advance=True)
    # Three of six distinct slots may have advanced. Their original lengths must have a realizable sum.
    prompts = [4, 8, 20, 32, 48, 64]
    variance = statistics.pvariance([5, 9, 21, 32, 48, 64])
    assert possible(prompts, 6, variance, total=179, advance=True)
    assert not possible(prompts, 6, variance + 1 / 3, total=179, advance=True)


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("seed", "seed prompt specs"),
        ("endpoint", "per-request lengths"),
        ("hit", "cached prefix"),
        ("mixed", "prefill chunk contradicts"),
        ("no-preparation", "lacks a preparation dispatch"),
        ("missing-chunks", "prefill_chunks"),
        ("seed-without-rows", "per-request rows"),
        ("rotation", "rotation disagrees"),
        ("salt", "salt disagrees"),
    ],
)
def test_glm_published_decode_requires_each_seeded_prompt_and_lockstep(tmp_path, fault, error):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=[DECODE_POINTS[1]])
    _glm_producer_shape(tmp_path)("decode", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    if fault == "seed-without-rows":
        payload["input_provenance"]["decode_contexts_sha256"] = hashlib.sha256(b"custom split").hexdigest()

    def mutate(record):
        stage = record["repetitions"][0]
        stage["prefill_chunks"] = [[[0, 4095]], [[0, 4095]]]
        counts = [4095, 4095]
        if fault == "seed":
            record["seed"]["specs"][0][0][1] = 4
        elif fault == "endpoint":
            stage["prompt_specs"] = [[[0, 4092]], [[131, 4098]]]
        elif fault == "hit":
            stage["prefill_chunks"] = [[[4092, 3]], [[4092, 3]]]
            counts = [3, 3]
        elif fault == "seed-without-rows":
            del record["rows"]
        elif fault == "no-preparation":
            stage["prefill_chunks"] = []
            counts = []
        elif fault == "missing-chunks":
            del stage["prefill_chunks"]
        elif fault == "rotation":
            stage["prompt_specs"][1][0][0] += 1
        elif fault == "salt":
            stage["salts"] = [f"run-p{record['benchmark_id']}-s0", "different-salt"]
        else:
            counts[-1] += 1
        stage["scheduled_token_counts"][:-2] = counts
        stage["dispatches"][:-2] = [
            dict(runtime_mode="NONE", num_padded_tokens=n, num_unpadded_tokens=n, num_paddings=0) for n in counts
        ]

    _check_altered_repetition(tmp_path, cell, payload, artifact, mutate, error)


@pytest.mark.parametrize(
    ("custom_split", "small", "measured_variance", "error"),
    [
        (True, 4095, 1.0, None),
        (True, 4095, 0.0, "var_decode_kv_tokens"),
        (False, 4095, 1.0, "default context split"),
        (None, 4095, 1.0, "decode_contexts_sha256"),
        (True, 3, 4093**2, None),
        (True, 2, 4094**2, "per-request lengths"),
    ],
)
def test_glm_variable_decode_contexts_match_the_observed_variance(
    tmp_path, custom_split, small, measured_variance, error
):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=[DECODE_POINTS[1]])
    _glm_producer_shape(tmp_path)("decode", payload)
    contexts = [small, 8192 - small]
    if custom_split:
        payload["input_provenance"]["decode_contexts_sha256"] = hashlib.sha256(
            json.dumps([[2, 8192, contexts]]).encode()
        ).hexdigest()
    if custom_split is None:
        del payload["input_provenance"]["decode_contexts_sha256"]
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def vary(record):
        record["rows"] = {"context": contexts, "prompt": [n - 1 for n in contexts], "measured_decode_step": 2}
        block = payload["serving_config"]["hash_block_size"]
        record["seed"] = _glm_seed_record(record["benchmark_id"], [(n - 2) // block * block for n in contexts])
        for stage in record["repetitions"]:
            for slot, spec in enumerate(stage["prompt_specs"]):
                spec[0][1] = contexts[slot] - 1
            stage["prefill_chunks"] = [[[0, n - 1] for n in contexts]]
            stage["fpms"][0]["scheduled_requests"]["var_decode_kv_tokens"] = (4096 - small) ** 2
            stage["fpms"][-1]["scheduled_requests"]["var_decode_kv_tokens"] = measured_variance
        retained = payload["results"][0]["fpms"][0]
        retained["scheduled_requests"]["var_decode_kv_tokens"] = measured_variance
        for fpm in retained["benchmark_measurement"]["raw_fpms"]:
            fpm["scheduled_requests"]["var_decode_kv_tokens"] = measured_variance

    _check_altered_repetition(tmp_path, cell, payload, artifact, vary, error)


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("retained", "retained var_decode_kv_tokens"),
        ("all-variances-absent", "var_decode_kv_tokens"),
        ("missing-specs", "per-request prompt specs"),
        ("missing-salts", "cache salts"),
        ("runtime-headroom", "runtime_context_length"),
        ("index-gap", "consecutive indices"),
        ("missing-preparation-index", "account for the preparation dispatches"),
        ("absent-rows", "per-request rows"),
        ("lockstep-variance", "var_decode_kv_tokens"),
    ],
)
def test_glm_disagrees_with_the_current_producer_workload(tmp_path, fault, error):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=[DECODE_POINTS[1]])
    _glm_producer_shape(tmp_path)("decode", payload)
    if fault in {"absent-rows", "lockstep-variance"}:
        payload["input_provenance"]["decode_contexts_sha256"] = hashlib.sha256(b"attested contexts").hexdigest()
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def mutate(record):
        retained = payload["results"][0]["fpms"][0]
        first = record["repetitions"][0]
        if fault == "missing-specs":
            del first["prompt_specs"]
        elif fault == "missing-salts":
            del first["salts"]
        elif fault == "runtime-headroom":
            for document in (payload, payload["input_provenance"]):
                document["context_policy"]["runtime_context_length"] = 4095
        elif fault == "retained":
            retained["scheduled_requests"]["var_decode_kv_tokens"] += 1
        elif fault == "all-variances-absent":
            for stage in record["repetitions"]:
                for fpm in stage["fpms"]:
                    del fpm["scheduled_requests"]["var_decode_kv_tokens"]
            for fpm in [retained, *retained["benchmark_measurement"]["raw_fpms"]]:
                del fpm["scheduled_requests"]["var_decode_kv_tokens"]
        elif fault == "index-gap":
            first["fpms"][0]["benchmark_sample"]["forward_index"] -= 1
        elif fault == "missing-preparation-index":
            for fpm in record["repetitions"][5]["fpms"]:
                fpm["benchmark_sample"]["forward_index"] -= 1
            retained["benchmark_measurement"]["raw_fpms"][0]["benchmark_sample"]["forward_index"] -= 1
        elif fault == "lockstep-variance":
            first["fpms"][0]["scheduled_requests"]["var_decode_kv_tokens"] = 99
        else:
            record.pop("rows", None)
            first["prompt_specs"] = [[[0, 5]], [[131, 7]]]

    _check_altered_repetition(tmp_path, cell, payload, artifact, mutate, error)


@pytest.mark.parametrize(
    ("phase", "point", "error"),
    [
        ("decode", {**DECODE_POINTS[0], "batch_size": 33, "total_kv_read_tokens": 33 * 4096}, "batch exceeds"),
        ("prefill", {**PREFILL_CACHED, "total_kv_read_tokens": 4}, "size or alignment"),
    ],
)
def test_glm_published_requests_follow_the_producer_grid(tmp_path, phase, point, error):
    cell = glm_cell(phase)
    payload = glm_native_payload(phase, points=[point])
    _glm_producer_shape(tmp_path)(phase, payload)
    write_glm_rank(_pod(tmp_path, cell), payload)
    with pytest.raises(ValueError, match=error):
        database.aggregate_cell(_glm_plan(), cell, tmp_path, expected_attempt_id=ATTEMPT_ID)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "context",
        "clock",
        "count",
        "mode",
        "order",
        "unavailable-values",
        "spent-decode",
        "first-decode-advanced",
        "mixed-before-first-decode",
        "incomplete-prompts",
        "index-spacing",
        "singleton-variance",
        "missing-mixed-token",
        "extra-mixed-token",
        "negative-implied-index",
    ],
)
def test_rejected_decode_matches_interleaved_pure_forwards_and_a_missing_dispatch(tmp_path, fault):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=[DECODE_POINTS[1]])
    _glm_producer_shape(tmp_path)("decode", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def add_discarded_attempt(record):
        for accepted in record["repetitions"]:
            accepted["attempt"] += 1
        rejected = copy.deepcopy(record["repetitions"][0])
        rejected.pop("role")
        rejected.pop("repetition")
        rejected.update(attempt=0, rejection_reason="recorded 3 native FPMs, expected 2")
        record["rejected_repetitions"] = [rejected]
        # One request decodes while the other is still preparing its prompt. The last receipt is absent.
        first, second = rejected["fpms"]
        rejected["fpms"].append(copy.deepcopy(second))
        end = record["repetitions"][0]["fpms"][0]["benchmark_sample"]["timing"]["start_monotonic"] - 3
        for index, (fpm, forward, context) in enumerate(
            zip(rejected["fpms"], (1, 3, 4), (4095, 4095, 4096), strict=True)
        ):
            fpm["benchmark_sample"].update(forward_index=forward, sample_index=index)
            start = end + int(index == 1)  # The mixed prefill output at index 2 is absent from the pure-decode FPMs.
            end = start + fpm["wall_time"]
            fpm["benchmark_sample"]["timing"].update(start_monotonic=start, end_monotonic=end)
            fpm["scheduled_requests"]["num_decode_requests"] = 1
            fpm["scheduled_requests"]["sum_decode_kv_tokens"] = context

        def receipt(tokens, mode):
            return dict(runtime_mode=mode, num_unpadded_tokens=tokens, num_padded_tokens=tokens, num_paddings=0)

        for fpm, mode in zip(rejected["fpms"][:2], ("FULL", "PIECEWISE"), strict=True):
            fpm["benchmark_sample"]["cudagraph"] = {"status": "observed", **receipt(1, mode)}
        rejected["fpms"][-1]["benchmark_sample"]["cudagraph"] = {"status": "unavailable"}
        rejected["prefill_chunks"] = [[[0, 4095]], [[0, 4095]]]
        rejected["dispatches"] = [
            receipt(4095, "NONE"),
            receipt(1, "FULL"),
            receipt(4096, "NONE"),
            receipt(1, "PIECEWISE"),
            None,
        ]
        rejected["scheduled_token_counts"] = [4095, 1, 4096, 1, 1]
        if fault == "context":
            first["scheduled_requests"]["sum_decode_kv_tokens"] = 8190
        elif fault == "mixed-before-first-decode":
            # A mixed dispatch advanced the first request while preparing the second.
            rejected["scheduled_token_counts"][1:3] = [4096, 1]
            rejected["dispatches"][1], rejected["dispatches"][2] = rejected["dispatches"][2], rejected["dispatches"][1]
            first["benchmark_sample"]["forward_index"] = 2
            first["scheduled_requests"]["sum_decode_kv_tokens"] = 4096
            for fpm in rejected["fpms"][1:]:
                timing = fpm["benchmark_sample"]["timing"]
                timing.update(start_monotonic=timing["start_monotonic"] - 1, end_monotonic=timing["end_monotonic"] - 1)
        elif fault == "first-decode-advanced":
            first["scheduled_requests"]["sum_decode_kv_tokens"] = 4096
            rejected["fpms"][-1]["scheduled_requests"]["sum_decode_kv_tokens"] = 4095
        elif fault == "spent-decode":
            for fpm in rejected["fpms"]:
                fpm["scheduled_requests"]["sum_decode_kv_tokens"] = 4096
        elif fault == "incomplete-prompts":
            rejected["prefill_chunks"][0][0][1] = rejected["scheduled_token_counts"][0] = 1
            rejected["dispatches"][0] = receipt(1, "NONE")
        elif fault in ("missing-mixed-token", "extra-mixed-token"):
            output, tokens = (2, 4095) if fault == "missing-mixed-token" else (0, 4096)
            rejected["scheduled_token_counts"][output] = tokens
            rejected["dispatches"][output] = receipt(tokens, "NONE")
        elif fault == "negative-implied-index":
            for fpm in rejected["fpms"]:
                fpm["benchmark_sample"]["forward_index"] -= 1
        elif fault == "index-spacing":
            first["benchmark_sample"]["forward_index"] = 0
        elif fault == "singleton-variance":
            first["scheduled_requests"]["var_decode_kv_tokens"] = 99
        elif fault == "clock":
            interval = rejected["fpms"][-1]["benchmark_sample"]["timing"]
            interval.update(
                start_monotonic=interval["start_monotonic"] + 0.001, end_monotonic=interval["end_monotonic"] + 0.001
            )
        elif fault == "count":
            first["benchmark_sample"]["cudagraph"].update(num_unpadded_tokens=1048576, num_padded_tokens=1048576)
        elif fault == "mode":
            first["benchmark_sample"]["cudagraph"]["runtime_mode"] = "NONE"
        elif fault == "order":
            rejected["dispatches"][1], rejected["dispatches"][3] = rejected["dispatches"][3], rejected["dispatches"][1]
        elif fault == "unavailable-values":
            rejected["fpms"][-1]["benchmark_sample"]["cudagraph"]["num_unpadded_tokens"] = 1

    _check_altered_repetition(
        tmp_path,
        cell,
        payload,
        artifact,
        add_discarded_attempt,
        None
        if fault in (None, "mixed-before-first-decode")
        else "contradict|unavailable|preceding output|finish the prompts|two decode tokens",
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_glm_prefill_can_finish_one_request_at_another_requests_cached_prefix(tmp_path, reverse):
    pairs = [[0, 4352], [4352, 64]]
    if reverse:
        pairs.reverse()
    stage = {
        "rejection_reason": "recorded 2 native FPMs, expected 1",
        "prefill_chunks": [[chunk] for chunk in pairs],
        "fpms": [
            {
                "scheduled_requests": dict(
                    num_prefill_requests=1, num_decode_requests=0, sum_prefill_kv_tokens=start, sum_prefill_tokens=fresh
                )
            }
            for start, fresh in pairs
        ],
    }
    point = dict(point_type="prefill", batch_size=2, total_prefill_tokens=2240, total_kv_read_tokens=6528)
    counts = [fresh for _, fresh in pairs]
    assert native_artifact._validate_glm_chunks(
        stage, tmp_path, point, counts=counts, expected=[[2176, 2176], [4352, 64]], seeds=[2176, 4352], block=2176
    ) == [(n, n) for n in counts]


@pytest.mark.parametrize("prefixes,valid", [([0, 4, 8], False), ([0, 8, 4], True)])
def test_glm_anonymous_prefill_chains_need_distinct_eligible_starts(tmp_path, prefixes, valid):
    # The first two prompts can start at 0 or 8. The third is the one that actually started at 4.
    chunks = [[[0, 12], [8, 4], [4, 24]], [[12, 4], [12, 8]]]
    stage = {"rejection_reason": "discarded", "prefill_chunks": chunks}
    requests = [[prefix, end - prefix] for end, prefix in zip((16, 20, 28), prefixes, strict=True)]
    args = (stage, tmp_path, {"point_type": "prefill", "batch_size": 3})
    if valid:
        assert native_artifact._validate_glm_chunks(*args, expected=requests, seeds=prefixes, block=4)
    else:
        with pytest.raises(ValueError, match="cached prefix"):
            native_artifact._validate_glm_chunks(*args, expected=requests, seeds=prefixes, block=4)


@pytest.mark.parametrize("merge_first", [False, True])
def test_glm_discarded_prefill_keeps_the_number_of_chunks_from_eligible_starts(tmp_path, merge_first):
    # The first two prompts can only use the lower starts. Both finish through position 24.
    # A single chunk into 24 from a lower start cannot serve both, even when two such starts exist.
    if merge_first:
        earlier = [[[0, 16], [4, 12], [8, 12], [12, 8]]]
        low, high = 16, 20
        prefixes = [4, 4, 12, 12]
    else:
        earlier = []
        low, high = 0, 8
        prefixes = [0, 0, 8, 8]
    ends = [32, 36, 40, 44]
    requests = [[prefix, end - prefix] for prefix, end in zip(prefixes, ends, strict=True)]
    final = [[24, 8], [24, 12], [28, 12], [28, 16]]

    def validate(via_24, via_28):
        middle = [[start, 24 - start] for start in via_24] + [[start, 28 - start] for start in via_28]
        stage = {"rejection_reason": "discarded", "prefill_chunks": [*earlier, middle, final]}
        return native_artifact._validate_glm_chunks(
            stage, tmp_path, {"point_type": "prefill", "batch_size": 4}, expected=requests, seeds=prefixes, block=4
        )

    assert validate([low, low], [high, high])
    with pytest.raises(ValueError, match="cached prefix"):
        validate([low, high], [low, high])


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_glm_discarded_prefill_binds_each_cached_start_to_its_prompt(tmp_path, swapped, split):
    cell = glm_cell("prefill")
    point = {**PREFILL_CACHED, "batch_size": 2, "total_prefill_tokens": 5064, "total_kv_read_tokens": 4352}
    point["rows"] = [[5000, 0], [64, 4352]]
    payload = glm_native_payload("prefill", points=[point])
    _glm_producer_shape(tmp_path)("prefill", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def insert_rejection(record):
        rejected = copy.deepcopy(record["repetitions"][0])
        rejected.pop("role")
        rejected.pop("repetition")
        for accepted in record["repetitions"]:
            accepted["attempt"] += 1
            accepted["prompt_specs"][0][0][0] += 53
            accepted["salts"][0] = f"run-p{record['benchmark_id']}-s0-r{accepted['attempt']}"
            accepted["prompt_specs"][1][1][0] += 7
        # The two complete prompts have different eligible cache starts. One may span two native forwards.
        long_start, short_start = (4352, 0) if swapped else (0, 4352)
        chunks = [[long_start, 5000 - long_start], [short_start, 4416 - short_start]]
        if split:
            chunks[0:1] = [[long_start, 4368 - long_start], [4368, 5000 - 4368]]
        rejected.update(
            prefill_chunks=[[chunk] for chunk in chunks],
            rejection_reason=f"recorded {len(chunks)} native FPMs, expected 1",
        )
        (template,) = rejected["fpms"]
        rejected["fpms"] = []
        rejected["dispatches"] = []
        rejected["scheduled_token_counts"] = []
        for index, (prefix, fresh) in enumerate(chunks):
            fpm = copy.deepcopy(template)
            fpm["scheduled_requests"].update(
                num_prefill_requests=1, sum_prefill_kv_tokens=prefix, sum_prefill_tokens=fresh, var_prefill_length=0
            )
            sample = fpm["benchmark_sample"]
            sample.update(sample_index=index, forward_index=index)
            sample["timing"].update(start_monotonic=float(index), end_monotonic=index + fpm["wall_time"])
            sample["cudagraph"].update(num_unpadded_tokens=fresh, num_padded_tokens=fresh)
            rejected["fpms"].append(fpm)
            rejected["dispatches"].append({key: value for key, value in sample["cudagraph"].items() if key != "status"})
            rejected["scheduled_token_counts"].append(fresh)
        record["rejected_repetitions"] = [rejected]

    _check_altered_repetition(tmp_path, cell, payload, artifact, insert_rejection, "cached prefix" if swapped else None)


def test_glm_prefill_matches_a_full_batch_at_a_shared_chunk_boundary(tmp_path):
    # Every request reaches 128 before the second step. Its next chunk can appear anywhere in that step.
    prefixes = list(range(0, 128, 4))
    ends = list(range(132, 260, 4))
    chunks = [[[prefix, 128 - prefix] for prefix in prefixes], [[128, end - 128] for end in reversed(ends)]]
    stage = {"rejection_reason": "discarded", "prefill_chunks": chunks}
    requests = [[prefix, end - prefix] for prefix, end in zip(prefixes, ends, strict=True)]
    assert native_artifact._validate_glm_chunks(
        stage, tmp_path, {"point_type": "prefill", "batch_size": 32}, expected=requests, seeds=prefixes, block=4
    )


@pytest.mark.parametrize("record_limit", [True, False])
def test_glm_measured_context_cannot_exceed_the_producer_limit(tmp_path, record_limit):
    point = {**DECODE_POINTS[1], "total_kv_read_tokens": 2 * (native_artifact.MAX_CONTEXT + 1)}
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=[point])
    _glm_producer_shape(tmp_path)("decode", payload)
    for doc in [payload, payload["input_provenance"]]:
        if record_limit:
            doc["context_policy"]["measured_context_limit"] = 200000
        else:
            doc["context_policy"].pop("measured_context_limit", None)
    if record_limit:
        payload["kvwarm"]["max_context"] = 200000
    else:
        del payload["kvwarm"]["max_context"]
    write_glm_rank(_pod(tmp_path, cell), payload)
    with pytest.raises(ValueError, match="max_context|per-request limits"):
        database.aggregate_cell(_glm_plan(), cell, tmp_path, expected_attempt_id=ATTEMPT_ID)


@pytest.mark.parametrize(("total", "possible"), [(104, True), (199, False), (204, True), (302, True), (451, False)])
def test_discarded_decode_context_selects_distinct_request_lengths(total, possible):
    assert native_artifact._glm_decode_context_possible([3, 100, 200, 700], 2, total) is possible


@pytest.mark.parametrize("over_limit", [False, True])
@pytest.mark.parametrize("records_rejections", [False, True])
def test_glm_final_attempt_respects_the_producer_retry_limit(tmp_path, monkeypatch, over_limit, records_rejections):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=[DECODE_POINTS[0]])
    _glm_producer_shape(tmp_path)("decode", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)
    rejected_count = load_producer(monkeypatch).MAX_REJECTED_REPETITIONS + int(over_limit)

    def add_rejections(record):
        for accepted in record["repetitions"]:
            accepted["attempt"] += rejected_count
        if records_rejections:
            rejected = copy.deepcopy(record["repetitions"][0])
            rejected.pop("role")
            rejected.pop("repetition")
            rejected["dispatches"][-1] = None
            rejected["fpms"][-1]["benchmark_sample"]["cudagraph"] = {"status": "unavailable"}
            rejected["rejection_reason"] = "missing actual graph dispatch receipt"
            record["rejected_repetitions"] = []
            for index in range(rejected_count):
                attempt = copy.deepcopy(rejected)
                attempt["attempt"] = index
                for step, fpm in enumerate(attempt["fpms"]):
                    fpm["benchmark_sample"]["forward_index"] = 3 * index + step + 1
                    timing = fpm["benchmark_sample"]["timing"]
                    end = timing["end_monotonic"] - (rejected_count - index)
                    timing.update(start_monotonic=end - fpm["wall_time"], end_monotonic=end)
                record["rejected_repetitions"].append(attempt)
        else:
            record.pop("rejected_repetitions", None)

    _check_altered_repetition(
        tmp_path,
        cell,
        payload,
        artifact,
        add_rejections,
        "producer limit" if over_limit else (None if records_rejections else "complete attempt history"),
    )


@pytest.mark.parametrize("missing_count", [False, True])
def test_glm_publication_reads_the_measured_tail_after_prefix_preparation(tmp_path, missing_count):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=[DECODE_POINTS[0]])
    _glm_producer_shape(tmp_path)("decode", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def split_preparation(record):
        repetition = record["repetitions"][0]
        # The producer still counts the first preparation output when it has no graph receipt.
        suffix = repetition["scheduled_token_counts"][0] - 2176
        repetition["dispatches"][0].update(num_unpadded_tokens=suffix, num_padded_tokens=suffix)
        repetition["dispatches"].insert(0, None)
        repetition["prefill_chunks"] = [[[0, 2176]], [[2176, suffix]]]
        repetition["scheduled_token_counts"][:1] = [2176, suffix]
        if missing_count:
            del repetition["scheduled_token_counts"]

    _check_altered_repetition(
        tmp_path, cell, payload, artifact, split_preparation, "scheduled token counts" if missing_count else None
    )


@pytest.mark.parametrize(
    ("corruption", "reason"),
    [
        ("prep-count", "scheduled token count"),
        ("unobserved-count", "scheduled token count"),
        ("seed-chunk", "aligned starts"),
        ("incomplete-seed", "finish the prompts"),
        ("unseeded-prefix", "start each fresh prompt at zero"),
        ("repetition-chunk", "aligned starts"),
        ("chunk-length", "positive lengths"),
        ("chunk-outside-prompt", "exceeds the recorded prompt"),
        ("chunk-count", "contradicts the scheduled token counts"),
        ("chunk-receipt", "contradicts the scheduled token counts"),
        ("decode-prefix", "finish the prompts"),
        ("broken-chain", "finish the prompts"),
        ("prep-padding", "preparation dispatch receipt or padding"),
        ("prep-type", "preparation dispatch receipt or padding"),
        ("rejected-alignment", "aligned starts"),
        ("clock", "starts before the preceding output"),
    ],
)
def test_glm_publication_checks_preparation_and_rank_time(tmp_path, corruption, reason):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=[DECODE_POINTS[0]])
    _glm_producer_shape(tmp_path)("decode", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def corrupt(record):
        repetition = record["repetitions"][0]
        repetition["prefill_chunks"] = [[[0, 2176]], [[2176, 1919]]]
        repetition["scheduled_token_counts"][:-2] = [2176, 1919]
        repetition["dispatches"][:-2] = [
            {"runtime_mode": "NONE", "num_unpadded_tokens": count, "num_padded_tokens": count, "num_paddings": 0}
            for count in (2176, 1919)
        ]
        if corruption == "prep-count":
            repetition["scheduled_token_counts"][0] = 1
        elif corruption == "unobserved-count":
            repetition["dispatches"][0] = None
            repetition["scheduled_token_counts"][0] = True
        elif corruption == "seed-chunk":
            record["seed"]["prefill_chunks"][0][0][0] = 1
        elif corruption == "incomplete-seed":
            record["seed"].update(lengths=[2176], prefill_chunks=[[[0, 4]]])
        elif corruption == "unseeded-prefix":
            record["seed"].update(lengths=[2176], prefill_chunks=[[[2048, 128]]])
        elif corruption == "repetition-chunk":
            repetition["prefill_chunks"][1][0][0] = 2177
        elif corruption == "chunk-length":
            repetition["prefill_chunks"][0][0][1] = 0
        elif corruption == "decode-prefix":
            repetition["prefill_chunks"][1][0][0] = 0
        elif corruption == "broken-chain":
            repetition["prefill_chunks"][0][0][1] = 4
            repetition["scheduled_token_counts"][0] = 4
            repetition["dispatches"][0].update(num_unpadded_tokens=4, num_padded_tokens=4)
        elif corruption == "chunk-outside-prompt":
            repetition["prefill_chunks"][0][0][1] = 21760
        elif corruption in {"chunk-count", "chunk-receipt"}:
            repetition["prefill_chunks"][0][0][1] = 2200
            if corruption == "chunk-receipt":
                repetition["dispatches"][0] = None
        elif corruption == "prep-padding":
            repetition["dispatches"][0]["num_padded_tokens"] = 1
        elif corruption == "prep-type":
            repetition["dispatches"][0] = "unavailable"
        elif corruption == "rejected-alignment":
            record["rejected_repetitions"] = [
                {**repetition, "rejection_reason": "retry", "prefill_chunks": [[[1, 2176]]]}
            ]
        else:
            for fpm in repetition["fpms"]:
                interval = fpm["benchmark_sample"]["timing"]
                interval["start_monotonic"] += 3600
                interval["end_monotonic"] += 3600

    _check_altered_repetition(tmp_path, cell, payload, artifact, corrupt, reason)


def test_glm_decode_preparation_must_finish_every_prompt_in_the_batched_forward(tmp_path):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=[DECODE_POINTS[1]])
    _glm_producer_shape(tmp_path)("decode", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)

    def corrupt(record):
        first = record["repetitions"][0]
        # B=2. A single 1,919-token chunk can finish only one of the two 4,095-token prompts.
        first["prefill_chunks"] = [[[2176, 1919]]]
        first["scheduled_token_counts"][0] = 1919
        first["dispatches"][0] = {
            "runtime_mode": "NONE",
            "num_unpadded_tokens": 1919,
            "num_padded_tokens": 1919,
            "num_paddings": 0,
        }

    _check_altered_repetition(tmp_path, cell, payload, artifact, corrupt, "finish the prompts")


@pytest.mark.parametrize("fault", ["index", "time"])
def test_glm_forwards_are_ordered_across_all_executed_points_of_one_rank(tmp_path, fault):
    cell = glm_cell("decode")
    payload = glm_native_payload("decode", points=DECODE_POINTS)
    _glm_producer_shape(tmp_path)("decode", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)
    sidecar = artifact.with_suffix(".repetitions.jsonl")
    assert len(_validate(tmp_path, cell).points) == 2
    records = [json.loads(line) for line in _sidecar_lines(sidecar)]
    if fault == "index":
        first = records[0]["repetitions"][0]["fpms"][0]["benchmark_sample"]["forward_index"]
        records[1]["repetitions"][0]["fpms"][0]["benchmark_sample"]["forward_index"] = first
        reason = "repeated or unordered forward"
    else:
        for fpm in records[1]["repetitions"][0]["fpms"]:
            timing = fpm["benchmark_sample"]["timing"]
            timing["start_monotonic"] -= 500
            timing["end_monotonic"] -= 500
        reason = "starts before the preceding output"
    lines = [json.dumps(record).encode() for record in records]
    _rewrite_sidecar(payload, sidecar, lines)
    for row, line in zip(payload["results"], lines, strict=True):
        row["repetition_evidence_sha256"] = hashlib.sha256(line).hexdigest()
    artifact.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=reason):
        _validate(tmp_path, cell)
    with pytest.raises(ValueError, match=reason):
        database.aggregate_cell(_glm_plan(), cell, tmp_path, expected_attempt_id=ATTEMPT_ID)


def _check_altered_repetition(tmp_path, cell, payload, artifact, change, expected):
    sidecar = artifact.with_suffix(".repetitions.jsonl")
    record = json.loads(sidecar.read_bytes())
    change(record)
    line = json.dumps(record).encode()
    _rewrite_sidecar(payload, sidecar, [line])
    payload["results"][0]["repetition_evidence_sha256"] = hashlib.sha256(line).hexdigest()
    artifact.write_text(json.dumps(payload))
    if expected is None:
        assert len(database.aggregate_cell(_glm_plan(), cell, tmp_path, expected_attempt_id=ATTEMPT_ID)) == 1
    else:
        with pytest.raises(ValueError, match=expected):
            database.aggregate_cell(_glm_plan(), cell, tmp_path, expected_attempt_id=ATTEMPT_ID)


def _swap_the_row_digests(payload: dict, _sidecar: Path) -> None:
    first, second = payload["results"]
    first["repetition_evidence_sha256"], second["repetition_evidence_sha256"] = (
        second["repetition_evidence_sha256"],
        first["repetition_evidence_sha256"],
    )


def _sidecar_lines(sidecar: Path) -> list[bytes]:
    return sidecar.read_bytes().splitlines()


def _repeat_the_first_id(payload: dict, sidecar: Path) -> None:
    lines = [json.loads(line) for line in _sidecar_lines(sidecar)]
    lines[1]["benchmark_id"] = lines[0]["benchmark_id"]
    _rewrite_sidecar(
        payload, sidecar, [json.dumps(line, sort_keys=True, separators=(",", ":")).encode() for line in lines]
    )


def _first_id_as_a_string(payload: dict, sidecar: Path) -> None:
    lines = _sidecar_lines(sidecar)
    first = json.loads(lines[0])
    first["benchmark_id"] = str(first["benchmark_id"])
    _rewrite_sidecar(payload, sidecar, [json.dumps(first, sort_keys=True, separators=(",", ":")).encode(), *lines[1:]])


def _first_line_is_no_json(payload: dict, sidecar: Path) -> None:
    _rewrite_sidecar(payload, sidecar, [b"not json", *_sidecar_lines(sidecar)[1:]])


def _first_line_is_no_object(payload: dict, sidecar: Path) -> None:
    _rewrite_sidecar(payload, sidecar, [b"[1]", *_sidecar_lines(sidecar)[1:]])


def _first_line_is_no_utf8(payload: dict, sidecar: Path) -> None:
    _rewrite_sidecar(payload, sidecar, [b"\xff", *_sidecar_lines(sidecar)[1:]])


def _second_line_names_another_point(payload: dict, sidecar: Path) -> None:
    # Rows 1 and 2 with sidecar lines 1 and 3. The second row carries the digest of the line with ID 3, so its own ID 2
    # names no line.
    lines = _sidecar_lines(sidecar)
    second = json.loads(lines[1])
    second["benchmark_id"] = 3
    line = json.dumps(second, sort_keys=True, separators=(",", ":")).encode()
    _rewrite_sidecar(payload, sidecar, [lines[0], line])
    payload["results"][1]["repetition_evidence_sha256"] = hashlib.sha256(line).hexdigest()


def _first_line_id_is_a_boolean(payload: dict, sidecar: Path) -> None:
    # The row of ID 1 carries the digest of the changed line, so only the type of the line's ID is wrong.
    lines = _sidecar_lines(sidecar)
    first = json.loads(lines[0])
    first["benchmark_id"] = True
    line = json.dumps(first, sort_keys=True, separators=(",", ":")).encode()
    _rewrite_sidecar(payload, sidecar, [line, *lines[1:]])
    payload["results"][0]["repetition_evidence_sha256"] = hashlib.sha256(line).hexdigest()


REFUSALS = [
    pytest.param(
        "execution_identity",
        lambda p, _: p["execution_identity"].update(execution_profile="decoder_bounded"),
        id="identity",
    ),
    pytest.param("input_provenance", lambda p, _: p.update(input_provenance=[]), id="provenance-not-a-mapping"),
    pytest.param(
        "input_provenance.source", lambda p, _: _evidence(p).update(source="tokenizer_text"), id="input-source"
    ),
    pytest.param("input_provenance.generator", lambda p, _: _evidence(p).update(generator=""), id="generator"),
    pytest.param(
        "input_provenance.generator_version",
        lambda p, _: _evidence(p).update(generator_version="1"),
        id="generator-version",
    ),
    pytest.param("input_provenance.sampling", lambda p, _: _evidence(p).update(sampling=None), id="sampling"),
    pytest.param("input_provenance.seed", lambda p, _: _evidence(p).update(seed=True), id="seed"),
    pytest.param("input_provenance.seed", lambda p, _: _evidence(p).update(seed=-1), id="seed-negative"),
    pytest.param("input_provenance.seed", lambda p, _: _evidence(p).update(seed=2**64), id="seed-above-64-bits"),
    pytest.param("input_provenance.count", lambda p, _: _evidence(p).update(count="262240"), id="count"),
    pytest.param("input_provenance.count", lambda p, _: _evidence(p).update(count=0), id="count-zero"),
    pytest.param("input_provenance.count", lambda p, _: _evidence(p).update(count=-1), id="count-negative"),
    pytest.param("input_provenance.count", lambda p, _: _evidence(p).update(count=True), id="count-is-a-boolean"),
    pytest.param(
        "input_provenance.unique_token_count",
        lambda p, _: _evidence(p).update(unique_token_count=_evidence(p)["count"] + 1),
        id="unique-count-above-count",
    ),
    pytest.param(
        "input_provenance.unique_token_count",
        lambda p, _: _evidence(p).update(unique_token_count=0),
        id="unique-count-zero",
    ),
    pytest.param(
        "input_provenance.unique_token_count",
        lambda p, _: _evidence(p).update(unique_token_count=True),
        id="unique-count-is-a-boolean",
    ),
    pytest.param(
        "input_provenance.unique_token_count",
        lambda p, _: _evidence(p).pop("unique_token_count"),
        id="unique-count-absent",
    ),
    # The pinned vocabulary has 154,820 ids, so a stream of 262,240 tokens cannot hold more distinct tokens than that.
    pytest.param(
        "input_provenance.unique_token_count",
        lambda p, _: _evidence(p).update(unique_token_count=_evidence(p)["count"]),
        id="unique-count-equals-count-above-the-vocabulary",
    ),
    pytest.param(
        "input_provenance.unique_token_count",
        lambda p, _: _evidence(p).update(unique_token_count=seeded.VOCAB_HIGH - seeded.VOCAB_LOW + 1),
        id="unique-count-one-above-the-vocabulary",
    ),
    # The vocabulary is the half-open range of its low and high ids, so ids 50 to 149 are 100 ids and not 150.
    pytest.param(
        "input_provenance.unique_token_count",
        lambda p, _: _evidence(p).update(vocab_low=50, vocab_high_exclusive=150, unique_token_count=101),
        id="unique-count-above-a-vocabulary-that-starts-above-zero",
    ),
    pytest.param("input_provenance.vocab_low", lambda p, _: _evidence(p).update(vocab_low=-1), id="vocab-low-negative"),
    pytest.param(
        "input_provenance.vocab_low", lambda p, _: _evidence(p).update(vocab_low=False), id="vocab-low-is-a-boolean"
    ),
    pytest.param(
        "input_provenance.vocab_low", lambda p, _: _evidence(p).update(vocab_low=0.0), id="vocab-low-is-a-float"
    ),
    pytest.param("input_provenance.vocab_low", lambda p, _: _evidence(p).pop("vocab_low"), id="vocab-low-absent"),
    pytest.param(
        "input_provenance.vocab_high_exclusive",
        lambda p, _: _evidence(p).update(vocab_high_exclusive=True),
        id="vocab-high-is-a-boolean",
    ),
    pytest.param(
        "input_provenance.vocab_high_exclusive",
        lambda p, _: _evidence(p).update(vocab_high_exclusive=float(seeded.VOCAB_HIGH)),
        id="vocab-high-is-a-float",
    ),
    pytest.param(
        "input_provenance.vocab_high_exclusive",
        lambda p, _: _evidence(p).pop("vocab_high_exclusive"),
        id="vocab-high-absent",
    ),
    pytest.param(
        "input_provenance.vocab_high_exclusive",
        lambda p, _: _evidence(p).update(vocab_high_exclusive=_evidence(p)["vocab_low"]),
        id="vocab-range-empty",
    ),
    pytest.param(
        "input_provenance.vocab_high_exclusive",
        lambda p, _: _evidence(p).update(vocab_low=10, vocab_high_exclusive=5),
        id="vocab-range-inverted",
    ),
    pytest.param(
        "input_provenance.vocab_high_exclusive",
        lambda p, _: _evidence(p).update(vocab_high_exclusive=-1),
        id="vocab-high-negative",
    ),
    pytest.param(
        "input_provenance.vocab_low",
        lambda p, _: _evidence(p).update(vocab_low=-10, vocab_high_exclusive=-5),
        id="vocab-range-negative",
    ),
    pytest.param(
        "input_provenance.tokenizer_json_sha256",
        lambda p, _: _evidence(p).update(tokenizer_json_sha256="abc"),
        id="tokenizer-hash",
    ),
    pytest.param(
        "input_provenance.token_ids_sha256",
        lambda p, _: _evidence(p).update(token_ids_sha256="A" * 64),
        id="token-ids-hash-uppercase",
    ),
    pytest.param(
        "input_provenance.tokenizer_revision",
        lambda p, _: _evidence(p).update(tokenizer_revision="main"),
        id="tokenizer-revision",
    ),
    pytest.param(
        "input_provenance.chunk_start_alignment",
        lambda p, _: _evidence(p).update(chunk_start_alignment=1),
        id="chunk-alignment",
    ),
    pytest.param(
        "repetition_evidence_manifest",
        lambda p, _: _evidence(p).pop("repetition_evidence_manifest"),
        id="manifest-absent",
    ),
    pytest.param(
        "repetition_evidence_manifest",
        lambda p, _: _evidence(p)["repetition_evidence_manifest"].update(schema_version=2),
        id="manifest-schema",
    ),
    pytest.param(
        "repetition_evidence_manifest",
        lambda p, _: _evidence(p)["repetition_evidence_manifest"].update(schema_version=True),
        id="manifest-schema-is-a-boolean",
    ),
    pytest.param(
        "repetition_evidence_manifest",
        lambda p, _: _evidence(p)["repetition_evidence_manifest"].update(file="other.repetitions.jsonl"),
        id="manifest-file-name",
    ),
    pytest.param(
        "repetition_evidence_manifest",
        lambda p, _: _evidence(p)["repetition_evidence_manifest"].update(file=f"../{EVIDENCE_FILE}"),
        id="manifest-file-outside-the-directory",
    ),
    pytest.param(
        "repetition_evidence_manifest",
        lambda p, _: _evidence(p)["repetition_evidence_manifest"].update(sha256="0" * 64),
        id="manifest-digest",
    ),
    pytest.param(
        "repetition_evidence_manifest",
        lambda p, _: _evidence(p)["repetition_evidence_manifest"].update(records=3),
        id="manifest-records",
    ),
    pytest.param(
        "repetition_evidence_manifest",
        lambda p, _: _evidence(p)["repetition_evidence_manifest"].update(records=2.0),
        id="manifest-records-is-a-float",
    ),
    pytest.param("repetition_evidence_manifest", _drop_a_line, id="sidecar-has-fewer-lines-than-records"),
    pytest.param("repetition_evidence_manifest", _add_a_line, id="sidecar-has-more-lines-than-rows"),
    pytest.param("kvwarm.enabled", lambda p, _: p.pop("kvwarm"), id="kvwarm-absent"),
    pytest.param("kvwarm.enabled", lambda p, _: p["kvwarm"].update(enabled=False), id="kvwarm-disabled"),
    pytest.param("kvwarm.enabled", lambda p, _: p["kvwarm"].update(enabled=1), id="kvwarm-enabled-is-not-a-boolean"),
    pytest.param(
        "kvwarm.warm_eligible", lambda p, _: p["kvwarm"].update(warm_eligible=False), id="kvwarm-not-eligible"
    ),
    pytest.param("kvwarm.skip_reason", lambda p, _: p["kvwarm"].update(skip_reason="skipped"), id="kvwarm-skip-reason"),
    pytest.param(
        "kvwarm.method",
        lambda p, _: p["kvwarm"].update(method="native_radix_cache_real_seed"),
        id="kvwarm-method",
    ),
    pytest.param(
        "kvwarm.state_protocol",
        lambda p, _: p["kvwarm"].update(state_protocol="other_protocol"),
        id="kvwarm-state-protocol",
    ),
    pytest.param("timing_boundary", lambda p, _: p.update(timing_boundary="wall_clock"), id="timing-boundary"),
    pytest.param(
        "serving_config.enable_prefix_caching",
        lambda p, _: p["serving_config"].update(enable_prefix_caching=False),
        id="prefix-caching-off",
    ),
    pytest.param(
        "serving_config.async_scheduling",
        lambda p, _: p["serving_config"].update(async_scheduling=True),
        id="async-scheduling-on",
    ),
    pytest.param(
        "serving_config.mamba_cache_mode",
        lambda p, _: p["serving_config"].update(mamba_cache_mode="none"),
        id="mamba-mode",
    ),
    *[
        pytest.param(
            "serving_config.block_size",
            lambda p, _, size=size: p["serving_config"].update(block_size=size, hash_block_size=size),
            id=f"invalid-block-size-{size}",
        )
        for size in (0, -4, 3)
    ],
    pytest.param(
        "serving_config.block_size",
        lambda p, _: p["serving_config"].update(block_size=16),
        id="scheduler-block-differs-from-the-hash-block",
    ),
    pytest.param(
        "serving_config.need_mamba_block_aligned_split",
        lambda p, _: p["serving_config"].update(need_mamba_block_aligned_split=False),
        id="no-aligned-split",
    ),
    pytest.param(
        "serving_config.block_size",
        lambda p, _: p["serving_config"].update(block_size=2176.0, hash_block_size=2176.0),
        id="blocks-are-floats",
    ),
    pytest.param(
        "serving_config.block_size",
        lambda p, _: p["serving_config"].update(hash_block_size=2176.0),
        id="hash-block-is-a-float",
    ),
    pytest.param(
        "serving_config.need_mamba_block_aligned_split",
        lambda p, _: p["serving_config"].update(need_mamba_block_aligned_split=1),
        id="aligned-split-is-not-a-boolean",
    ),
    pytest.param(
        "serving_config.enable_prefix_caching", lambda p, _: p.pop("serving_config"), id="serving-config-absent"
    ),
    pytest.param(
        "producer.runtime_source_manifest_sha256",
        lambda p, _: p["producer"].update(runtime_source_manifest_sha256=None),
        id="runtime-source-manifest",
    ),
    pytest.param("producer", lambda p, _: p.pop("producer"), id="producer-absent"),
    pytest.param(
        "repetition_evidence_sha256",
        lambda p, _: p["results"][1].pop("repetition_evidence_sha256"),
        id="row-digest-absent",
    ),
    pytest.param("repetition_evidence_sha256", _swap_the_row_digests, id="row-digests-swapped"),
    pytest.param(
        "repetition_evidence_sha256",
        lambda p, _: p["results"][1].update(repetition_evidence_sha256=p["results"][0]["repetition_evidence_sha256"]),
        id="row-digest-repeated",
    ),
    pytest.param(
        "repetition_evidence_sha256",
        lambda p, _: p["results"][0].update(repetition_evidence_sha256=hashlib.sha256(b"another point").hexdigest()),
        id="row-digest-of-no-line",
    ),
    pytest.param("repetition_evidence", _repeat_the_first_id, id="sidecar-repeats-an-id"),
    pytest.param("repetition_evidence", _first_id_as_a_string, id="sidecar-id-is-a-string"),
    pytest.param("repetition_evidence", _first_line_is_no_json, id="sidecar-line-is-no-json"),
    pytest.param("repetition_evidence", _first_line_is_no_object, id="sidecar-line-is-no-object"),
    pytest.param("repetition_evidence", _first_line_is_no_utf8, id="sidecar-line-is-no-utf8"),
    pytest.param("repetition_evidence", _first_line_id_is_a_boolean, id="sidecar-id-is-a-boolean"),
    pytest.param("repetition_evidence_sha256", _second_line_names_another_point, id="row-id-of-no-line"),
    pytest.param(
        "kv_seed_regime", lambda p, _: p["results"][0].update(kv_seed_regime="real_prefix"), id="regime-of-cold-row"
    ),
    pytest.param(
        "kv_seed_regime",
        lambda p, _: p["results"][1].update(kv_seed_regime="not_applicable"),
        id="regime-of-cached-row",
    ),
    pytest.param(
        "input_provenance.generator",
        lambda p, _: _evidence(p).update(generator="other"),
        id="generator-is-not-the-pinned-one",
    ),
    pytest.param(
        "input_provenance.generator_version",
        lambda p, _: _evidence(p).update(generator_version=1),
        id="generator-version-1",
    ),
    pytest.param(
        "input_provenance.generator_version",
        lambda p, _: _evidence(p).update(generator_version=3),
        id="generator-version-3",
    ),
    pytest.param("input_provenance.seed", lambda p, _: _evidence(p).update(seed=54), id="seed-is-not-the-pinned-one"),
    pytest.param(
        "input_provenance.count", lambda p, _: _evidence(p).update(count=262239), id="count-is-not-the-producer-count"
    ),
    pytest.param(
        "input_provenance.vocab_low",
        lambda p, _: _evidence(p).update(vocab_low=1),
        id="vocab-low-is-not-the-pinned-one",
    ),
    pytest.param(
        "input_provenance.vocab_high_exclusive",
        lambda p, _: _evidence(p).update(vocab_high_exclusive=154821),
        id="vocab-high-is-not-the-pinned-one",
    ),
    pytest.param(
        "input_provenance.tokenizer_json_sha256",
        lambda p, _: _evidence(p).update(tokenizer_json_sha256="0" * 64),
        id="tokenizer-digest-is-not-the-pinned-one",
    ),
    pytest.param(
        "input_provenance.token_ids_sha256",
        lambda p, _: _evidence(p).update(token_ids_sha256=hashlib.sha256(b"another stream").hexdigest()),
        id="stream-digest-of-another-stream",
    ),
    pytest.param(
        "input_provenance.unique_token_count",
        lambda p, _: _evidence(p).update(unique_token_count=126302),
        id="distinct-count-of-another-stream",
    ),
]


@pytest.mark.parametrize(("field", "tamper"), REFUSALS)
def test_glm_producer_artifact_refuses_each_unaudited_item(tmp_path, field, tamper):
    cell = glm_cell("prefill")
    pod = _pod(tmp_path, cell)
    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    artifact = write_glm_rank(pod, payload)
    tamper(payload, pod / EVIDENCE_FILE)
    artifact.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=rf"native GLM-5\.3-Flash result lacks valid {re.escape(field)}: "):
        _validate(tmp_path, cell)


def test_glm_producer_token_evidence_must_be_the_pinned_stream(tmp_path, monkeypatch):
    producer = load_producer(monkeypatch)
    # The producer draws its largest measured context of 131,072 tokens plus a window of 4,099 tokens for each of up
    # to 32 requests, from seed 53 over the pinned vocabulary of 154,820 ids. Its distinct-token count is that of the
    # real stream, which does not draw every id.
    count = producer.MAX_CONTEXT + producer.MAX_BATCH * seeded.REQUEST_STRIDE
    tokens = seeded.generate(seeded.SEED, count, seeded.VOCAB_LOW, seeded.VOCAB_HIGH)
    assert (seeded.SEED, count, len(set(tokens))) == (53, 262240, 126303)
    cases = {
        "producer": ({"seed": seeded.SEED, "count": count, "unique_token_count": len(set(tokens))}, None),
        # The smallest seed and a stream of one token.
        "smallest": ({"seed": 0, "count": 1, "unique_token_count": 1}, "input_provenance.seed"),
        # The largest seed and a stream that draws every id of the vocabulary, the most distinct tokens that it allows.
        "largest": (
            {"seed": 2**64 - 1, "count": count, "unique_token_count": seeded.VOCAB_HIGH - seeded.VOCAB_LOW},
            "input_provenance.seed",
        ),
        # The ids 50 to 149 are 100 ids, because the upper bound is exclusive. They cap the distinct tokens of a longer
        # stream at 100.
        "narrow-vocabulary": (
            {"count": count, "unique_token_count": 100, "vocab_low": 50, "vocab_high_exclusive": 150},
            "input_provenance.vocab_low",
        ),
    }
    for name, (fields, refused) in cases.items():
        cell = glm_cell("prefill")
        payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
        payload["input_provenance"].update(fields)
        write_glm_rank(_pod(tmp_path / name, cell), payload)
        if refused is None:
            assert len(_validate(tmp_path / name, cell).points) == 2
        else:
            with pytest.raises(ValueError, match=rf"native GLM-5\.3-Flash result lacks valid {re.escape(refused)}: "):
                _validate(tmp_path / name, cell)


def test_fixture_holds_the_real_token_stream_record():
    tokens = seeded.generate(seeded.SEED, 262240, seeded.VOCAB_LOW, seeded.VOCAB_HIGH)
    digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
    evidence = glm_native_payload("prefill", points=[PREFILL_COLD])["input_provenance"]
    record = native_artifact._glm_input_record(seeded.GENERATOR_VERSION)
    assert (digest, len(set(tokens))) == (evidence["token_ids_sha256"], evidence["unique_token_count"])
    assert (digest, len(set(tokens))) == (record["token_ids_sha256"], record["unique_token_count"])
    assert native_artifact._glm_input_record(1) is None


def test_seeded_input_record_cannot_be_changed_by_a_caller(tmp_path):
    record = native_artifact._glm_input_record(seeded.GENERATOR_VERSION)
    try:
        with pytest.raises(TypeError):
            record["seed"] = 54
        with pytest.raises(TypeError):
            del record["seed"]
        # Every later validation of the process still compares with the pinned seed.
        cell = glm_cell("prefill")
        payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
        payload["input_provenance"]["seed"] = 54
        write_glm_rank(_pod(tmp_path, cell), payload)
        with pytest.raises(ValueError, match=r"native GLM-5\.3-Flash result lacks valid input_provenance\.seed: "):
            _validate(tmp_path, cell)
    finally:
        # A record that this test could change is drawn again for the tests that follow it.
        native_artifact._glm_input_record.cache_clear()


@pytest.mark.parametrize(
    ("benchmark_id", "refusal"),
    [
        pytest.param(False, "native point field 'benchmark_id' must be an integer, got False", id="boolean"),
        pytest.param(2.0, "native point field 'benchmark_id' must be an integer, got 2.0", id="float"),
        pytest.param("1", "native point field 'benchmark_id' must be an integer, got '1'", id="string"),
    ],
)
def test_row_id_that_is_no_integer_is_refused_by_the_check_of_the_row_ids(tmp_path, benchmark_id, refusal):
    # The row carries the digest of the line with ID 1. A plain lookup by its ID would not give that digest: no line has
    # the key False (0), and the key 2.0 finds the line of the second row. The digest rule compares only a row whose ID
    # is an integer and not a bool, so the check of the row IDs names the ID.
    cell = glm_cell("prefill")
    pod = _pod(tmp_path, cell)
    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    artifact = write_glm_rank(pod, payload)
    payload["results"][0]["point"]["benchmark_id"] = benchmark_id
    artifact.write_text(json.dumps(payload))
    with pytest.raises(ValueError) as error:
        _validate(tmp_path, cell)
    assert str(error.value) == refusal


def test_digest_rule_passes_a_row_whose_id_is_a_list_without_an_error(tmp_path):
    # The digest rule compares only a row whose ID is an integer, so a list ID passes it and every other rule of the
    # GLM-5.3-Flash reader. The check of the row IDs comes after it.
    cell = glm_cell("prefill")
    pod = _pod(tmp_path, cell)
    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    artifact = write_glm_rank(pod, payload)
    payload["results"][0]["point"]["benchmark_id"] = [1]
    artifact.write_text(json.dumps(payload))
    stored = json.loads(artifact.read_text())
    assert native_artifact._validate_glm_provenance(cell, stored, artifact) == stored["input_provenance"]


def _other_execution_profile(payload: dict, _sidecar: Path) -> None:
    payload["execution_identity"].update(execution_profile="decoder_bounded")


def _no_chunk_alignment(payload: dict, _sidecar: Path) -> None:
    _evidence(payload).update(chunk_start_alignment=1)


def _kvwarm_disabled(payload: dict, _sidecar: Path) -> None:
    payload["kvwarm"].update(enabled=False)


def _wall_clock_boundary(payload: dict, _sidecar: Path) -> None:
    payload.update(timing_boundary="wall_clock")


def _async_scheduling(payload: dict, _sidecar: Path) -> None:
    payload["serving_config"].update(async_scheduling=True)


def _other_warmup_repeats(payload: dict, _sidecar: Path) -> None:
    payload["producer"].update(warmup_repeats=6)


def _cold_row_with_a_prefix_regime(payload: dict, _sidecar: Path) -> None:
    payload["results"][0].update(kv_seed_regime="real_prefix")


def _second_row_without_a_digest(payload: dict, _sidecar: Path) -> None:
    payload["results"][1].pop("repetition_evidence_sha256")


def _second_row_with_the_digest_of_no_line(payload: dict, _sidecar: Path) -> None:
    payload["results"][1].update(repetition_evidence_sha256=hashlib.sha256(b"another point").hexdigest())


def _float_record_count(payload: dict, _sidecar: Path) -> None:
    _evidence(payload)["repetition_evidence_manifest"].update(records=2.0)


def _mamba_mode_none(payload: dict, _sidecar: Path) -> None:
    payload["serving_config"].update(mamba_cache_mode="none")


def _small_scheduler_block(payload: dict, _sidecar: Path) -> None:
    payload["serving_config"].update(block_size=16)


def _no_aligned_split(payload: dict, _sidecar: Path) -> None:
    payload["serving_config"].update(need_mamba_block_aligned_split=False)


def _other_seed(payload: dict, _sidecar: Path) -> None:
    _evidence(payload).update(seed=54)


# The reader checks, in this order: the execution identity, the input fields, the sidecar manifest with the type of its
# record count, kvwarm, the timing boundary, the serving keys enable_prefix_caching and async_scheduling, the Mamba
# cache mode, the scheduler block, the aligned split, the producer record, the sidecar lines, then for each row in turn
# the form of its digest, its digest against its line and its regime, and last the seeded input record. Each case names
# a check that runs first and a check that runs second. An artifact with both faults is refused for the check that runs
# first, whichever fault was written first.
ORDERED_FAULTS = [
    pytest.param(
        _other_execution_profile,
        "execution_identity",
        _float_record_count,
        "repetition_evidence_manifest",
        id="execution-identity-before-the-record-count",
    ),
    pytest.param(
        _no_chunk_alignment,
        "input_provenance.chunk_start_alignment",
        _float_record_count,
        "repetition_evidence_manifest",
        id="input-fields-before-the-record-count",
    ),
    pytest.param(
        _float_record_count,
        "repetition_evidence_manifest",
        _kvwarm_disabled,
        "kvwarm.enabled",
        id="record-count-before-kvwarm",
    ),
    pytest.param(
        _float_record_count,
        "repetition_evidence_manifest",
        _wall_clock_boundary,
        "timing_boundary",
        id="record-count-before-the-timing-boundary",
    ),
    pytest.param(
        _async_scheduling,
        "serving_config.async_scheduling",
        _mamba_mode_none,
        "serving_config.mamba_cache_mode",
        id="async-scheduling-before-the-mamba-mode",
    ),
    pytest.param(
        _async_scheduling,
        "serving_config.async_scheduling",
        _small_scheduler_block,
        "serving_config.block_size",
        id="async-scheduling-before-the-scheduler-block",
    ),
    pytest.param(
        _async_scheduling,
        "serving_config.async_scheduling",
        _no_aligned_split,
        "serving_config.need_mamba_block_aligned_split",
        id="async-scheduling-before-the-aligned-split",
    ),
    pytest.param(
        _mamba_mode_none,
        "serving_config.mamba_cache_mode",
        _small_scheduler_block,
        "serving_config.block_size",
        id="mamba-mode-before-the-scheduler-block",
    ),
    pytest.param(
        _mamba_mode_none,
        "serving_config.mamba_cache_mode",
        _no_aligned_split,
        "serving_config.need_mamba_block_aligned_split",
        id="mamba-mode-before-the-aligned-split",
    ),
    pytest.param(
        _small_scheduler_block,
        "serving_config.block_size",
        _no_aligned_split,
        "serving_config.need_mamba_block_aligned_split",
        id="scheduler-block-before-the-aligned-split",
    ),
    pytest.param(
        _mamba_mode_none,
        "serving_config.mamba_cache_mode",
        _other_warmup_repeats,
        "producer.warmup_repeats",
        id="mamba-mode-before-the-producer-record",
    ),
    pytest.param(
        _small_scheduler_block,
        "serving_config.block_size",
        _other_warmup_repeats,
        "producer.warmup_repeats",
        id="scheduler-block-before-the-producer-record",
    ),
    pytest.param(
        _no_aligned_split,
        "serving_config.need_mamba_block_aligned_split",
        _other_warmup_repeats,
        "producer.warmup_repeats",
        id="aligned-split-before-the-producer-record",
    ),
    pytest.param(
        _other_warmup_repeats,
        "producer.warmup_repeats",
        _first_line_is_no_json,
        "repetition_evidence",
        id="producer-record-before-the-sidecar-lines",
    ),
    pytest.param(
        _first_line_is_no_json,
        "repetition_evidence",
        _cold_row_with_a_prefix_regime,
        "kv_seed_regime",
        id="sidecar-lines-before-the-rows",
    ),
    pytest.param(
        _other_warmup_repeats,
        "producer.warmup_repeats",
        _swap_the_row_digests,
        "repetition_evidence_sha256",
        id="producer-record-before-the-row-digests",
    ),
    pytest.param(
        _swap_the_row_digests,
        "repetition_evidence_sha256",
        _cold_row_with_a_prefix_regime,
        "kv_seed_regime",
        id="row-digest-before-the-regime-of-its-row",
    ),
    pytest.param(
        _cold_row_with_a_prefix_regime,
        "kv_seed_regime",
        _second_row_with_the_digest_of_no_line,
        "repetition_evidence_sha256",
        id="regime-of-the-first-row-before-the-digest-of-the-second-row",
    ),
    pytest.param(
        _cold_row_with_a_prefix_regime,
        "kv_seed_regime",
        _other_seed,
        "input_provenance.seed",
        id="row-regimes-before-the-seeded-input",
    ),
    pytest.param(
        _second_row_without_a_digest,
        "repetition_evidence_sha256",
        _other_seed,
        "input_provenance.seed",
        id="row-digests-before-the-seeded-input",
    ),
]


@pytest.mark.parametrize(("runs_first", "first_field", "runs_second", "second_field"), ORDERED_FAULTS)
def test_two_faults_are_refused_for_the_first_in_the_order_of_the_reader(
    tmp_path, runs_first, first_field, runs_second, second_field
):
    cell = glm_cell("prefill")
    for name, tampers, field in (
        ("first", [runs_first], first_field),
        ("second", [runs_second], second_field),
        ("both", [runs_first, runs_second], first_field),
        ("both-written-the-other-way", [runs_second, runs_first], first_field),
    ):
        pod = _pod(tmp_path / name, cell)
        payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
        artifact = write_glm_rank(pod, payload)
        for tamper in tampers:
            tamper(payload, pod / EVIDENCE_FILE)
        artifact.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match=rf"native GLM-5\.3-Flash result lacks valid {re.escape(field)}: "):
            _validate(tmp_path / name, cell)


def test_sidecar_lines_in_another_order_than_the_rows_still_validate(tmp_path):
    # The producer writes the lines in the order in which the points ran, so a row is bound to its line by its
    # benchmark_id and not by its position.
    cell = glm_cell("prefill")
    pod = _pod(tmp_path, cell)
    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    artifact = write_glm_rank(pod, payload)
    payload["results"].reverse()  # storage order can differ from the sidecar's execution order
    artifact.write_text(json.dumps(payload))
    assert len(_validate(tmp_path, cell).points) == 2


def test_record_count_of_one_must_be_an_integer(tmp_path):
    # True equals 1 in Python, so only the type of the count tells it from the one record of this sidecar.
    cell = glm_cell("prefill")
    pod = _pod(tmp_path, cell)
    payload = glm_native_payload("prefill", points=[PREFILL_COLD])
    artifact = write_glm_rank(pod, payload)
    _evidence(payload)["repetition_evidence_manifest"]["records"] = True
    artifact.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=r"native GLM-5\.3-Flash result lacks valid repetition_evidence_manifest: "):
        _validate(tmp_path, cell)


def test_malformed_sidecar_manifest_of_another_contract_is_refused_with_a_text(tmp_path):
    # The GLM-5.3-Flash reader does not read a token-stream manifest, so the comparison of the ranks meets it first.
    cell = glm_cell("prefill", dp=2)
    pod = _pod(tmp_path, cell)
    for rank in range(2):
        payload = glm_native_payload("prefill", points=[PREFILL_COLD], rank=rank, dp=2)
        payload["input_provenance"]["token_stream_manifest"] = "x"
        write_glm_rank(pod, payload)
    with pytest.raises(ValueError, match="native input provenance token_stream_manifest must be a mapping, found 'x'"):
        _validate(tmp_path, cell)


@pytest.mark.parametrize(
    ("high", "drawable"),
    [(2**63 + 1, True), (2**63 + 2, False)],
    ids=["range-at-the-generator-cap", "range-above-the-generator-cap"],
)
def test_glm_producer_vocabulary_range_follows_the_generator_cap(tmp_path, high, drawable):
    # The generator takes at most 2**63 ids in its range, and so does the form check of the validator. A lower bound of
    # 1 puts exactly 2**63 ids in the first range and one more in the second, and both upper bounds exceed 2**63. Only
    # the pinned vocabulary passes the reader, so the first range is refused after the form check and the second by it.
    low = 1
    cell = glm_cell("prefill")
    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    payload["input_provenance"].update(vocab_low=low, vocab_high_exclusive=high)
    write_glm_rank(_pod(tmp_path, cell), payload)
    if drawable:
        assert len(seeded.generate(seeded.SEED, 1, low, high)) == 1
        with pytest.raises(ValueError, match=r"native GLM-5\.3-Flash result lacks valid input_provenance\.vocab_low: "):
            _validate(tmp_path, cell)
    else:
        with pytest.raises(ValueError, match="invalid token generator request"):
            seeded.generate(seeded.SEED, 1, low, high)
        with pytest.raises(
            ValueError, match=r"native GLM-5\.3-Flash result lacks valid input_provenance\.vocab_high_exclusive: "
        ):
            _validate(tmp_path, cell)


def test_glm_producer_dp_ranks_must_agree_on_input_provenance(tmp_path):
    cell = glm_cell("prefill", dp=2)
    pod = _pod(tmp_path, cell)
    payloads = [glm_native_payload("prefill", points=[PREFILL_COLD], rank=rank, dp=2) for rank in range(2)]
    artifacts = [write_glm_rank(pod, payload) for payload in payloads]
    # Each rank names its own sidecar, and the names alone are no disagreement.
    assert [artifact.name for artifact in artifacts] == ["benchmark.json", "benchmark_dp1.json"]
    assert len(_validate(tmp_path, cell).points) == 1
    assert (
        _evidence(payloads[0])["repetition_evidence_manifest"]["sha256"]
        != _evidence(payloads[1])["repetition_evidence_manifest"]["sha256"]
    )
    _evidence(payloads[1]).update(checkpoint_dir="/another/checkpoint")
    artifacts[1].write_text(json.dumps(payloads[1]))
    with pytest.raises(ValueError, match="native DP ranks disagree on input provenance"):
        _validate(tmp_path, cell)


_NO_KEY = "no key"
_WITH_CHECKPOINT = {"blocks": True, "alignment": 16}
_WITHOUT_CHECKPOINT = {"blocks": False, "alignment": None}


@pytest.mark.parametrize(
    ("first", "second", "refused"),
    [
        pytest.param(_WITH_CHECKPOINT, _WITHOUT_CHECKPOINT, True, id="different-values"),
        pytest.param(_NO_KEY, _WITH_CHECKPOINT, True, id="first-rank-lacks-the-key"),
        pytest.param(_WITH_CHECKPOINT, _NO_KEY, True, id="second-rank-lacks-the-key"),
        pytest.param(_NO_KEY, _NO_KEY, False, id="no-rank-has-the-key"),
        pytest.param(_WITH_CHECKPOINT, dict(_WITH_CHECKPOINT), False, id="equal-values"),
    ],
)
def test_collection_refuses_ranks_that_disagree_on_the_checkpoint_evidence(tmp_path, first, second, refused):
    cell = glm_cell("prefill", dp=2)
    pod = _pod(tmp_path, cell)
    payloads = [glm_native_payload("prefill", points=[PREFILL_COLD], rank=rank, dp=2) for rank in range(2)]
    for payload, value in zip(payloads, (first, second), strict=True):
        if value == _NO_KEY:
            del payload["serving_config"]["mamba_prefill_checkpoint"]
        else:
            payload["serving_config"]["mamba_prefill_checkpoint"] = value
    for payload in payloads:
        write_glm_rank(pod, payload)
    if refused:
        with pytest.raises(
            ValueError,
            match=r"^native ranks disagree on serving_config\.mamba_prefill_checkpoint: .+benchmark_dp1\.json$",
        ):
            _validate(tmp_path, cell)
    else:
        assert len(_validate(tmp_path, cell).points) == 1


REAL_KV_REFUSAL = "execution-identity cells require real KV measurements for cached prefill and decode, got {}"
# Dynamo skips the decode warm-up of a pure tensor-parallel MoE model and stamps every point as a fake fallback.
WARMUP_SKIP = {"enabled": True, "warm_eligible": False, "skip_reason": "moe_tp_balanced_by_construction"}


def test_glm_producer_rows_publish_real_regimes(tmp_path):
    rows = {}
    shape = _glm_producer_shape(tmp_path)
    for phase, points in (("prefill", [PREFILL_COLD, PREFILL_CACHED]), ("decode", DECODE_POINTS)):
        cell = glm_cell(phase)
        payload = glm_native_payload(phase, points=points)
        shape(phase, payload)
        write_glm_rank(_pod(tmp_path / phase, cell), payload)
        rows[phase] = database.aggregate_cell(_glm_plan(), cell, tmp_path / phase, expected_attempt_id=ATTEMPT_ID)
    assert [(row["total_kv_read_tokens"], row["kv_seed_regime"]) for row in rows["prefill"]] == [
        (0, "n/a"),
        (2176, "real_kv"),
    ]
    assert [(row["total_kv_read_tokens"], row["kv_seed_regime"]) for row in rows["decode"]] == [
        (4096, "real_kv"),
        (8192, "real_kv"),
    ]
    for row in [*rows["prefill"], *rows["decode"]]:
        assert row["model_template_id"] == GENERIC_RUNTIME_TEMPLATE_ID
        assert row["execution_profile"] == "full"
        assert tuple(row[name] for name in EXECUTION_COLUMNS) == glm_identity()


def test_glm_publication_keeps_the_retained_values_of_a_producer_record(tmp_path):
    shape = _glm_producer_shape(tmp_path)
    for phase, points in (("prefill", [PREFILL_COLD, PREFILL_CACHED]), ("decode", DECODE_POINTS)):
        cell = glm_cell(phase)
        payload = glm_native_payload(phase, points=points)
        original = [row["fpms"][0]["wall_time"] for row in payload["results"]]
        shape(phase, payload)
        retained = [row["fpms"][0]["wall_time"] for row in payload["results"]]
        # The builder spreads ten repetitions around the original wall time, 1% apart from 0.96 to 1.05 times it, and
        # retains the upper median of repetitions 1 to 9: repetition 5, at 1.01 times the original.
        assert retained == [wall * (1 + 0.01 * (5 - 4)) for wall in original]
        write_glm_rank(_pod(tmp_path / phase, cell), payload)
        rows = database.aggregate_cell(_glm_plan(), cell, tmp_path / phase, expected_attempt_id=ATTEMPT_ID)
        # One rank, so the latency of a row is the retained wall time of its point.
        assert [row["latency_ms"] for row in rows] == [wall * 1000.0 for wall in retained]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_glm_publication_refuses_a_producer_record_whose_retained_median_moved(tmp_path, phase):
    cell = glm_cell(phase)
    points = [PREFILL_COLD, PREFILL_CACHED] if phase == "prefill" else DECODE_POINTS
    payload = glm_native_payload(phase, points=points)
    _glm_producer_shape(tmp_path, "median")(phase, payload)
    write_glm_rank(_pod(tmp_path, cell), payload)
    # The retained wall time, the group wall time and the timing totals moved together to the slowest repetition, so
    # the native validator accepts the artifact. Only the reduction rule of its measurement record refuses it.
    _validate(tmp_path, cell)
    with pytest.raises(ValueError) as error:
        database.aggregate_cell(_glm_plan(), cell, tmp_path, expected_attempt_id=ATTEMPT_ID)
    assert "benchmark_measurement reduction disagrees with retained timing" in str(error.value)


def test_glm_measurement_refuses_a_recorded_global_warmup(tmp_path):
    def add_global_warmup(payload):
        payload["warmup_evidence"]["records"].append(
            {
                "kind": "global",
                "status": "completed",
                "completed_points_before": 0,
                "forward_index_start": 0,
                "forward_index_end": 1,
                "observed_forward_count": 1,
                "validation": {"status": "not_performed"},
            }
        )
        for row, group in zip(payload["results"], payload["iteration_groups"], strict=True):
            for item in (row, group["rank_results"][0]):
                item["fpms"][0]["benchmark_measurement"]["preparation"]["warmup_records_before"] = 1

    assert "global warmup record" in _publication_refusal(tmp_path, "prefill", add_global_warmup)


def _publication_refusal(tmp_path, phase, tamper) -> str:
    """Verify publication refuses the artifact and return the measurement reader's diagnosis.

    A raw sample can also disagree with the independent, unmodified repetition sidecar.
    """
    cell = glm_cell(phase)
    points = [PREFILL_COLD, PREFILL_CACHED] if phase == "prefill" else DECODE_POINTS
    payload = glm_native_payload(phase, points=points)
    _glm_producer_shape(tmp_path)(phase, payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)
    collection = _validate(tmp_path, cell)
    tamper(payload)
    artifact.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        database.aggregate_cell(_glm_plan(), cell, tmp_path, expected_attempt_id=ATTEMPT_ID)
    with pytest.raises(ValueError) as error:
        database.extract_measurement_evidence(tmp_path / "raw", collection)
    return str(error.value)


def _first_record(payload) -> dict:
    return payload["results"][0]["fpms"][0]["benchmark_measurement"]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_glm_publication_refuses_a_raw_sample_of_another_workload(tmp_path, phase):
    def tamper(payload):
        scheduled = _first_record(payload)["raw_fpms"][3]["scheduled_requests"]
        if phase == "prefill":
            scheduled["sum_prefill_tokens"] += 4
        else:
            scheduled["sum_decode_kv_tokens"] += 1

    refusal = _publication_refusal(tmp_path, phase, tamper)
    assert "benchmark_measurement raw sample 3 does not hold the workload of its point" in refusal


@pytest.mark.parametrize("count", [1, 5])
def test_glm_publication_refuses_a_global_warmup_in_the_protocol(tmp_path, count):
    def tamper(payload):
        payload["measurement_protocol"]["preparation"]["warmup_iterations"] = count

    refusal = _publication_refusal(tmp_path, "prefill", tamper)
    assert (
        "measurement_protocol.preparation.warmup_iterations must be 0 for the GLM-5.3-Flash producer: "
        f"expected 0, found {count}"
    ) in refusal


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_glm_publication_refuses_a_raw_sample_whose_count_is_below_its_point(tmp_path, phase):
    # The decode case holds the count of the first recorded step of a decode repetition: the point's KV total less one
    # token for each request.
    def tamper(payload):
        row = payload["results"][0]
        scheduled = row["fpms"][0]["benchmark_measurement"]["raw_fpms"][3]["scheduled_requests"]
        if phase == "prefill":
            scheduled["sum_prefill_tokens"] -= 4
        else:
            scheduled["sum_decode_kv_tokens"] -= row["point"]["batch_size"]

    refusal = _publication_refusal(tmp_path, phase, tamper)
    assert "benchmark_measurement raw sample 3 does not hold the workload of its point" in refusal


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_glm_publication_refuses_a_raw_sample_of_another_workload_in_a_later_point(tmp_path, phase):
    def tamper(payload):
        row = payload["results"][-1]
        assert row is not payload["results"][0]
        scheduled = row["fpms"][0]["benchmark_measurement"]["raw_fpms"][5]["scheduled_requests"]
        if phase == "prefill":
            scheduled["sum_prefill_tokens"] += 4
        else:
            scheduled["sum_decode_kv_tokens"] += 1

    refusal = _publication_refusal(tmp_path, phase, tamper)
    assert "benchmark_measurement raw sample 5 does not hold the workload of its point" in refusal


_ABSENT = object()


def _set_scheduled(index, key, value):
    def tamper(payload):
        sample = _first_record(payload)["raw_fpms"][index]
        if key is None:
            sample["scheduled_requests"] = value
        elif value is _ABSENT:
            del sample["scheduled_requests"][key]
        else:
            sample["scheduled_requests"][key] = value(sample["scheduled_requests"][key])

    return tamper


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize(
    ("index", "tamper"),
    [
        pytest.param(0, _set_scheduled(0, None, None), id="first-sample-without-a-mapping"),
        pytest.param(9, _set_scheduled(9, None, []), id="last-sample-holds-a-list"),
        pytest.param(3, _set_scheduled(3, "num_decode_requests", _ABSENT), id="key-absent"),
        pytest.param(3, _set_scheduled(3, "num_prefill_requests", float), id="count-is-a-float"),
        pytest.param(3, _set_scheduled(3, "sum_prefill_kv_tokens", bool), id="count-is-a-boolean"),
        pytest.param(3, _set_scheduled(3, "sum_decode_kv_tokens", str), id="count-is-a-string"),
    ],
)
def test_glm_publication_refuses_a_raw_sample_whose_workload_is_malformed(tmp_path, phase, index, tamper):
    # The producer copies the integer counts of Dynamo's FPM into each raw sample, so a count of another JSON type that
    # compares equal (1.0, False for 0) is no workload that the producer writes.
    refusal = _publication_refusal(tmp_path, phase, tamper)
    assert f"benchmark_measurement raw sample {index} does not hold the workload of its point" in refusal


@pytest.mark.parametrize("value", [True, 0.0, 1.0, "0", None], ids=["boolean", "zero-float", "float", "string", "null"])
def test_glm_publication_keeps_the_form_refusal_of_a_warmup_count_that_is_no_integer(tmp_path, value):
    def tamper(payload):
        payload["measurement_protocol"]["preparation"]["warmup_iterations"] = value

    refusal = _publication_refusal(tmp_path, "prefill", tamper)
    assert "measurement_protocol has malformed preparation settings" in refusal


def _global_warmup(payload):
    payload["measurement_protocol"]["preparation"]["warmup_iterations"] = 5


def _warmup_history_of_another_status(payload):
    payload["warmup_evidence"]["status"] = "pending"


def _unobserved_is_text(payload):
    payload["measurement_protocol"]["unobserved"] = "kv_cache_tensors"


def _raw_sample_of_another_workload(payload):
    _first_record(payload)["raw_fpms"][3]["scheduled_requests"]["sum_prefill_tokens"] += 4


def _eleven_expected_samples(payload):
    _first_record(payload)["expected_internal_samples"] = 11


def _raw_sample_is_a_list(payload):
    _first_record(payload)["raw_fpms"][3] = []


def _raw_sample_without_its_sample_record(payload):
    del _first_record(payload)["raw_fpms"][3]["benchmark_sample"]


@pytest.mark.parametrize(
    ("first", "second", "text"),
    [
        pytest.param(
            _unobserved_is_text,
            _global_warmup,
            "measurement_protocol must describe unobserved inputs",
            id="unobserved-inputs-before-the-global-warmup",
        ),
        pytest.param(
            _global_warmup,
            _warmup_history_of_another_status,
            "measurement_protocol.preparation.warmup_iterations must be 0 for the GLM-5.3-Flash producer: "
            "expected 0, found 5",
            id="global-warmup-before-the-warmup-history",
        ),
        pytest.param(
            _eleven_expected_samples,
            _raw_sample_of_another_workload,
            "benchmark_measurement does not hold the producer's ten measured repetitions",
            id="ten-repetitions-before-the-raw-sample-workload",
        ),
        pytest.param(
            _raw_sample_is_a_list,
            lambda payload: None,
            "benchmark_measurement has invalid raw counter/rank/timing evidence",
            id="raw-sample-form-before-the-raw-sample-workload",
        ),
        pytest.param(
            _raw_sample_of_another_workload,
            _raw_sample_without_its_sample_record,
            "benchmark_measurement raw sample 3 does not hold the workload of its point",
            id="raw-sample-workload-before-the-observed-execution",
        ),
    ],
)
def test_glm_publication_reads_the_measurement_record_in_its_order(tmp_path, first, second, text):
    # The check of the measurement record that runs first names its fault when an artifact holds two faults. A raw
    # sample that is no mapping holds no workload, so the form check of the raw samples names it.
    def tamper(payload):
        first(payload)
        second(payload)

    assert text in _publication_refusal(tmp_path, "prefill", tamper)


def test_glm_publication_refuses_an_artifact_without_the_producer_protocol(tmp_path):
    # The producer writes its measurement protocol into every rank artifact, so an artifact without it is not the
    # producer's, although the native validator accepts it.
    cell = glm_cell("prefill")
    write_glm_rank(_pod(tmp_path, cell), glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED]))
    _validate(tmp_path, cell)
    with pytest.raises(ValueError) as error:
        database.aggregate_cell(_glm_plan(), cell, tmp_path, expected_attempt_id=ATTEMPT_ID)
    assert "measurement_protocol of a GLM-5.3-Flash producer artifact must be present" in str(error.value)


@pytest.mark.parametrize(
    ("stamps", "regime", "published"),
    [
        # The native row reports real_prefix, and publication labels the same prefix real_kv.
        pytest.param(["prefill_real_seed"], "real_prefix", "real_kv", id="real-seed"),
        pytest.param(["prefill_fake_prefix"], "fake_prefix", None, id="fake-prefix"),
    ],
)
def test_execution_identity_cached_prefill_accepts_real_prefix_stamp(tmp_path, monkeypatch, stamps, regime, published):
    cell = glm_cell("prefill")
    write_glm_rank(_pod(tmp_path, cell), glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED]))
    valid = _validate(tmp_path, cell)
    cold, cached = valid.points
    collection = replace(valid, points=(cold, _restamp(cached, stamps, regime)))
    plan = _glm_plan()
    if published is None:
        with pytest.raises(ValueError) as error:
            _publish(monkeypatch, tmp_path, cell, collection, plan)
        assert str(error.value) == REAL_KV_REFUSAL.format(regime)
    else:
        rows = _publish(monkeypatch, tmp_path, cell, collection, plan)
        assert [row["kv_seed_regime"] for row in rows] == ["n/a", published]


@pytest.mark.parametrize("kvwarm", [None, WARMUP_SKIP], ids=["no-warmup-block", "warmup-skip"])
def test_cached_prefill_regime_follows_its_stamp_not_the_decode_warmup_block(tmp_path, monkeypatch, kvwarm):
    cell = glm_cell("prefill")
    write_glm_rank(_pod(tmp_path, cell), glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED]))
    collection = replace(_validate(tmp_path, cell), kvwarm_meta=kvwarm)
    rows = _publish(monkeypatch, tmp_path, cell, collection)
    assert [row["kv_seed_regime"] for row in rows] == ["n/a", "real_kv"]


def test_cached_prefill_with_the_real_kv_stamp_follows_the_warmup_block(tmp_path, monkeypatch):
    """No adapter writes both stamps. A point with the real-KV stamp is classified by the warm-up block, as before."""
    cell = glm_cell("prefill")
    write_glm_rank(_pod(tmp_path, cell), glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED]))
    valid = _validate(tmp_path, cell)
    cold, cached = valid.points
    both = _restamp(cached, ["prefill_real_seed", "kvwarm_real_kv"], "real_prefix")
    collection = replace(valid, points=(cold, both), kvwarm_meta=WARMUP_SKIP)
    with pytest.raises(ValueError) as error:
        _publish(monkeypatch, tmp_path, cell, collection)
    assert str(error.value) == REAL_KV_REFUSAL.format("skip:moe_tp_balanced_by_construction")


def test_glm_identity_decode_without_real_kv_is_refused(tmp_path, monkeypatch):
    cell = glm_cell("decode")
    write_glm_rank(_pod(tmp_path, cell), glm_native_payload("decode", points=DECODE_POINTS))
    valid = _validate(tmp_path, cell)
    fallback = tuple(_restamp(measurement, ["kvwarm_fake_fallback"], "fake_fallback") for measurement in valid.points)
    skipped = replace(valid, kvwarm_meta=WARMUP_SKIP, points=fallback)
    with pytest.raises(ValueError) as error:
        _publish(monkeypatch, tmp_path, cell, skipped)
    assert str(error.value) == REAL_KV_REFUSAL.format("skip:moe_tp_balanced_by_construction")


def test_glm_decode_artifact_with_a_warmup_skip_is_refused_at_validation(tmp_path):
    cell = glm_cell("decode")
    fallback_points = [{**point, "sample_reasons": ["explicit", "kvwarm_fake_fallback"]} for point in DECODE_POINTS]
    payload = glm_native_payload("decode", points=fallback_points)
    payload["kvwarm"] = dict(WARMUP_SKIP)
    for row in payload["results"]:
        row["kv_seed_regime"] = "fake_fallback"
    write_glm_rank(_pod(tmp_path, cell), payload)
    with pytest.raises(ValueError, match="native GLM-5.3-Flash result lacks valid kvwarm"):
        database.aggregate_cell(_glm_plan(), cell, tmp_path, expected_attempt_id=ATTEMPT_ID)


def test_published_glm_pair_loads_through_the_rust_fpm_loader(tmp_path):
    """The loader refuses a cached prefill or decode row of a cell with an execution identity unless it is real_kv."""
    import aisim_core
    from aisim_core.sdk.rust_engine_step import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    plan = _glm_plan()
    plan.backend_version = "glm-published-pair"
    rows = []
    shape = _glm_producer_shape(tmp_path)
    for phase, points in (("prefill", [PREFILL_COLD, PREFILL_CACHED]), ("decode", DECODE_POINTS)):
        # The loader selects cells by the quantization that the SDK resolves for the checkpoint.
        cell = replace(
            glm_cell(phase),
            weight_quantization="fp8_block",
            gemm_quant_mode="fp8_block",
            moe_quant_mode="fp8_block",
            fmha_quant_mode="bfloat16",
        )
        payload = glm_native_payload(phase, points=points)
        shape(phase, payload)
        write_glm_rank(_pod(tmp_path / phase, cell), payload)
        rows += database.aggregate_cell(plan, cell, tmp_path / phase, expected_attempt_id=ATTEMPT_ID)
    systems = tmp_path / "systems"
    _parquet, metadata, _skipped = database.write_formal_database(plan, rows, systems_root=systems / "data")
    assert {
        (
            row["measurement_policy"],
            row["global_warmup_iterations"],
            row["warmup_repeats"],
            row["measurement_repeats"],
            row["state_protocol"],
            row["timing_boundary"],
        )
        for row in rows
    } == {
        (
            "vllm_native_fpm_prefix_seed_median_v1",
            0,
            5,
            10,
            "glm53flash_prefix_cache_real_seed_v1",
            "dynamo_vllm_instrumented_scheduler_fpm_wall_time",
        )
    }
    sidecar = json.loads(metadata.read_text())
    assert (sidecar["schema_version"], sidecar["measurement_policy"]) == (7, "vllm_native_fpm_prefix_seed_median_v1")
    assert (sidecar["warmup_repeats"], sidecar["measurement_repeats"]) == (5, 10)
    system_file = f"{plan.system}.yaml"
    shutil.copyfile(Path(aisim_core.__file__).parent / "systems" / system_file, systems / system_file)
    engine = dict(
        schema_version=1,
        model_name=GLM_MODEL,
        system_name=plan.system,
        backend=plan.backend,
        backend_version=plan.backend_version,
        systems_path=str(systems),
        enable_shared_layer=False,
        strict_provenance=True,
        tp_size=1,
        pp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
        attention_dp_size=1,
        database_mode="SILICON",
        forward_model="fpm",
    )
    model = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig.from_legacy_engine_config(engine, "aggregated")
    )
    # Each published point is a measured coordinate, so the model returns its latency.
    for row in rows:
        decode = row["workload_kind"] == "decode"
        scheduled = dict(
            num_prefill_requests=0 if decode else row["batch_size"],
            num_decode_requests=row["batch_size"] if decode else 0,
            sum_prefill_tokens=row["total_prefill_tokens"],
            sum_prefill_kv_tokens=0 if decode else row["total_kv_read_tokens"],
            sum_decode_kv_tokens=row["total_kv_read_tokens"] if decode else 0,
            var_prefill_length=0.0,
            var_decode_kv_tokens=0.0,
        )
        fpm = dict(version=1, wall_time=1.0, scheduled_requests=scheduled)
        assert model.estimate_forward_pass_time_ms(fpm) == pytest.approx(row["latency_ms"])


@pytest.mark.parametrize("mode", [None, "eager"], ids=["no-execution-mode", "eager"])
def test_rows_of_other_models_keep_the_single_sample_policy(tmp_path, monkeypatch, mode):
    # A cell without an execution identity has no execution mode, and a DeepSeek V4.1 cell has the audited mode eager.
    # Only the mode of the GLM-5.3-Flash producer takes the median label.
    cell = glm_cell("prefill")
    write_glm_rank(_pod(tmp_path, cell), glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED]))
    valid = _validate(tmp_path, cell)
    rows = _publish(monkeypatch, tmp_path, cell, replace(valid, execution_mode=mode))
    assert len(rows) == 2
    for row in rows:
        assert (row["measurement_policy"], row["warmup_repeats"], row["measurement_repeats"]) == (
            database.SINGLE_SAMPLE_MEASUREMENT_POLICY,
            0,
            1,
        )
        assert not {"state_protocol", "timing_boundary"} & row.keys()


def _producer_cells(tmp_path: Path) -> dict[str, tuple[FPMCell, Path]]:
    """The prefill and the decode cell of GLM-5.3-Flash, each with an artifact in the shape that the producer writes."""
    shape = _glm_producer_shape(tmp_path)
    cells = {}
    for phase, points in (("prefill", [PREFILL_COLD, PREFILL_CACHED]), ("decode", DECODE_POINTS)):
        cell = glm_cell(phase)
        payload = glm_native_payload(phase, points=points)
        shape(phase, payload)
        write_glm_rank(_pod(tmp_path / phase, cell), payload)
        cells[phase] = (cell, tmp_path / phase)
    return cells


@pytest.mark.parametrize("warmup", [1, 5, -1, False, 0.0], ids=["one", "five", "negative", "boolean", "zero-float"])
def test_glm_cell_under_a_plan_with_a_global_warmup_is_refused_before_a_pair_is_written(tmp_path, warmup):
    # The loader of a published pair reads a median row only with a global warm-up of the integer 0, so a median row of
    # this plan would make the whole pair unreadable. The single-sample label of a pair sealed with it has no such rule.
    plan = _glm_plan()
    plan.options = SimpleNamespace(warmup_iterations=warmup)
    cell, cell_dir = _producer_cells(tmp_path)["prefill"]
    with pytest.raises(ValueError) as error:
        database.aggregate_cell(plan, cell, cell_dir, expected_attempt_id=ATTEMPT_ID)
    assert str(error.value) == (
        f"{cell.cell_id} is a GLM-5.3-Flash producer cell under a plan with warmup_iterations={warmup!r}, and its rows "
        "carry measurement_policy='vllm_native_fpm_prefix_seed_median_v1', which requires a global warm-up of the "
        "integer 0"
    )
    rows = database.aggregate_cell(plan, cell, cell_dir, expected_attempt_id=ATTEMPT_ID, median_policy=False)
    assert len(rows) == 2
    assert [(row["measurement_policy"], repr(row["global_warmup_iterations"])) for row in rows] == [
        (database.SINGLE_SAMPLE_MEASUREMENT_POLICY, repr(warmup))
    ] * len(rows)


def _powered_publication(monkeypatch, tmp_path, *, mode="native_graph_policy", measure_power=True):
    """A cell whose validated collection holds power-window artifacts of ``mode``, and a plan with ``measure_power``."""
    cell = glm_cell("prefill")
    write_glm_rank(_pod(tmp_path, cell), glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED]))
    valid = _validate(tmp_path, cell)
    assert valid.execution_mode == "native_graph_policy"
    powered = replace(
        valid,
        execution_mode=mode,
        artifact_schema_version=database.FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION,
        points=tuple(replace(point, power_w=100.0) for point in valid.points),
    )
    plan = _glm_plan()
    plan.options = SimpleNamespace(warmup_iterations=0, measure_power=measure_power)
    monkeypatch.setattr(database, "validate_native_collection", lambda *_args, **_kwargs: powered)
    monkeypatch.setattr(database, "extract_measurement_evidence", lambda *_args, **_kwargs: {})
    return plan, cell


@pytest.mark.parametrize("median_policy", [True, False], ids=["median-label", "single-sample-label"])
def test_glm_cell_with_power_window_artifacts_is_refused(tmp_path, monkeypatch, median_policy):
    # The median label holds no power, and the power-window label names a single sample, so no label is true for the
    # rows of a producer cell with a power window.
    plan, cell = _powered_publication(monkeypatch, tmp_path)
    with pytest.raises(ValueError) as error:
        database.aggregate_cell(plan, cell, tmp_path, expected_attempt_id=ATTEMPT_ID, median_policy=median_policy)
    assert str(error.value) == (
        f"{cell.cell_id} wrote power-window artifacts for a GLM-5.3-Flash producer cell, and no FPM measurement "
        "policy describes the rows of such a cell with a power window"
    )


@pytest.mark.parametrize("median_policy", [True, False], ids=["median-label", "single-sample-label"])
def test_glm_cell_with_power_window_artifacts_under_a_plan_without_measure_power_keeps_that_refusal(
    tmp_path, monkeypatch, median_policy
):
    # A producer cell with power-window artifacts under a plan without measure_power holds two faults. The refusal of
    # the plan runs first, so the cell reads its text.
    plan, cell = _powered_publication(monkeypatch, tmp_path, measure_power=False)
    with pytest.raises(ValueError) as error:
        database.aggregate_cell(plan, cell, tmp_path, expected_attempt_id=ATTEMPT_ID, median_policy=median_policy)
    assert str(error.value) == f"{cell.cell_id} wrote power-window artifacts under a plan without measure_power"


@pytest.mark.parametrize("mode", [None, "eager"], ids=["no-execution-mode", "eager"])
def test_powered_cell_of_another_mode_keeps_the_power_window_label(tmp_path, monkeypatch, mode):
    # Only the mode of the GLM-5.3-Flash producer is refused with power-window artifacts. A cell without an execution
    # mode and a cell of the audited mode eager keep the power-window label and its power.
    plan, cell = _powered_publication(monkeypatch, tmp_path, mode=mode)
    rows = database.aggregate_cell(plan, cell, tmp_path, expected_attempt_id=ATTEMPT_ID)
    assert len(rows) == 2
    assert {(row["measurement_policy"], row["power_w"]) for row in rows} == {
        (database.POWER_WINDOW_MEASUREMENT_POLICY, 100.0)
    }


@pytest.mark.parametrize("order", ["median-first", "single-first"])
def test_glm_rows_and_single_sample_rows_cannot_share_a_database(tmp_path, order):
    plan = _glm_plan()
    (prefill, prefill_dir), (decode, decode_dir) = _producer_cells(tmp_path).values()
    median = database.aggregate_cell(plan, prefill, prefill_dir, expected_attempt_id=ATTEMPT_ID)
    single = database.aggregate_cell(plan, decode, decode_dir, expected_attempt_id=ATTEMPT_ID, median_policy=False)
    first, second = (median, single) if order == "median-first" else (single, median)
    systems = tmp_path / "systems"
    parquet, metadata, _skipped = database.write_formal_database(plan, first, systems_root=systems)
    sealed = (parquet.read_bytes(), metadata.read_bytes())
    with pytest.raises(ValueError) as error:
        database.write_formal_database(plan, second, systems_root=systems)
    assert str(error.value) == (
        "cannot mix GLM-5.3-Flash producer rows and other FPM rows in one database: the sidecar holds one "
        "measurement_policy, and 'vllm_native_fpm_prefix_seed_median_v1' binds every row. Publish to a clean "
        f"destination: {parquet}"
    )
    assert (parquet.read_bytes(), metadata.read_bytes()) == sealed


@pytest.mark.parametrize("order", ["median-first", "power-first"])
def test_glm_rows_and_power_window_rows_read_the_power_window_refusal(tmp_path, order):
    # A pair cannot hold power-window rows and median rows. The power-window refusal runs first, so it names the fault.
    plan = _glm_plan()
    (prefill, prefill_dir), (decode, decode_dir) = _producer_cells(tmp_path).values()
    median = database.aggregate_cell(plan, prefill, prefill_dir, expected_attempt_id=ATTEMPT_ID)
    single = database.aggregate_cell(plan, decode, decode_dir, expected_attempt_id=ATTEMPT_ID, median_policy=False)
    power = [
        {**row, "measurement_policy": database.POWER_WINDOW_MEASUREMENT_POLICY, "power_w": 120.0} for row in single
    ]
    first, second = (median, power) if order == "median-first" else (power, median)
    systems = tmp_path / "systems"
    parquet, metadata, _skipped = database.write_formal_database(plan, first, systems_root=systems)
    sealed = (parquet.read_bytes(), metadata.read_bytes())
    with pytest.raises(ValueError) as error:
        database.write_formal_database(plan, second, systems_root=systems)
    assert str(error.value) == (
        "cannot mix power-window and latency-only FPM rows in one database: schema 8 requires every row to carry "
        "measurement_policy='dynamo_native_single_sample_power_window_v1'. Publish to a clean destination, or collect "
        f"every cell with the same --fpm-measure-power setting: {parquet}"
    )
    assert (parquet.read_bytes(), metadata.read_bytes()) == sealed


def test_glm_rows_cannot_join_rows_without_a_measurement_policy(tmp_path):
    plan = _glm_plan()
    (prefill, prefill_dir), (decode, decode_dir) = _producer_cells(tmp_path).values()
    median = database.aggregate_cell(plan, prefill, prefill_dir, expected_attempt_id=ATTEMPT_ID)
    single = database.aggregate_cell(plan, decode, decode_dir, expected_attempt_id=ATTEMPT_ID, median_policy=False)
    bare = [{key: value for key, value in row.items() if key != "measurement_policy"} for row in single]
    systems = tmp_path / "systems"
    parquet, metadata, _skipped = database.write_formal_database(plan, bare, systems_root=systems)
    sealed = (parquet.read_bytes(), metadata.read_bytes())
    with pytest.raises(ValueError) as error:
        database.write_formal_database(plan, median, systems_root=systems)
    assert str(error.value) == (
        "cannot mix GLM-5.3-Flash producer rows and other FPM rows in one database: the sidecar holds one "
        "measurement_policy, and 'vllm_native_fpm_prefix_seed_median_v1' binds every row. Publish to a clean "
        f"destination: {parquet}"
    )
    assert (parquet.read_bytes(), metadata.read_bytes()) == sealed


@pytest.mark.parametrize("first_median", [False, True], ids=["single", "median"])
def test_first_publisher_reuse_requires_the_same_measurement_policy(tmp_path, first_median):
    plan = _glm_plan()
    cell, directory = _producer_cells(tmp_path)["prefill"]
    single = database.aggregate_cell(plan, cell, directory, expected_attempt_id=ATTEMPT_ID, median_policy=False)
    median = database.aggregate_cell(plan, cell, directory, expected_attempt_id=ATTEMPT_ID)
    systems = tmp_path / "systems"
    first, different = (median, single) if first_median else (single, median)
    parquet, metadata, _ = database.write_formal_database(plan, first, systems_root=systems)
    sealed = parquet.read_bytes(), metadata.read_bytes()
    for rows in (single, median):
        for row in rows:
            row["collector_attempt_id"] = "f" * 32
    assert database.write_formal_database(plan, first, systems_root=systems) == (parquet, metadata, (cell.cell_id,))
    with pytest.raises(ValueError, match="Publish to a clean destination"):
        database.write_formal_database(plan, different, systems_root=systems)
    reuse = dict(required_cells=(cell,), reused_cell_ids=(cell.cell_id,))
    if first_median:
        saved = database.validate_formal_database_commit(parquet, metadata, plan, **reuse)
        assert saved["measurement_policy"] == database.VLLM_PREFIX_SEED_MEDIAN_POLICY
    else:
        with pytest.raises(ValueError, match="measurement_policy differs from the GLM producer cell"):
            database.validate_formal_database_commit(parquet, metadata, plan, **reuse)
    assert (parquet.read_bytes(), metadata.read_bytes()) == sealed


def test_only_verified_old_single_sample_rows_can_select_the_historical_policy():
    cell = glm_cell("prefill")
    old = replace(cell, glm_producer_digests=None)
    hashes = {cell.cell_id: "a" * 64}
    metadata = {"measurement_policy": database.SINGLE_SAMPLE_MEASUREMENT_POLICY, "cell_rows": hashes}
    assert not database.published_median_policy(metadata, old, hashes)
    assert database.published_median_policy(metadata, cell, hashes)
    assert database.published_median_policy(metadata, old, None)
    assert database.published_median_policy(metadata, old, {cell.cell_id: "b" * 64})
    metadata["measurement_policy"] = database.VLLM_PREFIX_SEED_MEDIAN_POLICY
    assert database.published_median_policy(metadata, old, hashes)


@pytest.mark.parametrize(
    "field,value",
    [
        ("warmup_repeats", 5.0),
        ("warmup_repeats", True),
        ("measurement_repeats", 9),
        ("measurement_repeats", None),
        ("measurement_policy", "sglang_native_fpm_radix_seed_median_v1"),
        ("measurement_policy", "unknown"),
        ("backend", "sglang"),
        ("schema_version", 6),
        ("schema_version", 7.0),
    ],
)
def test_invalid_median_sidecar_cannot_be_reopened_or_republished(tmp_path, field, value):
    plan = _glm_plan()
    (prefill, prefill_dir), (decode, decode_dir) = _producer_cells(tmp_path).values()
    plan.cells = (prefill,)
    rows = database.aggregate_cell(plan, prefill, prefill_dir, expected_attempt_id=ATTEMPT_ID)
    incoming = database.aggregate_cell(plan, decode, decode_dir, expected_attempt_id=ATTEMPT_ID)
    systems = tmp_path / "systems"
    parquet, metadata, _ = database.write_formal_database(plan, rows, systems_root=systems)
    sidecar = json.loads(metadata.read_text())
    if value is None:
        del sidecar[field]
    else:
        sidecar[field] = value
    metadata.write_text(json.dumps(sidecar))
    before = (parquet.read_bytes(), metadata.read_bytes())
    with pytest.raises(ValueError, match="median|frozen plan|historical schema-6"):
        database.validate_formal_database_commit(parquet, metadata, plan)
    with pytest.raises(ValueError, match="median"):
        database.write_formal_database(plan, incoming, systems_root=systems)
    assert (parquet.read_bytes(), metadata.read_bytes()) == before


def test_sealed_sglang_median_publication_keeps_its_native_policy(tmp_path):
    from collector.fpm_forward import sglang_native_fpm

    plan = _glm_plan()
    (prefill, prefill_dir), _ = _producer_cells(tmp_path).values()
    plan.cells = (prefill,)
    rows = database.aggregate_cell(plan, prefill, prefill_dir, expected_attempt_id=ATTEMPT_ID)
    plan.backend = "sglang"
    for row in rows:
        row.update(
            backend="sglang",
            measurement_policy="sglang_native_fpm_radix_seed_median_v1",
            state_protocol=sglang_native_fpm.STATE_PROTOCOL,
            timing_boundary=sglang_native_fpm.TIMING_BOUNDARY,
        )
    parquet, metadata, _ = database.write_formal_database(plan, rows, systems_root=tmp_path / "systems")
    assert json.loads(metadata.read_text())["measurement_policy"] == "sglang_native_fpm_radix_seed_median_v1"
    database.validate_formal_database_commit(parquet, metadata, plan)


@pytest.mark.parametrize(
    "field,value",
    [
        ("global_warmup_iterations", False),
        ("warmup_repeats", 4),
        ("measurement_repeats", 10.0),
        ("state_protocol", "other-producer"),
        ("timing_boundary", "other-timer"),
        ("kv_seed_regime", "fake_fallback"),
    ],
)
def test_median_writer_rejects_rows_that_violate_the_native_contract(tmp_path, field, value):
    plan = _glm_plan()
    (prefill, prefill_dir), _ = _producer_cells(tmp_path).values()
    rows = database.aggregate_cell(plan, prefill, prefill_dir, expected_attempt_id=ATTEMPT_ID)
    for row in rows:
        row[field] = value
    destination = tmp_path / "systems"
    with pytest.raises(ValueError, match="FPM median row"):
        database.write_formal_database(plan, rows, systems_root=destination)
    assert not list(destination.rglob("*.parquet"))


@pytest.mark.parametrize("case", ["single-sample-label", "median-label"])
def test_publication_verifies_with_its_frozen_cells_and_sealed_checkpoint_rows(tmp_path, case):
    import pyarrow.parquet as pq

    plan = _glm_plan()
    cells = _producer_cells(tmp_path)
    median = case == "median-label"
    if not median:
        cells = {
            phase: (replace(cell, glm_producer_digests=None), directory) for phase, (cell, directory) in cells.items()
        }
    rows = [
        row
        for cell, cell_dir in cells.values()
        for row in database.aggregate_cell(plan, cell, cell_dir, expected_attempt_id=ATTEMPT_ID, median_policy=median)
    ]
    parquet, metadata, _skipped = database.write_formal_database(plan, rows, systems_root=tmp_path / "systems")
    # The runner saves these hashes independently in the terminal collection checkpoint.
    published = database.validate_formal_database_commit(
        parquet, metadata, plan, required_cells=tuple(cell for cell, _cell_dir in cells.values())
    )
    checkpoint_rows = published["cell_rows"]
    again = [
        row
        for cell, cell_dir in cells.values()
        for row in database.aggregate_cell(
            plan,
            cell,
            cell_dir,
            expected_attempt_id=ATTEMPT_ID,
            median_policy=database.published_median_policy(published, cell, checkpoint_rows),
        )
    ]
    canonical = lambda row: json.dumps(row, sort_keys=True, allow_nan=False)
    assert sorted(map(canonical, again)) == sorted(map(canonical, pq.read_table(parquet).to_pylist()))


def test_publication_and_readiness_aggregate_with_the_label_of_the_producer_contract():
    """Publication and readiness aggregate with the label of the producer contract. Finalization and collection
    validation consult the frozen cell and checkpoint; tests/unit/test_onboard_runtime.py exercises both readers."""
    import ast

    import collector.fpm_forward

    import aisim.support

    sources = {
        "collection_readiness": Path(aisim.support.__file__).parent / "collection_readiness.py",
        "runner": Path(collector.fpm_forward.__file__).parent / "runner.py",
    }
    keywords = {}
    for name, path in sources.items():
        calls = [
            node
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "aggregate_cell"
        ]
        keywords[name] = [
            [ast.unparse(keyword.value) for keyword in call.keywords if keyword.arg == "median_policy"]
            for call in calls
        ]
    assert keywords == {
        "collection_readiness": [[]],
        "runner": [[]],
    }


def test_glm_producer_record_must_name_the_supported_vllm(tmp_path):
    # vLLM 0.33.1 is another runtime, although its version shares the release line of the supported one.
    cell = glm_cell("prefill")
    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    payload["producer"]["vllm_package_version"] = "0.33.1"
    write_glm_rank(_pod(tmp_path, cell), payload)
    with pytest.raises(
        ValueError,
        match=r"^native GLM-5\.3-Flash result lacks valid producer\.vllm_package_version: expected '0\.33\.0', "
        r"found '0\.33\.1': .+benchmark\.json$",
    ):
        _validate(tmp_path, cell)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("instrumentation_revision", "0" * 40),
        ("runtime_scheduler_revision", "0" * 40),
        ("runtime_distribution", "ai-dynamo 1.6.0.dev20261010"),
        ("real_seed_port_source", "ai-dynamo/dynamo@main instrumented_scheduler._bench_realseed_*"),
        ("queued_metrics_port_source", "ai-dynamo/dynamo@main instrumented_scheduler._compute_queued"),
        ("vllm_package_version", "0.33.0+local"),
        ("reviewed_scheduler_api_revision", "0" * 40),
        ("runtime_source_manifest_sha256", "0" * 64),
        ("overlay_sha256", "0" * 64),
        # The same number in another JSON type is another record.
        ("context_policy_version", 1.0),
        ("warmup_repeats", 4),
        ("measurement_repeats", 9),
        ("measurement_repeats", None),
    ],
)
def test_glm_producer_record_must_be_the_supported_producers(tmp_path, field, value):
    cell = glm_cell("prefill")
    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    expected = payload["producer"][field]
    if value is None:
        del payload["producer"][field]
    else:
        payload["producer"][field] = value
    write_glm_rank(_pod(tmp_path, cell), payload)
    with pytest.raises(ValueError) as refusal:
        _validate(tmp_path, cell)
    assert re.fullmatch(
        rf"native GLM-5\.3-Flash result lacks valid producer\.{field}: expected {re.escape(repr(expected))}, "
        rf"found {re.escape(repr(value))}: .+benchmark\.json",
        str(refusal.value),
    ), str(refusal.value)


def test_glm_producer_record_must_not_add_a_field(tmp_path):
    cell = glm_cell("prefill")
    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    payload["producer"]["patched"] = True
    write_glm_rank(_pod(tmp_path, cell), payload)
    with pytest.raises(
        ValueError,
        match=r"^native GLM-5\.3-Flash result lacks valid producer\.patched: expected no such field, found True: "
        r".+benchmark\.json$",
    ):
        _validate(tmp_path, cell)


def test_glm_producer_record_digests_are_those_of_the_shipped_producer_files():
    record = native_artifact._glm_producer_record()
    for field, name in (
        ("runtime_source_manifest_sha256", "runtime-source-sha256.json"),
        ("overlay_sha256", "glm53flash_prefix_scheduler.py"),
    ):
        assert record[field] == hashlib.sha256((PRODUCER_DIR / name).read_bytes()).hexdigest()
    assert record["vllm_package_version"] == "0.33.0"


def _receipt(cell_dir: Path, cell: FPMCell, **changes) -> Path:
    """Write a producer receipt for the test cell, with ``changes`` applied to its top-level keys."""
    receipt = {
        "schema_name": "aic_fpm_producer_receipt",
        "schema_version": 1,
        "plan_sha256": PLAN_SHA256,
        "cell_id": cell.cell_id,
        "attempt_id": ATTEMPT_ID,
        "producer": {"runtime_source_manifest_sha256": "a" * 64, "overlay_sha256": "b" * 64},
        **changes,
    }
    path = cell_dir / "producer-receipt.json"
    path.write_text(json.dumps(receipt))
    return path


def _cell_of_another_producer_revision(tmp_path: Path) -> FPMCell:
    """A prefill cell whose artifact names the producer digests "a" * 64 and "b" * 64, not those of this checkout."""
    cell = replace(glm_cell("prefill"), glm_producer_digests=GlmProducerDigests("a" * 64, "b" * 64))
    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    payload["producer"].update(runtime_source_manifest_sha256="a" * 64, overlay_sha256="b" * 64)
    write_glm_rank(_pod(tmp_path, cell), payload)
    return cell


def test_reader_without_a_receipt_keeps_the_rule_of_the_reading_checkout(tmp_path):
    cell = _cell_of_another_producer_revision(tmp_path)
    with pytest.raises(ValueError) as refusal:
        _validate(tmp_path, cell)
    text = str(refusal.value)
    assert text.startswith(
        "native GLM-5.3-Flash result lacks valid producer.runtime_source_manifest_sha256: expected '"
    ), text
    assert "found 'aaaa" in text


def test_reader_takes_the_producer_digests_of_a_receipt(tmp_path):
    cell = _cell_of_another_producer_revision(tmp_path)
    _receipt(tmp_path, cell)
    assert len(_validate(tmp_path, cell).points) == 2


@pytest.mark.parametrize(
    ("change", "name", "key", "expected"),
    [
        ({"plan_sha256": "0" * 64}, "plan", "plan_sha256", PLAN_SHA256),
        ({"cell_id": "fpm-other"}, "cell", "cell_id", None),
        ({"attempt_id": "a2"}, "attempt", "attempt_id", ATTEMPT_ID),
        # A receipt of another plan, cell and attempt names the plan, the first binding that the reader compares.
        ({"plan_sha256": "0" * 64, "cell_id": "fpm-other", "attempt_id": "a2"}, "plan", "plan_sha256", PLAN_SHA256),
    ],
    ids=["plan", "cell", "attempt", "plan-cell-and-attempt"],
)
def test_receipt_of_another_plan_cell_or_attempt_is_refused(tmp_path, change, name, key, expected):
    cell = _cell_of_another_producer_revision(tmp_path)
    path = _receipt(tmp_path, cell, **change)
    expected = cell.cell_id if expected is None else expected
    with pytest.raises(ValueError) as refusal:
        _validate(tmp_path, cell)
    assert str(refusal.value) == (
        f"producer receipt names another {name}: {key} actual={change[key]!r} expected={expected!r}: {path}"
    )


_RECEIPT_KEYS = "['attempt_id', 'cell_id', 'plan_sha256', 'producer', 'schema_name', 'schema_version']"
_RECEIPT_OBJECT = f"it must be a JSON object with exactly the keys {_RECEIPT_KEYS}"
_RECEIPT_VERSION = "schema_version must be the integer 1"
_RECEIPT_PRODUCER = (
    "producer must be a JSON object with exactly the keys ['overlay_sha256', 'runtime_source_manifest_sha256']"
)
_RECEIPT_LINK = "it must be a regular file, not a symbolic link"
_RECEIPT_TEXT = "it must be JSON text in UTF-8"


def _write_receipt_text(text: str):
    def write(cell_dir: Path, _cell: FPMCell) -> None:
        (cell_dir / "producer-receipt.json").write_text(text)

    return write


def _write_receipt_bytes(data: bytes):
    def write(cell_dir: Path, _cell: FPMCell) -> None:
        (cell_dir / "producer-receipt.json").write_bytes(data)

    return write


def _write_receipt_without(key: str):
    def write(cell_dir: Path, cell: FPMCell) -> None:
        path = _receipt(cell_dir, cell)
        receipt = json.loads(path.read_text())
        del receipt[key]
        path.write_text(json.dumps(receipt))

    return write


def _write_receipt_with(**changes):
    def write(cell_dir: Path, cell: FPMCell) -> None:
        _receipt(cell_dir, cell, **changes)

    return write


def _write_receipt_symlink(cell_dir: Path, cell: FPMCell) -> None:
    """A symbolic link at the receipt path to a valid receipt in a folder beside the cell folder."""
    elsewhere = cell_dir.parent / "elsewhere"
    elsewhere.mkdir()
    target = _receipt(elsewhere, cell)
    (cell_dir / "producer-receipt.json").symlink_to(target)


def _write_receipt_dangling_symlink(cell_dir: Path, _cell: FPMCell) -> None:
    (cell_dir / "producer-receipt.json").symlink_to(cell_dir.parent / "missing.json")


def _write_receipt_directory(cell_dir: Path, _cell: FPMCell) -> None:
    (cell_dir / "producer-receipt.json").mkdir()


@pytest.mark.parametrize(
    ("write", "rule"),
    [
        (_write_receipt_text("[]"), _RECEIPT_OBJECT),
        (_write_receipt_text("null"), _RECEIPT_OBJECT),
        (_write_receipt_text("5"), _RECEIPT_OBJECT),
        (_write_receipt_text("{"), _RECEIPT_TEXT),
        (_write_receipt_bytes(b"\xff\xfe{}"), _RECEIPT_TEXT),
        (_write_receipt_without("attempt_id"), _RECEIPT_OBJECT),
        (_write_receipt_with(note="added"), _RECEIPT_OBJECT),
        (_write_receipt_with(schema_version="1"), _RECEIPT_VERSION),
        (_write_receipt_with(schema_version=True), _RECEIPT_VERSION),
        (_write_receipt_with(schema_version=2), _RECEIPT_VERSION),
        (_write_receipt_with(schema_version=1.0), _RECEIPT_VERSION),
        (_write_receipt_with(schema_name="other"), "schema_name must be 'aic_fpm_producer_receipt'"),
        (
            _write_receipt_with(producer={"runtime_source_manifest_sha256": "a" * 63, "overlay_sha256": "b" * 64}),
            "producer.runtime_source_manifest_sha256 must be 64 lowercase hexadecimal characters",
        ),
        (
            _write_receipt_with(producer={"runtime_source_manifest_sha256": "A" * 64, "overlay_sha256": "b" * 64}),
            "producer.runtime_source_manifest_sha256 must be 64 lowercase hexadecimal characters",
        ),
        (
            _write_receipt_with(
                producer={"runtime_source_manifest_sha256": "a" * 64, "overlay_sha256": "b" * 64, "note": "added"}
            ),
            _RECEIPT_PRODUCER,
        ),
        (_write_receipt_with(producer=[]), _RECEIPT_PRODUCER),
        (_write_receipt_with(producer=5), _RECEIPT_PRODUCER),
        (_write_receipt_symlink, _RECEIPT_LINK),
        (_write_receipt_dangling_symlink, _RECEIPT_LINK),
        (_write_receipt_directory, "it must be a regular file"),
    ],
    ids=[
        "list",
        "null",
        "number",
        "no-json",
        "no-utf8",
        "no-attempt-id",
        "added-key",
        "version-string",
        "version-bool",
        "version-2",
        "version-float",
        "other-schema",
        "short-digest",
        "upper-case-digest",
        "producer-added-key",
        "producer-list",
        "producer-number",
        "symlink",
        "dangling-symlink",
        "directory",
    ],
)
def test_malformed_receipt_is_refused(tmp_path, write, rule):
    cell_dir = tmp_path / "cell"
    cell = _cell_of_another_producer_revision(cell_dir)
    write(cell_dir, cell)
    path = cell_dir / "producer-receipt.json"
    with pytest.raises(ValueError) as refusal:
        _validate(cell_dir, cell)
    assert str(refusal.value) == f"invalid producer receipt: {rule}: {path}"


@pytest.mark.parametrize("legacy_plan", [False, True])
def test_matching_receipt_and_artifact_cannot_replace_the_frozen_producer(tmp_path, legacy_plan):
    cell = _cell_of_another_producer_revision(tmp_path)
    cell = replace(cell, glm_producer_digests=None if legacy_plan else GlmProducerDigests.from_runtime(PRODUCER_DIR))
    cell = cell_from_dict(cell.to_dict())
    _receipt(tmp_path, cell)
    with pytest.raises(ValueError, match="producer digests differ from the producer expected for this collection plan"):
        _validate(tmp_path, cell)


@pytest.mark.parametrize(
    ("mask", "mode"), [(0o000, 0o664), (0o002, 0o664), (0o022, 0o644), (0o044, 0o620), (0o077, 0o600)]
)
def test_producer_receipt_respects_the_campaign_umask(tmp_path, mask, mode):
    cell = glm_cell("prefill")

    def write():
        os.umask(mask)
        native_artifact.write_producer_receipt(cell, tmp_path, plan_sha256=PLAN_SHA256, attempt_id=ATTEMPT_ID)

    process = multiprocessing.get_context("fork").Process(target=write)
    process.start()
    process.join()
    assert process.exitcode == 0
    receipt = tmp_path / native_artifact.PRODUCER_RECEIPT_FILENAME
    assert stat.S_IMODE(receipt.stat().st_mode) == mode


def test_concurrent_receipt_writers_use_their_own_file(tmp_path, monkeypatch):
    cell = glm_cell("prefill")
    replace_file = native_artifact.os.replace
    barrier = Barrier(4)
    files = []

    def finish(source, destination):
        files.append(source)
        barrier.wait(timeout=10)
        replace_file(source, destination)

    monkeypatch.setattr(native_artifact.os, "replace", finish)

    def write(_):
        return native_artifact.write_producer_receipt(cell, tmp_path, plan_sha256=PLAN_SHA256, attempt_id=ATTEMPT_ID)

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(write, range(4)))
    assert len(set(files)) == 4
    assert all(path.parent == tmp_path for path in files)
    assert set(paths) == set(tmp_path.iterdir()) == {tmp_path / native_artifact.PRODUCER_RECEIPT_FILENAME}
    assert json.loads(paths[0].read_text())["producer"] == cell.glm_producer_digests._asdict()


def test_failed_receipt_replace_preserves_the_last_receipt_and_cleans_up(tmp_path, monkeypatch):
    cell = glm_cell("prefill")
    receipt = native_artifact.write_producer_receipt(cell, tmp_path, plan_sha256=PLAN_SHA256, attempt_id=ATTEMPT_ID)
    previous = receipt.read_bytes()

    def fail(_src, _dst):
        raise OSError("replacement interrupted")

    monkeypatch.setattr(native_artifact.os, "replace", fail)
    with pytest.raises(OSError, match="replacement interrupted"):
        native_artifact.write_producer_receipt(cell, tmp_path, plan_sha256=PLAN_SHA256, attempt_id="another")
    assert list(tmp_path.iterdir()) == [receipt]
    assert receipt.read_bytes() == previous


def test_receipt_leaves_the_other_producer_fields_to_the_reader(tmp_path):
    cell = replace(glm_cell("prefill"), glm_producer_digests=GlmProducerDigests("a" * 64, "b" * 64))
    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    payload["producer"].update(runtime_source_manifest_sha256="a" * 64, overlay_sha256="b" * 64, warmup_repeats=6)
    write_glm_rank(_pod(tmp_path / "warmup", cell), payload)
    _receipt(tmp_path / "warmup", cell)
    with pytest.raises(ValueError) as refusal:
        _validate(tmp_path / "warmup", cell)
    assert "lacks valid producer.warmup_repeats: expected 5, found 6" in str(refusal.value)

    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    payload["producer"].update(runtime_source_manifest_sha256="c" * 64, overlay_sha256="c" * 64)
    write_glm_rank(_pod(tmp_path / "digests", cell), payload)
    _receipt(tmp_path / "digests", cell)
    with pytest.raises(ValueError) as refusal:
        _validate(tmp_path / "digests", cell)
    # The expected digest is the one of the receipt, and the text says so.
    assert str(refusal.value).startswith(
        f"native GLM-5.3-Flash result lacks valid producer.runtime_source_manifest_sha256: expected {'a' * 64!r} "
        f"(the value of the producer receipt of the cell), found {'c' * 64!r}: "
    ), str(refusal.value)


def test_receipt_is_not_read_for_a_cell_without_the_producer_contract(tmp_path):
    # The artifact of test_v41_artifacts_keep_their_contract, with a receipt that no reader of the GLM-5.3-Flash
    # producer contract would accept in its cell folder.
    identity = ("c" * 64, "full", "hbm_tp_sharded", "text")
    cell = replace(_cell(phase="prefill", strategy="pure_tp"), execution_identity=identity, input_text_sha256="a" * 64)
    payload = _native_payload(phase="prefill", rank=0, dp=1)
    payload.update(
        execution_identity=dict(zip(EXECUTION_COLUMNS, identity, strict=True)),
        execution_mode="eager",
        input_provenance={
            "source": "tokenizer_text",
            "text_sha256": "a" * 64,
            "token_ids_sha256": "b" * 64,
            "tokenizer_revision": "pinned",
            "token_count": 100,
            "unique_token_count": 20,
        },
    )
    (_pod(tmp_path, cell) / "benchmark.json").write_text(json.dumps(payload))
    (tmp_path / "producer-receipt.json").write_text("[]")
    with pytest.raises(ValueError, match="V4.1 native result lacks token-stream manifest"):
        _validate(tmp_path, cell)


def test_no_receipt_is_written_for_a_cell_without_the_producer_contract(tmp_path):
    written = native_artifact.write_producer_receipt(
        _cell(phase="prefill"), tmp_path, plan_sha256=PLAN_SHA256, attempt_id=ATTEMPT_ID
    )
    assert written is None
    assert not (tmp_path / "producer-receipt.json").exists()


def test_campaign_with_receipts_is_read_after_the_producer_files_change(tmp_path, monkeypatch):
    shape = _glm_producer_shape(tmp_path)
    cell = glm_cell("prefill")
    payload = glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED])
    shape("prefill", payload)
    write_glm_rank(_pod(tmp_path / "prefill", cell), payload)
    receipt = native_artifact.write_producer_receipt(
        cell, tmp_path / "prefill", plan_sha256=PLAN_SHA256, attempt_id=ATTEMPT_ID
    )
    assert receipt == tmp_path / "prefill" / "producer-receipt.json"
    expected = {
        "attempt_id": ATTEMPT_ID,
        "cell_id": cell.cell_id,
        "plan_sha256": PLAN_SHA256,
        "producer": {
            "overlay_sha256": hashlib.sha256(
                (PRODUCER_DIR / "glm53flash_prefix_scheduler.py").read_bytes()
            ).hexdigest(),
            "runtime_source_manifest_sha256": hashlib.sha256(
                (PRODUCER_DIR / "runtime-source-sha256.json").read_bytes()
            ).hexdigest(),
        },
        "schema_name": "aic_fpm_producer_receipt",
        "schema_version": 1,
    }
    # The receipt is the JSON text with an indent of two, sorted keys and a final line break, and the write through a
    # temporary file leaves no other file in the cell folder.
    assert receipt.read_text() == json.dumps(expected, indent=2, sort_keys=True) + "\n"
    assert sorted(item.name for item in (tmp_path / "prefill").iterdir()) == ["producer-receipt.json", "raw"]

    # A later revision of the producer: one more line in the scheduler file of the reading checkout.
    later = tmp_path / "later"
    later.mkdir()
    for name in ("glm53flash_prefix_scheduler.py", "runtime-source-sha256.json"):
        shutil.copyfile(PRODUCER_DIR / name, later / name)
    with (later / "glm53flash_prefix_scheduler.py").open("ab") as scheduler:
        scheduler.write(b"\n# a later revision\n")
    monkeypatch.setattr(native_artifact, "_GLM_RUNTIME", later)
    native_artifact._glm_producer_record.cache_clear()
    try:
        assert len(_validate(tmp_path / "prefill", cell).points) == 2
        rows = database.aggregate_cell(_glm_plan(), cell, tmp_path / "prefill", expected_attempt_id=ATTEMPT_ID)
        assert len(rows) == 2
        receipt.unlink()
        with pytest.raises(ValueError, match=r"lacks valid producer\.overlay_sha256"):
            _validate(tmp_path / "prefill", cell)
    finally:
        native_artifact._glm_producer_record.cache_clear()


@pytest.mark.parametrize("legacy_plan", [False, True])
def test_receipted_glm_variance_is_required_before_and_after_overlay_upgrade(tmp_path, monkeypatch, legacy_plan):
    from .test_fpm_runner import _later_producer_revision

    cell = glm_cell("prefill")
    if legacy_plan:
        cell = replace(cell, glm_producer_digests=None)
    payload = glm_native_payload("prefill", points=[PREFILL_COLD])
    _glm_producer_shape(tmp_path)("prefill", payload)
    artifact = write_glm_rank(_pod(tmp_path, cell), payload)
    native_artifact.write_producer_receipt(cell, tmp_path, plan_sha256=PLAN_SHA256, attempt_id=ATTEMPT_ID)

    def drop_variance(record):
        for stage in record["repetitions"]:
            for fpm in stage["fpms"]:
                del fpm["scheduled_requests"]["var_prefill_length"]
        for row in (payload["results"][0], payload["iteration_groups"][0]["rank_results"][0]):
            retained = row["fpms"][0]
            for fpm in (retained, *retained["benchmark_measurement"]["raw_fpms"]):
                fpm["scheduled_requests"].pop("var_prefill_length", None)

    _check_altered_repetition(tmp_path, cell, payload, artifact, drop_variance, "var_prefill_length")
    try:
        _later_producer_revision(tmp_path, monkeypatch)
        with pytest.raises(ValueError, match="var_prefill_length"):
            database.aggregate_cell(_glm_plan(), cell, tmp_path, expected_attempt_id=ATTEMPT_ID)
    finally:
        native_artifact._glm_producer_record.cache_clear()


def test_glm_producer_vllm_must_be_the_collection_runtime(tmp_path):
    # The producer and the record are those of vLLM 0.33.0, and the Collector provenance binds the launch to 0.33.1.
    cell = glm_cell("prefill")
    write_glm_rank(
        _pod(tmp_path, cell, backend_version="0.33.1"),
        glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED]),
    )
    with pytest.raises(
        ValueError,
        match=r"^native GLM-5\.3-Flash producer\.vllm_package_version differs from the Collector provenance runtime: "
        r"expected '0\.33\.1', found '0\.33\.0': .+benchmark\.json$",
    ):
        _validate(tmp_path, cell)


def test_glm_collection_carries_the_contract_of_its_cell(tmp_path):
    cell = glm_cell("prefill")
    write_glm_rank(_pod(tmp_path, cell), glm_native_payload("prefill", points=[PREFILL_COLD, PREFILL_CACHED]))
    assert _validate(tmp_path, cell).execution_mode == "native_graph_policy"
