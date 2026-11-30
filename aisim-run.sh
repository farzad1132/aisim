#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run `aisim predict` with every output file in a fresh, dated results folder.
#
# Usage:
#   ./aisim-run.sh [-m "comment"] [--sweep SWEEP.yaml] [predict] <aisim predict args...>
#
# Example:
#   ./aisim-run.sh -m "npc trace baseline" --stack engine --config prediction.yaml
#   -> results/26-11-24-14:05:37_npc-trace-baseline/{prediction.json,...,console.log}
#
# The folder name is yy-mm-dd-hh:mm:ss, plus "_<comment>" when -m is given.
# Characters outside [A-Za-z0-9._-] in the comment become "-".
# console.log holds the command line and everything aisim printed.
# Do not pass --output-dir: the wrapper sets it.
#
# Concurrency sweep:
#   ./aisim-run.sh -m "baseline sweep" --sweep sweep.yaml --stack engine
#
# sweep.yaml names one prediction config and the concurrencies to run:
#   prediction: prediction.baseline.yaml   # relative to the sweep file's folder
#   concurrency: [20, 40, 60]
#
# Each point runs `aisim predict --config <prediction>` with
# --set 'traffic.load={type: concurrency, concurrency: N}', which replaces the
# whole traffic.load mapping, so any base load type works. Results:
#   results/<date>_<comment>/{sweep.yaml, prediction.yaml, c20/, c40/, c60/}
# Each cN/ holds that point's prediction output and console.log. The sweep
# stops at the first failed point. With --sweep, do not pass --config or
# --set traffic.load...: the sweep sets them.

set -euo pipefail

REPO_ROOT="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
RESULTS_DIR="$REPO_ROOT/results"

die() {
    echo "aisim-run: $*" >&2
    exit 1
}

# Leading "-m comment", "--sweep file" and "predict" are accepted in any order.
comment=""
sweep=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -m)
            [[ $# -ge 2 ]] || die "-m needs a comment"
            comment="$(printf '%s' "$2" | tr -c 'A-Za-z0-9._-' '-')"
            shift 2
            ;;
        --sweep)
            [[ $# -ge 2 ]] || die "--sweep needs a sweep config file"
            sweep="$2"
            shift 2
            ;;
        predict) shift ;;
        *) break ;;
    esac
done

# Friendly early errors for the obvious forms. Correctness does not rely on
# them: the sweep passes its --config and --set after these args, so
# argparse's last-value-wins rule and in-order --set overrides keep the
# sweep's values even for abbreviations (--conf, --se) or --set traffic=...
prev=""
for arg in "$@"; do
    [[ "$arg" == --output* ]] && die "do not pass $arg; the wrapper sets --output-dir"
    if [[ -n "$sweep" ]]; then
        [[ "$arg" == -c || "$arg" == --config || "$arg" == --config=* ]] &&
            die "do not pass $arg with --sweep; the sweep file names the prediction config"
        if [[ "$prev" == --set && "$arg" == traffic.load* ]] || [[ "$arg" == --set=traffic.load* ]]; then
            die "do not override traffic.load with --sweep; the sweep sets the concurrency"
        fi
    fi
    prev="$arg"
done

if [[ -x "$REPO_ROOT/python/aisim/.venv/bin/aisim" ]]; then
    AISIM="$REPO_ROOT/python/aisim/.venv/bin/aisim"
    PYTHON="$REPO_ROOT/python/aisim/.venv/bin/python"
elif command -v aisim >/dev/null 2>&1; then
    AISIM="aisim"
    PYTHON="python3"
else
    die "aisim not found on PATH or in python/aisim/.venv"
fi

# Validate the sweep file before creating any folder. The parser prints the
# absolute prediction path, then one concurrency per line.
points=()
if [[ -n "$sweep" ]]; then
    [[ -f "$sweep" ]] || die "sweep file not found: $sweep"
    "$PYTHON" -c 'import yaml' 2>/dev/null ||
        die "--sweep needs PyYAML in $PYTHON (or use python/aisim/.venv)"
    parsed="$("$PYTHON" - "$sweep" <<'EOF'
import os, sys, yaml

path = sys.argv[1]
def fail(msg):
    sys.exit(f"aisim-run: {path}: {msg}")

try:
    with open(path) as f:
        cfg = yaml.safe_load(f)
except yaml.YAMLError as e:
    fail(f"invalid YAML: {e}")
if not isinstance(cfg, dict) or set(cfg) != {"prediction", "concurrency"}:
    fail("must have exactly the keys 'prediction' and 'concurrency'")
pred = cfg["prediction"]
if not isinstance(pred, str) or not pred:
    fail("'prediction' must be a file path")
pred = os.path.join(os.path.dirname(os.path.abspath(path)), pred)
if not os.path.isfile(pred):
    fail(f"prediction config not found: {pred}")
conc = cfg["concurrency"]
if not isinstance(conc, list) or not conc:
    fail("'concurrency' must be a non-empty list")
for c in conc:
    if isinstance(c, bool) or not isinstance(c, int) or c < 1:
        fail(f"concurrency {c!r} is not a positive integer")
if len(set(conc)) != len(conc):
    fail("'concurrency' has duplicate values")
print(os.path.abspath(pred))
for c in conc:
    print(c)
EOF
)" || exit 1
    readarray -t points <<<"$parsed"
    prediction="${points[0]}"
    points=("${points[@]:1}")
fi

RUN_DIR="$RESULTS_DIR/$(date +%y-%m-%d-%H:%M:%S)${comment:+_$comment}"
mkdir -p "$RESULTS_DIR"
# mkdir without -p reserves the name atomically; aisim accepts an empty folder.
mkdir "$RUN_DIR" 2>/dev/null ||
    die "cannot create $RUN_DIR (already exists?); wait a second or use a different -m comment"

# aisim refuses a folder holding files it did not write, so each run logs
# beside its folder and the log moves in afterwards, including after Ctrl-C
# or a failed run.
LOG=""
LOG_DEST=""
# Clear LOG before moving so a Ctrl-C mid-move cannot make finish retry.
move_log() {
    [[ -n "$LOG" ]] || return 0
    local src="$LOG"
    LOG=""
    chmod 644 "$src" && mv "$src" "$LOG_DEST"
}
finish() {
    move_log || echo "aisim-run: could not move console.log to $LOG_DEST" >&2
    echo "aisim-run: results in $RUN_DIR" >&2
}
trap finish EXIT

# run_point OUT_DIR ARGS...: run `aisim predict ARGS --output-dir OUT_DIR`
# with console.log in OUT_DIR; returns aisim's exit status. Callers use
# `run_point ... || status=$?`, which disables set -e inside, so every
# step checks its own failure.
run_point() {
    local out="$1"
    shift
    LOG_DEST="$out/console.log"
    LOG="$(mktemp "$RESULTS_DIR/.console-XXXXXX.log")" || return 1
    local cmd=("$AISIM" predict "$@" --output-dir "$out")
    { printf '#'; printf ' %q' "${cmd[@]}"; echo; } >"$LOG" || return 1

    # tee ignores Ctrl-C so aisim's cancellation output still reaches the log.
    set +e
    PYTHONUNBUFFERED=1 "${cmd[@]}" 2>&1 | (trap '' INT; exec tee -a "$LOG")
    local status=${PIPESTATUS[0]}
    set -e
    move_log || return 1
    return "$status"
}

if [[ -z "$sweep" ]]; then
    status=0
    run_point "$RUN_DIR" "$@" || status=$?
    exit "$status"
fi

cp "$sweep" "$RUN_DIR/sweep.yaml"
cp "$prediction" "$RUN_DIR/prediction.yaml"
for c in "${points[@]}"; do
    echo "aisim-run: concurrency $c" >&2
    mkdir "$RUN_DIR/c$c"
    status=0
    run_point "$RUN_DIR/c$c" "$@" --config "$prediction" \
        --set "traffic.load={type: concurrency, concurrency: $c}" || status=$?
    if [[ "$status" -ne 0 ]]; then
        echo "aisim-run: concurrency $c failed (exit $status); sweep stopped" >&2
        exit "$status"
    fi
done
