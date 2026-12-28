#!/usr/bin/env bash
# CI (Linux): plans with grouped subcycles run under WebAssembly (Node) as
# natively (D248). `lockstep_boxes` is a grouped subcycle whose groups run in
# lock-step batches (D232); `toy_subcycle_groups` (the planner fixture's
# `limits` case) one whose groups run alone. The `group_limits` case of
# `toy_scaled_decay` names a model value as its leaf's absolute tolerance.
# `lifted_steps` is a lifted plan
# whose cells take other parameters at each macro step (D306). Each plan is run
# under WebAssembly by tools/wasm-replay/run.sh, with the requests of
# tests/wasm/<case>/requests.jsonl, and natively by
# `run_plan --serve --threads 1` with the same requests twice: with the C
# library's math functions, and with those WebAssembly links, Rust's port of
# musl's (tools/wasm-replay/rustlibm, preloaded). The WebAssembly run must
# start no thread and write the states of the second native run, byte for
# byte; how far the first is from it is printed.
#
#   tests/wasm/check.sh <work dir>
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mkdir -p "$1" && cd "$1" && pwd)
bash "$root/tests/wasm/build-flags.sh"
cargo=${CARGO:-cargo}
target=${CARGO_TARGET_DIR:-$root/rust/target}
# Unoptimized by default: the plans are small, and CI has built the native
# programs so already. CARGO_PROFILE=release for optimized builds.
export CARGO_PROFILE=${CARGO_PROFILE:-dev}
out=$CARGO_PROFILE
[ "$CARGO_PROFILE" = dev ] && out=debug
# Extra arguments to cargo build (default --locked).
flags=${CARGO_FLAGS---locked}
# Build the native examples together so their shared dependencies only
# need the feature set used by run_plan.
# shellcheck disable=SC2086
$cargo build --profile "$CARGO_PROFILE" --manifest-path "$root/rust/Cargo.toml" $flags \
    -p earthsci-integrator-planner -p earthsci-integrator --example plan_one --example run_plan
$cargo build --release --locked --manifest-path "$root/tools/wasm-replay/rustlibm/Cargo.toml" \
    --target-dir "$target/rustlibm"
rustlibm=$target/rustlibm/release/librustlibm.so
run_plan=$target/$out/examples/run_plan
check() {
    local case=$1 plan=$2 requests=$3 array_parameter=$4
    mkdir -p "$work/$case/native" "$work/$case/native-rustlibm" "$work/$case/wasm"
    (cd "$work/$case/native" &&
        "$run_plan" --threads 1 --serve --array-parameters "$array_parameter" "$plan" \
            < "$requests" > answers.txt)
    (cd "$work/$case/native-rustlibm" &&
        LD_PRELOAD=$rustlibm "$run_plan" --threads 1 --serve --array-parameters "$array_parameter" "$plan" \
            < "$requests" > answers.txt)
    for d in native native-rustlibm; do
        if grep -v '"ok":true' "$work/$case/$d/answers.txt"; then
            echo "$case: a native run failed" >&2
            exit 1
        fi
    done
    CARGO_FLAGS="$flags" "$root/tools/wasm-replay/run.sh" "$plan" "$requests" "$work/$case/wasm" \
        "" "{\"array_parameters\":[\"$array_parameter\"]}"
    grep -q '"threads_started": 0' "$work/$case/wasm/times.json"
    for f in "$work/$case/native-rustlibm"/out_*.json; do
        cmp "$f" "$work/$case/wasm/$(basename "$f")"
    done
    echo "$case: the WebAssembly runs equal the native ones with Rust's libm, bit for bit"
    echo "$case: the native runs with the C library's math functions, against them:"
    "${NODE:-node}" "$root/tests/wasm/difference.mjs" "$work/$case/native" "$work/$case/wasm"
}
lockstep_plan=$work/lockstep_boxes/plan
"$target/$out/examples/plan_one" "$root/tests/wasm/lockstep_boxes/run.json" "$lockstep_plan"
# Replay must leave unrelated files alone. A dangling link in saved results
# catches an attempt to read those files without needing a large fixture.
mkdir -p "$lockstep_plan/saved-results"
ln -sfn missing.json "$lockstep_plan/saved-results/state.json"
check lockstep_boxes "$lockstep_plan" "$root/tests/wasm/lockstep_boxes/requests.jsonl" Box.r
check toy_subcycle_groups "$root/tests/conformance/plans/fixtures/toy_subcycle_groups/limits.golden" \
    "$root/tests/wasm/toy_subcycle_groups/requests.jsonl" Box.s
check toy_scaled_decay "$root/tests/conformance/plans/fixtures/toy_scaled_decay/group_limits.golden" \
    "$root/tests/wasm/toy_scaled_decay/requests.jsonl" Box.m
"$target/$out/examples/plan_one" "$root/tests/wasm/lifted_steps/run.json" "$work/lifted_steps/plan"
check lifted_steps "$work/lifted_steps/plan" "$root/tests/wasm/lifted_steps/requests.jsonl" Column.profile

check_collision() {
    local name=$1
    shift
    printf '%s\n' "$@" > "$work/collision.jsonl"
    if "${NODE:-node}" "$root/tools/wasm-replay/replay.mjs" \
        "$target/wasm32-unknown-unknown/$out/examples/wasm_replay.wasm" \
        "$lockstep_plan" "$work/collision.jsonl" "$work/collision" > "$work/collision.log" 2>&1; then
        echo "replay accepted colliding output name $name" >&2
        exit 1
    fi
    if ! grep -F "output name \"$name\" is already used or reserved" "$work/collision.log"; then
        cat "$work/collision.log" >&2
        exit 1
    fi
    test ! -e "$work/collision"
}
check_collision state.json '{"json":"step-200/state.json"}' '{"json":"step-201/state.json"}'
check_collision times.json '{"json":"step-200/times.json"}'
check_collision Times.json '{"json":"step-200/Times.json"}'
check_collision out_1.json '{"json":"out_1.json"}' '{}'
