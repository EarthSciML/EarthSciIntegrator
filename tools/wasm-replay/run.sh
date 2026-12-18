#!/usr/bin/env bash
# Builds the Rust runtime for WebAssembly (wasm32-unknown-unknown) and replays
# the runs of a plan under Node, timing each with Node's clock
# (tools/wasm-replay/replay.mjs). Run from anywhere:
#
#   tools/wasm-replay/run.sh <plan dir> <requests.jsonl> <out dir> [n] [options JSON]
#
# <requests.jsonl> holds one `run_plan --serve` request per line (D218);
# the first [n] are run. The states of each run go to <out dir> as
# `run_plan --serve` writes them, so they compare with a native replay's.
# Environment: CARGO (default `cargo`), CARGO_TARGET_DIR, CARGO_PROFILE
# (default `release`; `dev` for a quick unoptimized build), CARGO_FLAGS (extra
# arguments to `cargo build`, for example `--config <file>` to build with
# other EarthSciAST sources), NODE (default `node`), RUSTFLAGS (for example
# `-C target-feature=+simd128`).
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
target=${CARGO_TARGET_DIR:-$root/rust/target}
profile=${CARGO_PROFILE:-release}
out=$profile
[ "$profile" = dev ] && out=debug
# shellcheck disable=SC2086
${CARGO:-cargo} build --profile "$profile" --manifest-path "$root/rust/Cargo.toml" -p earthsci-integrator \
    --no-default-features --target wasm32-unknown-unknown --example wasm_replay ${CARGO_FLAGS:-}
exec "${NODE:-node}" "$root/tools/wasm-replay/replay.mjs" \
    "$target/wasm32-unknown-unknown/$out/examples/wasm_replay.wasm" "$@"
