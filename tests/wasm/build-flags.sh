#!/usr/bin/env bash
# Capture both ways the replay runner can pass flags to Cargo.
set -euo pipefail
runner=$(cd "$(dirname "$0")/../.." && pwd)/tools/wasm-replay/run.sh
capture_cargo() {
    printf '%s\n' "${RUSTFLAGS-unset}" "$@"
}
export -f capture_cargo
export CARGO=capture_cargo NODE=true CARGO_FLAGS='--config caller.toml'
unset WASM_SIMD RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

# Leave RUSTFLAGS unset so Cargo still reads the caller's target flags.
flags=$("$runner")
grep -Fx unset <<< "$flags"
grep -Fx caller.toml <<< "$flags"
grep -F 'target-feature=+simd128' <<< "$flags"

flags=$(WASM_SIMD=0 "$runner")
[[ $flags != *simd128* ]]

export RUSTFLAGS='-C opt-level=2'
flags=$("$runner")
grep -Fx -- "$RUSTFLAGS -C target-feature=+simd128" <<< "$flags"
flags=$(WASM_SIMD=0 "$runner")
grep -Fx -- "$RUSTFLAGS" <<< "$flags"
[[ $flags != *simd128* ]]
