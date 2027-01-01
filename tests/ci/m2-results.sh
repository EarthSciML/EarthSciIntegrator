#!/usr/bin/env bash
set -euo pipefail

# Julia's M1 files can keep its artifact present even if an M2 result is missing.
workflow="$(dirname "$0")/../../.github/workflows/ci.yml"
grep -Fq -- '--cases tests/conformance/m2/cases.json --require-both' "$workflow"
