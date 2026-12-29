#!/usr/bin/env bash
set -euo pipefail

# Exercise the workflow's pytest commands with a failing timing assertion.
workflow="$(dirname "$0")/../../.github/workflows/ci.yml"
commands=$(awk '
  /- name: Measure solver scaling/ { found = 1; next }
  found && /working-directory:/ { exit }
  found && /^          / { print }
' "$workflow")

python() {
  echo "$*"
  [[ "$*" != *"-m solver_timing" ]]
}

if output=$(bash -e -c "$(declare -f python)
$commands"); then
  echo "Timing failure did not fail the step" >&2
  exit 1
fi
grep -Fq -- '-m not solver_timing' <<< "$output"
