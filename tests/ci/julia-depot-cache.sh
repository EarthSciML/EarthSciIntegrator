#!/usr/bin/env bash
set -euo pipefail

script="$(dirname "$0")/../../tools/julia-depot-cache.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
depot="$tmp/depot"
compiled="$depot/compiled/v1.10"
cache="$compiled/Dependency/variant.ji"

check_change() {
  bash "$script" snapshot "$depot" > "$tmp/after"
  result=$(bash "$script" changed "$tmp/before" "$tmp/after")
  if [[ "$result" != "$1" ]]; then
    echo "$2 (expected '$1', got '$result')" >&2
    exit 1
  fi
  mv "$tmp/after" "$tmp/before"
}

bash "$script" snapshot "$depot" > "$tmp/before"
mkdir -p "$compiled/Dependency" "$compiled/EarthSciIntegrator" "$depot/packages/Dependency/old" "$depot/artifacts/old"
touch -t 200001010000 "$cache"
check_change changed=true 'cold depot'

touch "$cache" "$compiled/EarthSciIntegrator/local.ji"
check_change '' 'warm depot with a reused dependency and a new local cache'

touch "$compiled/Dependency/replacement.ji"
mv "$compiled/Dependency/replacement.ji" "$cache"
check_change changed=true 'recompiled dependency at the same path'

mkdir "$depot/packages/Dependency/new"
check_change changed=true 'new installed package'
mkdir "$depot/artifacts/new"
check_change changed=true 'new installed artifact'

export RUNNER_OS=Linux RUNNER_ARCH=X64 JULIA_VERSION=1.10.12 PROJECTS=projects
export GITHUB_RUN_ID=123 GITHUB_RUN_ATTEMPT=1 GITHUB_REPOSITORY=owner/repo
export GITHUB_REF=refs/heads/main GITHUB_EVENT_NAME=push
export GITHUB_WORKFLOW_REF="$GITHUB_REPOSITORY/.github/workflows/ci.yml@$GITHUB_REF"

prefix=integrator-julia-v2-Linux-X64-1.10.12-projects
december=$(printf 'prefix=%s-2026-12\nkey=%s-2026-12-123-1\n' "$prefix" "$prefix")
january=$(printf 'prefix=%s-2027-01\nkey=%s-2027-01-123-1\n' "$prefix" "$prefix")

test "$(bash "$script" key 2026-12)" = "$december"$'\nwrite=true'
test "$(bash "$script" key 2027-01)" = "$january"$'\nwrite=true'
release=$(GITHUB_WORKFLOW_REF="$GITHUB_REPOSITORY/.github/workflows/release-register.yml@$GITHUB_REF" \
  bash "$script" key 2026-12)
manual=$(GITHUB_EVENT_NAME=workflow_dispatch bash "$script" key 2026-12)
test "$release" = "$december"
test "$manual" = "$december"
