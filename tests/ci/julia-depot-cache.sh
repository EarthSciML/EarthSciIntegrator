#!/usr/bin/env bash
set -euo pipefail

script="$(dirname "$0")/../../tools/julia-depot-cache.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
depot="$tmp/depot"
compiled="$depot/compiled/v1.10"
cache="$compiled/Dependency/variant.ji"

check_save() {
  bash "$script" snapshot "$depot" > "$tmp/after"
  result=$(bash "$script" should-save "$tmp/before" "$tmp/after" projects-123-1 projects-)
  if [[ "$result" != "$1" ]]; then
    echo "$2 (expected '$1', got '$result')" >&2
    exit 1
  fi
  mv "$tmp/after" "$tmp/before"
}

bash "$script" snapshot "$depot" > "$tmp/before"
mkdir -p "$compiled/Dependency" "$compiled/EarthSciIntegrator" "$depot/packages/Dependency/old" "$depot/artifacts/old"
touch -t 200001010000 "$cache"
check_save save=true 'cold depot'

touch "$cache" "$compiled/EarthSciIntegrator/local.ji"
check_save '' 'warm depot with a reused dependency and a new local cache'

touch "$compiled/Dependency/replacement.ji"
mv "$compiled/Dependency/replacement.ji" "$cache"
check_save save=true 'recompiled dependency at the same path'

mkdir "$depot/packages/Dependency/new"
check_save save=true 'new installed package'
mkdir "$depot/artifacts/new"
check_save save=true 'new installed artifact'

export RUNNER_OS=Linux RUNNER_ARCH=X64 JULIA_VERSION=1.10.12 PROJECTS=projects
export GITHUB_RUN_ID=123 GITHUB_RUN_ATTEMPT=1 GITHUB_REPOSITORY=owner/repo
export GITHUB_REF=refs/heads/main GITHUB_EVENT_NAME=push
export GITHUB_WORKFLOW_REF="$GITHUB_REPOSITORY/.github/workflows/ci.yml@$GITHUB_REF"

prefix=integrator-julia-v4-Linux-X64-1.10.12
native=integrator-julia-v3-Linux-X64-1.10.12
legacy=integrator-julia-v2-Linux-X64-1.10.12-projects
december="$prefix-2026-12"
january="$prefix-2027-01"

for month in 2026-12 2027-01; do
  expected=$(printf 'key=%s-%s-projects-123-1\nproject-prefix=%s-%s-projects-\nwrite=true\nrestore-keys<<EOF\n%s-%s-\n%s-%s-\n%s-%s-\nEOF\n' \
    "$prefix" "$month" "$prefix" "$month" "$prefix" "$month" "$native" "$month" "$legacy" "$month")
  test "$(bash "$script" key "$month")" = "$expected"
done
edited=$(PROJECTS=edited bash "$script" key 2027-01)
test "$edited" = "${expected//-projects-/-edited-}"
release=$(GITHUB_WORKFLOW_REF="$GITHUB_REPOSITORY/.github/workflows/release-register.yml@$GITHUB_REF" \
  bash "$script" key 2027-01)
manual=$(GITHUB_EVENT_NAME=workflow_dispatch bash "$script" key 2027-01)
pr=$(GITHUB_EVENT_NAME=pull_request bash "$script" key 2027-01)
header=$(printf 'key=%s-projects-123-1\nproject-prefix=%s-projects-\nrestore-keys<<EOF' "$january" "$january")
fallback=$(printf '%s-\n%s-2027-01-\n%s-2027-01-\n%s-\n%s-2026-12-\n%s-2026-12-\nEOF' \
  "$january" "$native" "$legacy" "$december" "$native" "$legacy")
test "$release" = "$header"$'\n'"$fallback"
test "$manual" = "$header"$'\n'"$fallback"
test "$pr" = "$header"$'\n'"$january-projects-"$'\n'"$fallback"

# A warm broad restore must seed the key that enables cached PR tests.
project_prefix=$(sed -n 's/^project-prefix=//p' <<< "$pr")
saved_key=$(sed -n 's/^key=//p' <<< "$expected")
broad_key="$january-122-1"
test "$(bash "$script" should-save "$tmp/before" "$tmp/before" "$broad_key" "$project_prefix")" = save=true
test -z "$(bash "$script" should-save "$tmp/before" "$tmp/before" "$saved_key" "$project_prefix")"
for matched_key in "$broad_key" "$december-projects-122-1" "$january-edited-122-1" ''; do
  test -z "$(GITHUB_EVENT_NAME=pull_request bash "$script" registry "$depot" cached "$matched_key" "$project_prefix")"
done

# Only the fresh PR job discards a matching depot's registry.
mkdir "$depot/registries"
test "$(bash "$script" registry "$depot" fresh "$saved_key" "$project_prefix")" = JULIA_CI_REGISTRY=fresh
test -d "$depot/registries"
test "$(GITHUB_EVENT_NAME=pull_request bash "$script" registry "$depot" cached "$saved_key" "$project_prefix")" = JULIA_CI_REGISTRY=cached
test -d "$depot/registries"
test "$(GITHUB_EVENT_NAME=pull_request bash "$script" registry "$depot" fresh "$saved_key" "$project_prefix")" = JULIA_CI_REGISTRY=fresh
test ! -e "$depot/registries"
test -f "$cache"
test -d "$depot/packages/Dependency/old"

# Keep the default CPU target only when reading a restored native depot.
for matched_key in "$native-2027-01-123-1" "$legacy-2026-12-123-1"; do
  result=$(bash "$script" prepare "$depot" '' "$matched_key")
  test -z "$result"
  test -f "$cache"

  result=$(bash "$script" prepare "$depot" true "$matched_key")
  test "$result" = 'JULIA_CPU_TARGET=generic'
  test ! -e "$depot/compiled"
  test -d "$depot/packages/Dependency/old"
  test -d "$depot/artifacts/old"
  mkdir -p "$(dirname "$cache")"
  touch "$cache"
done

for matched_key in "$january-projects-123-1" "$january-123-1" "$december-123-1" ''; do
  for write in '' true; do
    result=$(bash "$script" prepare "$depot" "$write" "$matched_key")
    test "$result" = 'JULIA_CPU_TARGET=generic'
    test -f "$cache"
  done
done

# Restored EarthSciAST images were built with the default workload.
awk '
  /^[[:space:]]*(\[|EOF)/ { earthsciast = /^[[:space:]]*\[EarthSciAST\][[:space:]]*$/ }
  earthsciast && /^[[:space:]]*precompile_workload[[:space:]]*=[[:space:]]*false([[:space:]#]|$)/ {
    print "Julia CI must keep the default EarthSciAST precompile workload" > "/dev/stderr"
    exit 1
  }
' "$(dirname "$0")/../../.github/workflows/ci.yml"
