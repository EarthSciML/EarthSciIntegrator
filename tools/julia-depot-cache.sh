#!/usr/bin/env bash
set -euo pipefail

snapshot() {
  if [[ ! -d "$1" ]]; then
    return
  fi
  cd "$1"

  if [[ -d compiled ]]; then
    # Julia touches reused .ji files and publishes new files by renaming them
    # into place. Keep the inode to detect replacements at the same path.
    # EarthSciIntegrator itself is recompiled as the checkout changes.
    find compiled -maxdepth 3 -path 'compiled/*/EarthSciIntegrator' -prune -o \
      -type f \( -name '*.ji' -o -name '*.so' \) -printf '%p %i %s\n'
  fi
  if [[ -d packages ]]; then
    find packages -mindepth 2 -maxdepth 2 -type d -print
  fi
  if [[ -d artifacts ]]; then
    find artifacts -mindepth 1 -maxdepth 1 -type d -print
  fi
}

matches_project() {
  [[ "$1" == "$2"* ]]
}

case "$1" in
  key)
    # An unpinned registry can resolve new versions on each run. Within a
    # month, restore the newest saved depot and give each save its own key.
    # A fresh prefix each UTC month drops superseded package and artifact
    # trees from subsequent archives.
    platform="$RUNNER_OS-$RUNNER_ARCH-$JULIA_VERSION"
    # Pkg resolves the current projects and Julia validates each package
    # image, so a project edit can reuse the same month's depot.
    base="integrator-julia-v4-$platform"
    native="integrator-julia-v3-$platform"
    legacy="integrator-julia-v2-$platform-$PROJECTS"
    prefix="$base-$2"
    # A project-specific suffix identifies depots whose registry has already
    # resolved both projects successfully. The broader restore prefix still
    # lets dependency edits reuse compatible images.
    project_prefix="$prefix-$PROJECTS-"
    printf 'key=%s%s-%s\nproject-prefix=%s\n' "$project_prefix" "$GITHUB_RUN_ID" "$GITHUB_RUN_ATTEMPT" "$project_prefix"
    # Bootstrap the portable depot with sources and artifacts from older keys.
    restore_keys="$prefix-"$'\n'"$native-$2-"$'\n'"$legacy-$2-"

    # A reusable workflow inherits the caller's workflow ref and push event.
    if [[ "$GITHUB_EVENT_NAME" == push && "$GITHUB_REF" == refs/heads/main &&
          "$GITHUB_WORKFLOW_REF" == "$GITHUB_REPOSITORY/.github/workflows/ci.yml@refs/heads/main" ]]; then
      echo 'write=true'
    else
      # Restore-only jobs can reuse last month's depot while main seeds a
      # fresh one. Keep the writer scoped to the current month for pruning.
      previous_month=$(date -u -d "$2-01 -1 month" +%Y-%m)
      restore_keys+=$'\n'"$base-$previous_month-"$'\n'"$native-$previous_month-"$'\n'"$legacy-$previous_month-"
      if [[ "$GITHUB_EVENT_NAME" == pull_request ]]; then
        restore_keys="$project_prefix"$'\n'"$restore_keys"
      fi
    fi
    printf 'restore-keys<<EOF\n%s\nEOF\n' "$restore_keys"
    ;;
  prepare)
    depot="$2"
    write="$3"
    matched_key="$4"
    if [[ "$matched_key" == integrator-julia-v[23]-* ]]; then
      # Restore-only jobs can reuse native images on a compatible CPU.
      if [[ "$write" != true ]]; then
        exit 0
      fi
      # Writers keep the restored sources and artifacts and rebuild the images.
      rm -rf -- "$depot/compiled"
    fi
    echo 'JULIA_CPU_TARGET=generic'
    ;;
  snapshot)
    snapshot "$2" | LC_ALL=C sort
    ;;
  registry)
    if [[ "$3" == fresh && "$GITHUB_EVENT_NAME" == pull_request ]]; then
      # Force a registry download while keeping restored packages and images.
      rm -rf -- "$2/registries"
    fi
    # A cached-registry job has no work when the matching depot is missing.
    if [[ "$3" == fresh ]] || matches_project "$4" "$5"; then
      printf 'JULIA_CI_REGISTRY=%s\n' "$3"
    fi
    ;;
  should-save)
    additions=$(LC_ALL=C comm -13 "$2" "$3")
    # Seed a project-specific cache even when a broad restore was fully warm.
    if [[ -n "$additions" ]] || ! matches_project "$4" "$5"; then
      echo 'save=true'
    fi
    ;;
  *)
    echo "Usage: $0 {key MONTH|prepare DEPOT WRITE MATCHED_KEY|snapshot DEPOT|registry DEPOT MODE MATCHED_KEY PROJECT_PREFIX|should-save BEFORE AFTER MATCHED_KEY PROJECT_PREFIX}" >&2
    exit 2
    ;;
esac
