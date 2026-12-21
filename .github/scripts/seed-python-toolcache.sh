#!/usr/bin/env bash
# Seed a job-local Python tool cache from the persistent runner cache (#6476).
#
# Container jobs cannot see the runner's own tool cache, so they redirect
# RUNNER_TOOL_CACHE to a job-local tree. This script builds that tree:
#
#   * content-private: a real copy (`cp -a`, never `cp -al`), so a write under
#     the redirected RUNNER_TOOL_CACHE cannot reach the shared runner cache.
#     A hard-link clone would share file content and defeat the isolation the
#     step exists for.
#   * contained: `cp -a` preserves symlinks, so every entry of the seeded tree
#     is resolved and any link that leaves the cache root is rejected. A link
#     back into the shared cache would otherwise re-point the job at exactly
#     the tree it is supposed to be isolated from.
#   * self-contained: console scripts copied from the entry have their
#     absolute-path shebangs re-pointed at the published tree, so ``pip`` and
#     friends run the job-local interpreter instead of writing through to the
#     shared cache they were installed into.
#   * validated before publication: an entry is copied into a staging
#     directory and only moved into place once its interpreter reports the
#     version its directory claims, carries a working pip -- the same semantic
#     check clean-python-toolcache.sh applies -- and is the interpreter its
#     resolved path names. The `<arch>.complete` marker is created after the
#     move, so a truncated, unreadable or semantically broken source entry can
#     never resolve as a usable interpreter, and a stale marker is removed.
#   * fail-closed: a missing source cache, a seed that published nothing, or a
#     requested Python that was not seeded exits non-zero with a fixed
#     diagnostic, so setup-python cannot silently fall back to a fresh install.
#   * source-immutable: the source entry is digested before the copy and again
#     after validation; a mismatch aborts instead of publishing a torn entry.
#   * observable: every outcome is annotated and counted, so a run that seeded
#     nothing is distinguishable from one that seeded the whole cache.
#
# Only the Python subtree is copied: this is a Python-only job, and copying the
# rest of the tool cache would widen the write surface for no benefit.
#
# Usage: seed-python-toolcache.sh <source-cache-root> <destination-cache-root> \
#          [requested-python]
#
# `requested-python` is the pin setup-python will install (e.g. 3.12); when it
# is given, the seed fails unless an entry for it was published.
set -euo pipefail

readonly EXIT_USAGE=2
readonly EXIT_SOURCE_MISSING=3
readonly EXIT_SEED_UNUSABLE=4
readonly EXIT_SEED_UNSAFE=5
readonly EXIT_SOURCE_MUTATED=6

src_root="${1:-${RUNNER_TOOL_CACHE:-}}"
dst_root="${2:-}"
requested="${3:-}"

if [ -z "$src_root" ] || [ -z "$dst_root" ]; then
  echo "::error::seed-python-toolcache.sh needs a source and a destination cache root"
  exit "$EXIT_USAGE"
fi

src_python="$src_root/Python"
dst_python="$dst_root/Python"

if [ ! -d "$src_python" ]; then
  echo "::error::seed-python-toolcache.sh: no Python cache at $src_python; refusing to continue"
  exit "$EXIT_SOURCE_MISSING"
fi

# Print the physical path of a directory.
physical_dir() {
  (cd "$1" && pwd -P)
}

# Content digest of a tree's regular files; sorted paths make it stable.
tree_digest() {
  local root="$1"
  (
    cd "$root" || exit 1
    find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum | sha256sum
  ) | cut -d' ' -f1
}

# Succeeds only when every symlink under $1 resolves inside $1. Prints the
# offending link on failure.
check_containment() {
  local root="$1"
  local root_real link resolved

  root_real="$(physical_dir "$root")" || return 1
  while IFS= read -r -d '' link; do
    resolved="$(realpath -m -- "$link")"
    case "$resolved" in
      "$root_real" | "$root_real"/*) ;;
      *)
        echo "symlink $link resolves outside the cache root (-> $resolved)"
        return 1
        ;;
    esac
  done < <(find "$root" -type l -print0)
}

# Re-points absolute console-script shebangs that name the source entry at the
# published path. Scripts record an interpreter path at install time, so a
# copied ``bin/pip`` would otherwise exec the interpreter back in the shared
# cache: the job installs packages there while it reads its own (stale) tree,
# which is both a write through the isolation boundary and a false miss on
# every package the job just "installed" (canary run 50813371189). Staging is
# moved to the published path before any consumer runs, so rewriting to that
# final path now is correct. PATH-resolved shebangs (``#!/usr/bin/env``) are
# left alone; setup-python puts the published bin/ first on PATH.
relocate_shebangs() {
  local staging="$1" src_arch="$2" dst_arch="$3" script first_line

  [ -d "$staging/bin" ] || return 0
  while IFS= read -r -d '' script; do
    first_line="$(head -n 1 "$script")"
    case "$first_line" in
      "#!$src_arch/"*)
        sed -i "1s|^#!$src_arch/|#!$dst_arch/|" "$script"
        ;;
    esac
  done < <(find "$staging/bin" -maxdepth 1 -type f -print0)
}

# Succeeds only when the interpreter in $1 reports version $2, carries a
# working pip, and is the interpreter at its resolved path. Prints the reason
# on failure.
valid_interpreter() {
  local arch_dir="$1"
  local expected="$2"
  local arch_real py_bin python_version pip_version interp_real exec_real

  arch_real="$(physical_dir "$arch_dir")" || return 1
  py_bin="$arch_dir/bin/python"
  if [ ! -x "$py_bin" ]; then
    py_bin="$arch_dir/bin/python3"
  fi
  if [ ! -x "$py_bin" ]; then
    echo "no executable interpreter under $arch_dir"
    return 1
  fi

  interp_real="$(realpath -- "$py_bin")"
  case "$interp_real" in
    "$arch_real" | "$arch_real"/*) ;;
    *)
      echo "interpreter $py_bin resolves outside the cache entry (-> $interp_real)"
      return 1
      ;;
  esac

  python_version="$(
    LD_LIBRARY_PATH="$arch_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      "$py_bin" -c 'import sys, zlib; print(".".join(str(part) for part in sys.version_info[:3]))' \
      2>&1
  )" || return 1
  if [ "$python_version" != "$expected" ]; then
    echo "interpreter reports $python_version, cache entry claims $expected"
    return 1
  fi

  pip_version="$(
    LD_LIBRARY_PATH="$arch_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      "$py_bin" -m pip --version 2>&1
  )" || return 1
  if [[ "$pip_version" != pip\ *" from "* ]]; then
    echo "pip is unusable: $pip_version"
    return 1
  fi

  exec_real="$(
    LD_LIBRARY_PATH="$arch_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      "$py_bin" -c 'import os, sys; print(os.path.realpath(sys.executable))' \
      2>&1
  )" || return 1
  if [ "$exec_real" != "$interp_real" ]; then
    echo "interpreter reports $exec_real, resolved path is $interp_real"
    return 1
  fi
}

seeded=0
skipped=0
seeded_versions=()

mkdir -p "$dst_root"

shopt -s nullglob
for version_dir in "$src_python"/[0-9]*.[0-9]*.[0-9]*; do
  [ -d "$version_dir" ] || continue
  version="${version_dir##*/}"

  for arch_dir in "$version_dir"/*; do
    [ -d "$arch_dir" ] || continue
    arch="${arch_dir##*/}"
    published_dir="$dst_python/$version/$arch"
    published_marker="$dst_python/$version/$arch.complete"

    staging="$(mktemp -d "$dst_root/.seed-$version-$arch-XXXXXX")"
    source_digest="$(tree_digest "$arch_dir")"
    if ! cp -a "$arch_dir/." "$staging/"; then
      rm -rf "$staging" "$published_dir" "$published_marker"
      echo "::warning::Python $version $arch: copy from $arch_dir failed; entry not published"
      skipped=$((skipped + 1))
      continue
    fi

    relocate_shebangs "$staging" "$arch_dir" "$published_dir"

    detail=""
    if ! detail="$(check_containment "$staging")"; then
      rm -rf "$staging" "$published_dir" "$published_marker"
      echo "::error::seed-python-toolcache.sh: Python $version $arch: seed contains a link escaping the cache root (${detail:-unresolved link}); refusing to continue"
      exit "$EXIT_SEED_UNSAFE"
    fi

    detail=""
    if ! detail="$(valid_interpreter "$staging" "$version")"; then
      rm -rf "$staging" "$published_dir" "$published_marker"
      echo "::warning::Python $version $arch: ${detail:-semantic check failed}; entry not published"
      skipped=$((skipped + 1))
      continue
    fi

    if [ "$source_digest" != "$(tree_digest "$arch_dir")" ]; then
      rm -rf "$staging" "$published_dir" "$published_marker"
      echo "::error::seed-python-toolcache.sh: Python $version $arch: source cache changed while seeding; refusing to continue"
      exit "$EXIT_SOURCE_MUTATED"
    fi

    mkdir -p "$dst_python/$version"
    rm -rf "$published_dir" "$published_marker"
    mv "$staging" "$published_dir"
    touch "$published_marker"
    seeded=$((seeded + 1))
    seeded_versions+=("$version")
  done
done

echo "seed-python-toolcache.sh: seeded $seeded, skipped $skipped ($src_python -> $dst_python)"

if [ "$seeded" -eq 0 ]; then
  echo "::error::seed-python-toolcache.sh: no usable Python entry seeded from $src_python"
  exit "$EXIT_SEED_UNUSABLE"
fi

if [ -n "$requested" ]; then
  requested_seeded=false
  for version in "${seeded_versions[@]}"; do
    case "$version" in
      "$requested" | "$requested".*) requested_seeded=true ;;
    esac
  done
  if [ "$requested_seeded" != true ]; then
    echo "::error::seed-python-toolcache.sh: requested Python $requested was not seeded from $src_python"
    exit "$EXIT_SEED_UNUSABLE"
  fi
fi
