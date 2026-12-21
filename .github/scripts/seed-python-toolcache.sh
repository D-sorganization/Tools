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
#   * validated before publication: an entry is copied into a staging
#     directory and only moved into place once its interpreter reports the
#     version its directory claims and carries a working pip -- the same
#     semantic check clean-python-toolcache.sh applies. The `<arch>.complete`
#     marker is created after the move, so a truncated, unreadable or
#     semantically broken source entry can never resolve as a usable
#     interpreter, and a stale marker is removed.
#   * observable: every outcome is annotated and counted, so a run that seeded
#     nothing is distinguishable from one that seeded the whole cache.
#
# Only the Python subtree is copied: this is a Python-only job, and copying the
# rest of the tool cache would widen the write surface for no benefit.
#
# Usage: seed-python-toolcache.sh <source-cache-root> <destination-cache-root>
set -euo pipefail

src_root="${1:-${RUNNER_TOOL_CACHE:-}}"
dst_root="${2:-}"

if [ -z "$src_root" ] || [ -z "$dst_root" ]; then
  echo "::error::seed-python-toolcache.sh needs a source and a destination cache root"
  exit 2
fi

src_python="$src_root/Python"
dst_python="$dst_root/Python"

if [ ! -d "$src_python" ]; then
  echo "seed-python-toolcache.sh: no Python cache at $src_python; source absent, skipped"
  exit 0
fi

seeded=0
skipped=0

# Succeeds only when the interpreter in $1 reports version $2 and has a working
# pip. Prints the reason on failure.
valid_interpreter() {
  local arch_dir="$1"
  local expected="$2"
  local py_bin python_version pip_version

  py_bin="$arch_dir/bin/python"
  if [ ! -x "$py_bin" ]; then
    py_bin="$arch_dir/bin/python3"
  fi
  if [ ! -x "$py_bin" ]; then
    echo "no executable interpreter under $arch_dir"
    return 1
  fi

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
}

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
    if ! cp -a "$arch_dir/." "$staging/"; then
      rm -rf "$staging" "$published_dir" "$published_marker"
      echo "::warning::Python $version $arch: copy from $arch_dir failed; entry not published"
      skipped=$((skipped + 1))
      continue
    fi

    detail=""
    if ! detail="$(valid_interpreter "$staging" "$version")"; then
      rm -rf "$staging" "$published_dir" "$published_marker"
      echo "::warning::Python $version $arch: ${detail:-semantic check failed}; entry not published"
      skipped=$((skipped + 1))
      continue
    fi

    mkdir -p "$dst_python/$version"
    rm -rf "$published_dir" "$published_marker"
    mv "$staging" "$published_dir"
    touch "$published_marker"
    seeded=$((seeded + 1))
  done
done

echo "seed-python-toolcache.sh: seeded $seeded, skipped $skipped ($src_python -> $dst_python)"