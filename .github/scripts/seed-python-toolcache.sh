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
#   * validated before publication: only an entry whose source
#     `<arch>.complete` marker exists is taken; it is copied into a staging
#     directory and only moved into place once its interpreter reports the
#     version its directory claims, carries a working pip and ensurepip (so
#     `python -m venv` works) -- the pip half being the same semantic
#     check clean-python-toolcache.sh applies -- and is the interpreter its
#     resolved path names. The `<arch>.complete` marker is created after the
#     move, so a truncated, unreadable or semantically broken source entry can
#     never resolve as a usable interpreter, and a stale marker is removed.
#   * fail-closed: a missing source cache, a seed that published nothing, a
#     requested Python/architecture that was not seeded, or any traversal
#     error (permission denied, broken entry, unreadable directory) exits
#     non-zero with a fixed diagnostic, so setup-python cannot silently fall
#     back to a fresh install or resolve a different interpreter.
#   * source-immutable: the source entry is digested before the copy and again
#     after validation; a mismatch aborts instead of publishing a torn entry.
#   * non-destructive: the destination must be the job's own tree. A level that
#     is a symlink, is the source cache under another name, or sits inside it is
#     refused before anything is written. The only trees ever deleted are the
#     mktemp directories this run created: a copy already in the job tree is
#     set aside under `.superseded-*`, and a rejected entry only loses its marker.
#   * observable: every outcome is annotated and counted, so a run that seeded
#     nothing is distinguishable from one that seeded the whole cache.
#
# Only the Python subtree is copied: this is a Python-only job, and copying the
# rest of the tool cache would widen the write surface for no benefit.
#
# Usage: seed-python-toolcache.sh <source-cache-root> <destination-cache-root> \
#          [requested-python] [requested-architecture]
#
# `requested-python` is the pin setup-python will install (e.g. 3.12) and
# `requested-architecture` the tool-cache architecture name it will resolve
# (e.g. x64, arm64; a machine or runner name such as x86_64 or X64 is
# normalized). Version and architecture are matched together: an x64 entry
# cannot satisfy an arm64 request, nor a 3.13 entry a 3.11 one. When the
# architecture is omitted the host's is used, so the match is never
# version-only.
set -euo pipefail

readonly EXIT_USAGE=2
readonly EXIT_SOURCE_MISSING=3
readonly EXIT_SEED_UNUSABLE=4
readonly EXIT_SEED_UNSAFE=5
readonly EXIT_SOURCE_MUTATED=6
readonly EXIT_TRAVERSAL=7
readonly EXIT_DESTINATION_SHARED=8

src_root="${1:-${RUNNER_TOOL_CACHE:-}}"
dst_root="${2:-}"
# A trailing slash would make `[ -L ]` test the link's target, not the link.
while [[ "$dst_root" == ?*/ ]]; do dst_root="${dst_root%/}"; done
requested="${3:-}"
requested_arch="${4:-}"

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

# Map a machine, runner or tool-cache architecture name onto the directory
# name setup-python uses in the tool cache.
normalize_arch() {
  local arch
  arch="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "$arch" in
    x86_64 | amd64 | x64) echo x64 ;;
    aarch64 | arm64) echo arm64 ;;
    i386 | i486 | i586 | i686 | x86) echo x86 ;;
    armv7l | arm) echo arm ;;
    *) echo "$arch" ;;
  esac
}

# Version and architecture are matched together, so the architecture is never
# left out of the comparison: when the caller does not name one, the host's is
# the only architecture the interpreter could run as.
if [ -n "$requested_arch" ]; then
  requested_arch="$(normalize_arch "$requested_arch")"
else
  requested_arch="$(normalize_arch "$(uname -m)")"
fi

work_dir="$(mktemp -d "${TMPDIR:-/tmp}/seed-python-toolcache.XXXXXX")" || {
  echo "::error::seed-python-toolcache.sh: cannot create a work directory for traversal lists"
  exit "$EXIT_TRAVERSAL"
}
# Only trees made by mktemp in this run are ever deleted.
staging=""
trap 'rm -rf "$work_dir" ${staging:+"$staging"}' EXIT

# Print the physical path of a directory.
physical_dir() {
  (cd "$1" && pwd -P)
}

refuse_shared_destination() {
  echo "::error::seed-python-toolcache.sh: $1; refusing to touch a cache that may be shared"
  exit "$EXIT_DESTINATION_SHARED"
}

# Succeeds when $1 (which need not exist yet) is $2 or sits below it. Compares
# device and inode (`-ef`), so a symlink or a bind mount of $2 is recognized.
is_within() {
  local path
  path="$(realpath -m -- "$1")" ||
    refuse_shared_destination "$1 cannot be resolved"
  while ! [ "$path" -ef "$2" ]; do
    [ "$path" != / ] || return 1
    path="$(dirname -- "$path")"
  done
}

# Refuses destination level $1 when it is a symlink (its target may be anyone's
# cache) or the same directory as its source counterpart $2.
require_private_level() {
  if [ -L "$1" ]; then
    refuse_shared_destination "destination $1 is a symlink"
  fi
  if [ "$1" -ef "$2" ]; then
    refuse_shared_destination "destination $1 is the source $2"
  fi
}

# Moves the validated staging tree to its published path. A copy already there
# is set aside, never deleted, and is put back when the move fails.
publish_entry() {
  local superseded=""
  mkdir -p "$dst_python/$version" || return 1
  if [ -e "$published_dir" ]; then
    superseded="$(mktemp -d "$dst_root/.superseded-$version-$arch-XXXXXX")" || return 1
    mv -T "$published_dir" "$superseded" || return 1
  fi
  if ! mv -T "$staging" "$published_dir"; then
    [ -z "$superseded" ] || mv -T "$superseded" "$published_dir" ||
      echo "::error::seed-python-toolcache.sh: the previous copy remains at $superseded"
    return 1
  fi
  staging=""
  touch "$published_marker"
}

# Lists $1 with find (extra arguments are passed through) into the file $2.
# A traversal error -- permission denied, a broken entry, an unreadable
# directory -- is fatal: a partial listing must never become a partial seed.
walk() {
  local root="$1" list="$2"
  shift 2
  if ! find "$root" "$@" -print0 > "$list"; then
    echo "::error::seed-python-toolcache.sh: could not traverse $root; refusing to continue" >&2
    return "$EXIT_TRAVERSAL"
  fi
}

# Content digest of a tree's regular files; hashed lines are sorted by path so
# the digest does not depend on directory order.
tree_digest() {
  local root="$1" list digest
  list="$(mktemp "$work_dir/digest.XXXXXX")" || return "$EXIT_TRAVERSAL"
  if ! walk "$root" "$list" -type f; then
    rm -f "$list"
    return "$EXIT_TRAVERSAL"
  fi
  if ! digest="$(
    xargs -0 -r sha256sum < "$list" | LC_ALL=C sort | sha256sum | cut -d' ' -f1
  )"; then
    echo "::error::seed-python-toolcache.sh: could not read every file under $root while digesting; refusing to continue" >&2
    rm -f "$list"
    return "$EXIT_TRAVERSAL"
  fi
  rm -f "$list"
  printf '%s\n' "$digest"
}

# Succeeds only when every symlink under $1 resolves inside $1. Prints the
# offending link on failure; a traversal error is reported as EXIT_TRAVERSAL.
check_containment() {
  local root="$1"
  local root_real link resolved list status=0
  root_real="$(physical_dir "$root")" || return "$EXIT_TRAVERSAL"
  list="$(mktemp "$work_dir/links.XXXXXX")" || return "$EXIT_TRAVERSAL"
  if ! walk "$root" "$list" -type l; then
    rm -f "$list"
    return "$EXIT_TRAVERSAL"
  fi
  while IFS= read -r -d '' link; do
    if ! resolved="$(realpath -m -- "$link")"; then
      echo "symlink $link cannot be resolved"
      status=1
      break
    fi
    case "$resolved" in
      "$root_real" | "$root_real"/*) ;;
      *)
        echo "symlink $link resolves outside the cache root (-> $resolved)"
        status=1
        break
        ;;
    esac
  done < "$list"
  rm -f "$list"
  return "$status"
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
  local staging="$1" src_arch="$2" dst_arch="$3" script first_line list status=0

  [ -d "$staging/bin" ] || return 0
  list="$(mktemp "$work_dir/shebangs.XXXXXX")" || return "$EXIT_TRAVERSAL"
  if ! walk "$staging/bin" "$list" -maxdepth 1 -type f; then
    rm -f "$list"
    return "$EXIT_TRAVERSAL"
  fi
  while IFS= read -r -d '' script; do
    if ! first_line="$(head -n 1 "$script")"; then
      echo "::error::seed-python-toolcache.sh: cannot read $script" >&2
      status=$EXIT_TRAVERSAL
      break
    fi
    case "$first_line" in
      "#!$src_arch/"*)
        if ! sed -i "1s|^#!$src_arch/|#!$dst_arch/|" "$script"; then
          echo "::error::seed-python-toolcache.sh: cannot rewrite the shebang of $script" >&2
          status=$EXIT_TRAVERSAL
          break
        fi
        ;;
    esac
  done < "$list"
  rm -f "$list"
  return "$status"
}

# Succeeds only when the interpreter in $1 reports version $2, carries a
# working pip, and is the interpreter at its resolved path. Prints the reason
# on failure.
valid_interpreter() {
  local arch_dir="$1"
  local expected="$2"
  local arch_real py_bin python_version pip_version interp_real exec_real
  local ensurepip_status

  arch_real="$(physical_dir "$arch_dir")" || return "$EXIT_TRAVERSAL"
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

  # Jobs create venvs from this interpreter. A Debian system Python without
  # python3-venv imports, runs pip and still fails `python -m venv` with
  # "ensurepip is not available"; reject it here, where it is diagnosed.
  if ! ensurepip_status="$(
    LD_LIBRARY_PATH="$arch_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      "$py_bin" -c 'import ensurepip, venv; print(ensurepip.version())' 2>&1
  )"; then
    echo "ensurepip is unavailable, venv creation would fail: $ensurepip_status"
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
seeded_entries=()

require_private_level "$dst_root" "$src_root"
require_private_level "$dst_python" "$src_python"
if is_within "$dst_root" "$src_root" || is_within "$dst_root" "$src_python"; then
  refuse_shared_destination "destination $dst_root is inside the source cache $src_root"
fi
if is_within "$src_python" "$dst_python"; then
  refuse_shared_destination "source $src_python is inside the destination $dst_python"
fi

if ! mkdir -p "$dst_root"; then
  echo "::error::seed-python-toolcache.sh: cannot create the destination cache root $dst_root"
  exit "$EXIT_TRAVERSAL"
fi

version_list="$work_dir/versions"
arch_list="$work_dir/architectures"
if ! walk "$src_python" "$version_list" -mindepth 1 -maxdepth 1 -type d; then
  exit "$EXIT_TRAVERSAL"
fi

while IFS= read -r -d '' version_dir; do
  version="${version_dir##*/}"
  case "$version" in
    [0-9]*.[0-9]*.[0-9]*) ;;
    *) continue ;;
  esac

  if ! walk "$version_dir" "$arch_list" -mindepth 1 -maxdepth 1 -type d; then
    exit "$EXIT_TRAVERSAL"
  fi

  while IFS= read -r -d '' arch_dir; do
    arch="${arch_dir##*/}"
    published_dir="$dst_python/$version/$arch"
    published_marker="$dst_python/$version/$arch.complete"

    require_private_level "$dst_python/$version" "$version_dir"
    require_private_level "$published_dir" "$arch_dir"
    # From here until publication no outcome may leave a resolvable entry.
    if ! rm -f "$published_marker"; then
      echo "::error::seed-python-toolcache.sh: cannot withdraw the stale marker $published_marker"
      exit "$EXIT_TRAVERSAL"
    fi

    # setup-python writes the source marker last: without it the install was
    # interrupted, and publishing the entry would mark a partial tree complete.
    if [ ! -f "$arch_dir.complete" ]; then
      echo "::warning::Python $version $arch: incomplete source entry (no $arch.complete marker); entry not published"
      skipped=$((skipped + 1))
      continue
    fi

    if ! staging="$(mktemp -d "$dst_root/.seed-$version-$arch-XXXXXX")"; then
      echo "::error::seed-python-toolcache.sh: cannot create a staging directory under $dst_root"
      exit "$EXIT_TRAVERSAL"
    fi

    status=0
    source_digest="$(tree_digest "$arch_dir")" || status=$?
    if [ "$status" -ne 0 ]; then
      exit "$EXIT_TRAVERSAL"
    fi

    if ! cp -a "$arch_dir/." "$staging/"; then
      echo "::error::seed-python-toolcache.sh: Python $version $arch: copy from $arch_dir failed; refusing to continue with a partial seed"
      exit "$EXIT_TRAVERSAL"
    fi

    status=0
    relocate_shebangs "$staging" "$arch_dir" "$published_dir" || status=$?
    if [ "$status" -ne 0 ]; then
      exit "$EXIT_TRAVERSAL"
    fi

    status=0
    detail="$(check_containment "$staging")" || status=$?
    if [ "$status" -eq "$EXIT_TRAVERSAL" ]; then
      exit "$EXIT_TRAVERSAL"
    fi
    if [ "$status" -ne 0 ]; then
      echo "::error::seed-python-toolcache.sh: Python $version $arch: seed contains a link escaping the cache root (${detail:-unresolved link}); refusing to continue"
      exit "$EXIT_SEED_UNSAFE"
    fi

    status=0
    detail="$(valid_interpreter "$staging" "$version")" || status=$?
    if [ "$status" -eq "$EXIT_TRAVERSAL" ]; then
      exit "$EXIT_TRAVERSAL"
    fi
    if [ "$status" -ne 0 ]; then
      rm -rf "$staging"
      staging=""
      echo "::warning::Python $version $arch: ${detail:-semantic check failed}; entry not published"
      skipped=$((skipped + 1))
      continue
    fi

    status=0
    after_digest="$(tree_digest "$arch_dir")" || status=$?
    if [ "$status" -ne 0 ]; then
      exit "$EXIT_TRAVERSAL"
    fi
    if [ "$source_digest" != "$after_digest" ]; then
      echo "::error::seed-python-toolcache.sh: Python $version $arch: source cache changed while seeding; refusing to continue"
      exit "$EXIT_SOURCE_MUTATED"
    fi

    if ! publish_entry; then
      echo "::error::seed-python-toolcache.sh: cannot publish Python $version $arch under $dst_root"
      exit "$EXIT_TRAVERSAL"
    fi

    seeded=$((seeded + 1))
    seeded_entries+=("$version/$arch")
  done < "$arch_list"
done < "$version_list"

echo "seed-python-toolcache.sh: seeded $seeded, skipped $skipped ($src_python -> $dst_python)"

if [ "$seeded" -eq 0 ]; then
  echo "::error::seed-python-toolcache.sh: no usable Python entry seeded from $src_python"
  exit "$EXIT_SEED_UNUSABLE"
fi

if [ -n "$requested" ]; then
  requested_seeded=false
  for entry in "${seeded_entries[@]}"; do
    entry_version="${entry%%/*}"
    entry_arch="${entry##*/}"
    case "$entry_version" in
      "$requested" | "$requested".*) ;;
      *) continue ;;
    esac
    [ "$entry_arch" = "$requested_arch" ] || continue
    requested_seeded=true
  done
  if [ "$requested_seeded" != true ]; then
    echo "::error::seed-python-toolcache.sh: requested Python $requested for $requested_arch was not seeded from $src_python"
    exit "$EXIT_SEED_UNUSABLE"
  fi
fi
