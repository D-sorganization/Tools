"""Source fingerprint for the cached tools_core wheel.

The required CI lane restores a prebuilt ``tools_core`` wheel from the Actions
cache. A cache hit is only trustworthy when that wheel was built from the
sources that are checked out now: a key can collide, an older entry can survive
a key change, and a restored entry can be corrupt. A stale wheel silently tests
old Rust code.

This module hashes the tracked build inputs into one deterministic fingerprint
and records it next to the wheel. :func:`check` refuses -- and deletes -- a
restored wheel whose fingerprint no longer matches, so the lane rebuilds
instead of reusing it.

``INPUT_PATHSPECS`` mirrors the ``hashFiles`` inputs of the cache key in
``.github/workflows/ci-standard.yml``;
``tests/ops/test_ci_standard_tools_core_wheel.py`` keeps the two in sync.

``Cargo.lock`` is deliberately absent: it is git-ignored, so it does not exist
when the cache is restored and is written by the build afterwards. Hashing it
made the save key differ from the restore key and no restore ever matched
(Repository_Management#2894). The Cargo registry cache keys on it instead.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

# Every tracked input that can change the wheel's contents or ABI.
INPUT_PATHSPECS: tuple[str, ...] = (
    "Cargo.toml",
    "rust-toolchain.toml",
    ".cargo/config.toml",
    "rust_core/tools-core/Cargo.toml",
    "rust_core/tools-core/pyproject.toml",
    "rust_core/tools-core/src",
    "rust_core/math-primitives/Cargo.toml",
    "rust_core/math-primitives/src",
)

FINGERPRINT_FILE = ".source-fingerprint"


def tracked_inputs(root: Path) -> list[Path]:
    """Tracked build inputs under ``root``, sorted for a stable hash."""
    listing = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--", *INPUT_PATHSPECS],
        capture_output=True,
        check=True,
        text=True,
    )
    return sorted(root / name for name in listing.stdout.split("\0") if name)


def fingerprint(root: Path) -> str:
    """SHA-256 over the path and content of every tracked build input."""
    digest = hashlib.sha256()
    for path in tracked_inputs(root):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def write(wheel_dir: Path, root: Path) -> None:
    """Record the fingerprint of the sources the wheel in ``wheel_dir`` came from."""
    wheel_dir.mkdir(parents=True, exist_ok=True)
    (wheel_dir / FINGERPRINT_FILE).write_text(
        fingerprint(root) + "\n", encoding="utf-8"
    )


def check(wheel_dir: Path, root: Path) -> bool:
    """True when the wheel in ``wheel_dir`` matches ``root``; else discard it."""
    record = wheel_dir / FINGERPRINT_FILE
    if record.is_file() and record.read_text(encoding="utf-8").strip() == fingerprint(
        root
    ):
        return True
    for wheel in wheel_dir.glob("*.whl"):
        wheel.unlink()
    record.unlink(missing_ok=True)
    return False


def main(argv: Sequence[str] | None = None) -> int:
    """CLI used by the CI lane: ``check`` before reuse, ``write`` after a build."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "write"))
    parser.add_argument("wheel_dir", type=Path)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root whose tracked sources define the fingerprint.",
    )
    args = parser.parse_args(argv)
    if args.command == "write":
        write(args.wheel_dir, args.root)
        print(f"Recorded wheel source fingerprint in {args.wheel_dir}")
        return 0
    if check(args.wheel_dir, args.root):
        print("Restored wheel matches the checked-out sources.")
        return 0
    print("Discarded a wheel built from different sources; rebuilding.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
