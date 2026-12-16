#!/usr/bin/env python3
"""Verify the WSCG Explorer physics tests are substantive and deterministic.

Earlier Tools#6415 slices only require a ``*.test.ts`` file that runs, so a
suite of trivial smoke stubs would pass. This gate requires non-smoke KKT/A2
and ZTCF/ZVCF domain tokens paired with numerical Vitest matchers, bans
unseeded RNG and wall-clock calls, and rejects stale ``coverage`` /
``.vitest-cache`` / ``node_modules/.vitest`` directories.

Every failure raises :class:`WscgPhysicsGateError`; no check uses ``assert``,
so the gate fails closed under ``python -O``. Exit status is 0 on success and 2
on a contract failure (``<code>: <message>`` on stderr).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TEST_DIR = Path("tests/web/wscg_explorer")
SMOKE_TEST_PREFIX = "wscg_ci_smoke_"
DEFAULT_MIN_PHYSICS_ASSERTIONS = 3
STALE_ARTIFACT_DIRS = ("coverage", ".vitest-cache", "node_modules/.vitest")

KKT_TOKEN_RE = re.compile(r"\b(?:kkt|lagrange|constraint|residual|a2)\b", re.IGNORECASE)
ZTCF_TOKEN_RE = re.compile(r"\b(?:ztcf|zvcf|torque|closure|141)\b", re.IGNORECASE)
NUMERIC_MATCHER_RE = re.compile(
    r"\.(?:toBeCloseTo|toBeLessThan|toBeLessThanOrEqual|toBeGreaterThan"
    r"|toBeGreaterThanOrEqual|toEqual)\s*\("
)
TRIVIAL_STUB_RE = re.compile(r"expect\(\s*(?:1|true)\s*\)\.toBe\(\s*(?:1|true)\s*\)")
NONDET_CALL_RE = re.compile(
    r"\b(?:Math\.random|Date\.now|performance\.now)\s*\(|\bnew\s+Date\s*\("
)
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")

_DESCRIPTION = "Verify WSCG physics tests are substantive and deterministic."


class WscgPhysicsGateError(ValueError):
    """Raised when a WSCG physics-test gate does not hold; ``code`` is stable."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True, slots=True)
class PhysicsAssertionReport:
    """Postcondition of the KKT/ZTCF check; every field is evidence-backed."""

    physics_test_files: tuple[str, ...]
    numeric_assertion_count: int
    has_kkt_tokens: bool
    has_ztcf_tokens: bool


def _require_dir(name: str, path: Path) -> Path:
    if not isinstance(path, Path):
        raise WscgPhysicsGateError(
            "INVALID_PATH", f"{name} must be a Path, got {type(path).__name__}"
        )
    if not path.is_dir():
        raise WscgPhysicsGateError("INVALID_PATH", f"{name} is not a directory: {path}")
    return path


def _require_threshold(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise WscgPhysicsGateError(
            "INVALID_THRESHOLD",
            f"min_physics_assertions must be an int >= 1, got {value!r}",
        )
    return value


def _iter_test_files(test_dir: Path) -> tuple[Path, ...]:
    return tuple(path for path in sorted(test_dir.glob("*.test.ts")) if path.is_file())


def _strip_comments(text: str) -> str:
    """Remove block and line comments so prose never matches gate regexes."""
    return _LINE_COMMENT_RE.sub("", _BLOCK_COMMENT_RE.sub("", text))


def _read_sources(paths: Sequence[Path]) -> dict[str, str]:
    return {
        path.name: _strip_comments(path.read_text(encoding="utf-8")) for path in paths
    }


def verify_kkt_ztcf_physics_assertions(
    test_dir: Path, *, min_physics_assertions: int = DEFAULT_MIN_PHYSICS_ASSERTIONS
) -> PhysicsAssertionReport:
    """Require substantive KKT/A2 and ZTCF/ZVCF physics assertions.

    Raises:
        WscgPhysicsGateError: ``INVALID_PATH``, ``INVALID_THRESHOLD`` or
            ``MISSING_PHYSICS_ASSERTIONS``.

    Returns:
        A frozen report with at least one physics test file and the required
        domain tokens and numerical assertions.
    """
    directory = _require_dir("test_dir", test_dir)
    threshold = _require_threshold(min_physics_assertions)
    sources = _read_sources(
        [
            path
            for path in _iter_test_files(directory)
            if not path.name.startswith(SMOKE_TEST_PREFIX)
        ]
    )
    physics_files = tuple(
        name for name, text in sources.items() if NUMERIC_MATCHER_RE.search(text)
    )
    if not physics_files:
        raise WscgPhysicsGateError(
            "MISSING_PHYSICS_ASSERTIONS",
            f"no non-smoke *.test.ts file with numerical matchers in {directory}",
        )
    evidence = "\n".join(sources[name] for name in physics_files)
    has_kkt = KKT_TOKEN_RE.search(evidence) is not None
    has_ztcf = ZTCF_TOKEN_RE.search(evidence) is not None
    numeric = sum(len(NUMERIC_MATCHER_RE.findall(text)) for text in sources.values())
    substantive = numeric - len(TRIVIAL_STUB_RE.findall(evidence))
    if not has_kkt or not has_ztcf or substantive < threshold:
        raise WscgPhysicsGateError(
            "MISSING_PHYSICS_ASSERTIONS",
            f"kkt_tokens={has_kkt} ztcf_tokens={has_ztcf} "
            f"substantive_assertions={substantive} < {threshold}",
        )
    return PhysicsAssertionReport(
        physics_test_files=physics_files,
        numeric_assertion_count=numeric,
        has_kkt_tokens=has_kkt,
        has_ztcf_tokens=has_ztcf,
    )


def verify_physics_test_determinism(test_dir: Path) -> None:
    """Reject unseeded RNG and wall-clock calls in any ``*.test.ts`` file.

    Raises:
        WscgPhysicsGateError: ``INVALID_PATH`` or
            ``NONDETERMINISTIC_PHYSICS_TEST``.
    """
    directory = _require_dir("test_dir", test_dir)
    for path in _iter_test_files(directory):
        text = _strip_comments(path.read_text(encoding="utf-8"))
        for lineno, line in enumerate(text.splitlines(), start=1):
            if NONDET_CALL_RE.search(line):
                raise WscgPhysicsGateError(
                    "NONDETERMINISTIC_PHYSICS_TEST",
                    f"{path.name}:{lineno} uses unseeded RNG or wall clock: "
                    f"{line.strip()}",
                )


def verify_no_stale_vitest_artifacts(repo_root: Path, test_dir: Path) -> None:
    """Reject stale coverage or Vitest cache directories under either root.

    Raises:
        WscgPhysicsGateError: ``INVALID_PATH`` or ``STALE_VITEST_ARTIFACT``.
    """
    root = _require_dir("repo_root", repo_root)
    directory = _require_dir("test_dir", test_dir)
    for base in (root, directory):
        for relative in STALE_ARTIFACT_DIRS:
            candidate = base / relative
            if candidate.is_dir():
                raise WscgPhysicsGateError(
                    "STALE_VITEST_ARTIFACT",
                    f"stale Vitest artifact directory present: {candidate}",
                )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; see the module docstring for the exit status."""
    # ``python -OO`` strips docstrings, so do not derive the description from one.
    parser = argparse.ArgumentParser(description=_DESCRIPTION)
    parser.add_argument(
        "--repo-root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--test-dir", type=Path, default=None)
    parser.add_argument(
        "--min-physics-assertions",
        type=int,
        default=DEFAULT_MIN_PHYSICS_ASSERTIONS,
    )
    args = parser.parse_args(argv)
    test_dir = (
        args.test_dir
        if args.test_dir is not None
        else args.repo_root / DEFAULT_TEST_DIR
    )
    try:
        report = verify_kkt_ztcf_physics_assertions(
            test_dir, min_physics_assertions=args.min_physics_assertions
        )
        verify_physics_test_determinism(test_dir)
        verify_no_stale_vitest_artifacts(args.repo_root, test_dir)
    except WscgPhysicsGateError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    sys.stdout.write(
        f"physics_test_files={len(report.physics_test_files)} "
        f"numeric_assertions={report.numeric_assertion_count} "
        f"kkt_tokens={report.has_kkt_tokens} "
        f"ztcf_tokens={report.has_ztcf_tokens}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
