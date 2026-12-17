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
import bisect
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
NONDET_CALL_RE = re.compile(
    r"\b(?:Math\.random|Date\.now|performance\.now)\s*\(|\bnew\s+Date\s*\("
)
_QUOTES = ("'", '"', "`")
_LITERAL_ATOM_RE = re.compile(
    r"\d[\d_]*\.?[\d_]*(?:[eE][-+]?\d+)?"
    r"|\.\d+(?:[eE][-+]?\d+)?"
    r"|0[xX][0-9a-fA-F_]+"
    r"|\b(?:true|false|null|undefined|Infinity|NaN)\b"
    r'|"[^"\n]*"'
    r"|'[^'\n]*'"
    r"|`[^`$\\]*`"
    r"|\b[A-Za-z_$][\w$]*\s*(?=:)"
)
# Operators and literal-container punctuation: what may remain once every
# literal atom (and every object-literal key) is removed from a constant.
_OPERATOR_ONLY_RE = re.compile(r"[\s+\-*/%()!~\[\]{},:]*")
# ``expect(`` or ``expect.soft(``: the opening of an assertion's subject.
_EXPECT_OPEN_RE = re.compile(r"\bexpect(?:\s*\.\s*soft)?\s*\(")
# Modifiers allowed between ``expect(...)`` and its matcher.
_MODIFIER_CHAIN_RE = re.compile(r"(?:\s*\.\s*(?:not|resolves|rejects))*\s*")
# After one of these tokens a ``/`` starts a regex literal, not a division.
_REGEX_PRECEDING_KEYWORDS = frozenset(
    {
        "return",
        "typeof",
        "instanceof",
        "in",
        "of",
        "new",
        "delete",
        "void",
        "throw",
        "case",
        "do",
        "else",
        "yield",
        "await",
    }
)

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


def _skip_string(text: str, start: int) -> int:
    """Return the index just past the quoted literal that opens at ``start``."""
    quote = text[start]
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == quote:
            return index + 1
        index += 1
    return len(text)


def _skip_template(text: str, start: int) -> int:
    """Return the index just past the template literal that opens at ``start``.

    ``${...}`` interpolations are scanned as code with brace matching, so a
    backtick nested in an interpolation cannot end the literal early and expose
    its contents as code.
    """
    index = start + 1
    length = len(text)
    while index < length:
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "`":
            return index + 1
        if char == "$" and text.startswith("${", index):
            index = _skip_interpolation(text, index + 2)
            continue
        index += 1
    return length


def _skip_interpolation(text: str, start: int) -> int:
    """Return the index just past the ``}`` closing an interpolation at ``start``."""
    depth = 1
    index = start
    length = len(text)
    while index < length:
        char = text[index]
        if char in _QUOTES:
            index = _skip_literal(text, index)
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    return length


def _skip_literal(text: str, start: int) -> int:
    """Return the index just past the string or template literal at ``start``."""
    if text[start] == "`":
        return _skip_template(text, start)
    return _skip_string(text, start)


def _closing_paren(text: str, open_index: int) -> int:
    """Return the index of the ``)`` matching the ``(`` at ``open_index``, or -1."""
    depth = 0
    index = open_index
    while index < len(text):
        char = text[index]
        if char in _QUOTES:
            index = _skip_literal(text, index)
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return -1


def _regex_may_start(pieces: Sequence[str]) -> bool:
    """True when a ``/`` after the code in ``pieces`` opens a regex literal.

    A ``/`` divides only after an operand: an identifier or number that is
    not a keyword, or a closing ``)`` / ``]`` / quote. Every other position is
    treated as a regex, which fails closed: a misread division keeps its text
    instead of erasing it as a comment.
    """
    tail: list[str] = []
    for piece in reversed(pieces):
        for char in reversed(piece):
            if char.isspace() and not tail:
                continue
            if char.isalnum() or char in "_$":
                tail.append(char)
                continue
            if tail:
                break
            return char not in ")]" and char not in _QUOTES
        else:
            continue
        break
    if not tail:
        return True
    word = "".join(reversed(tail))
    return word in _REGEX_PRECEDING_KEYWORDS


def _skip_regex(text: str, start: int) -> int:
    """Return the index just past the regex literal at ``start``, or -1.

    The body ends at the first unescaped ``/`` outside a ``[...]`` class; a
    line break first means ``start`` was not a regex literal after all.
    """
    in_class = False
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == "\n":
            return -1
        if char == "\\":
            index += 2
            continue
        if in_class:
            in_class = char != "]"
        elif char == "[":
            in_class = True
        elif char == "/":
            return index + 1
        index += 1
    return -1


def _strip_comments(text: str) -> str:
    """Remove block and line comments, skipping string, template and regex literals.

    Comment markers that sit inside a string or regex literal are kept, so the
    real code after them still reaches the gate regexes.
    """
    pieces: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        following = text[index + 1] if index + 1 < length else ""
        if char in _QUOTES:
            end = _skip_literal(text, index)
            pieces.append(text[index:end])
            index = end
        elif char == "/" and following == "/":
            while index < length and text[index] != "\n":
                index += 1
        elif char == "/" and following == "*":
            end = text.find("*/", index + 2)
            index = length if end == -1 else end + 2
        elif char == "/" and _regex_may_start(pieces):
            end = _skip_regex(text, index)
            end = index + 1 if end == -1 else end
            pieces.append(text[index:end])
            index = end
        else:
            pieces.append(char)
            index += 1
    return "".join(pieces)


def _read_test_source(path: Path) -> str:
    """Read and comment-strip one test file, mapping I/O errors to a gate code."""
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise WscgPhysicsGateError(
            "UNREADABLE_TEST_FILE", f"{path.name}: {exc}"
        ) from exc
    return _strip_comments(raw)


def _read_sources(paths: Sequence[Path]) -> dict[str, str]:
    return {path.name: _read_test_source(path) for path in paths}


def _first_argument(arguments: str) -> str:
    """Return the text before the first top-level comma of ``arguments``."""
    depth = 0
    index = 0
    while index < len(arguments):
        char = arguments[index]
        if char in _QUOTES:
            index = _skip_literal(arguments, index)
            continue
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            return arguments[:index]
        index += 1
    return arguments


def _is_literal_expression(expression: str) -> bool:
    """True when ``expression`` holds only literals, operators and containers.

    An empty subject (``expect()``) asserts nothing about computed state, so it
    counts as literal too.
    """
    remainder = _LITERAL_ATOM_RE.sub("", expression)
    return _OPERATOR_ONLY_RE.fullmatch(remainder) is not None


def _trivial_numeric_assertions(text: str) -> int:
    """Count numeric-matcher assertions whose subject and expectation are constants.

    Each matcher is attributed to the nearest preceding ``expect(`` or
    ``expect.soft(`` whose closing paren is followed only by ``.not`` /
    ``.resolves`` / ``.rejects`` modifiers; only the first argument of each side
    is inspected. A literal subject against a computed bound
    (``expect(0).toBeLessThan(residual)``) still asserts real state, so both
    sides must be literal for the match to be discounted. Only matches counted
    as numeric are considered, so the discount never exceeds
    ``NUMERIC_MATCHER_RE`` hits in the same text.
    """
    openings = [match.end() - 1 for match in _EXPECT_OPEN_RE.finditer(text)]
    trivial = 0
    for matcher in NUMERIC_MATCHER_RE.finditer(text):
        nearest = bisect.bisect_left(openings, matcher.start()) - 1
        if nearest < 0:
            continue
        open_index = openings[nearest]
        close = _closing_paren(text, open_index)
        if close == -1 or close > matcher.start():
            continue
        between = text[close + 1 : matcher.start()]
        if _MODIFIER_CHAIN_RE.fullmatch(between) is None:
            continue
        if not _is_literal_expression(_first_argument(text[open_index + 1 : close])):
            continue
        expected_close = _closing_paren(text, matcher.end() - 1)
        if expected_close == -1:
            continue
        expected = _first_argument(text[matcher.end() : expected_close])
        if _is_literal_expression(expected):
            trivial += 1
    return trivial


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
    substantive = numeric - sum(
        _trivial_numeric_assertions(text) for text in sources.values()
    )
    deficits = [
        label
        for label, holds in (
            ("kkt_tokens=False", has_kkt),
            ("ztcf_tokens=False", has_ztcf),
        )
        if not holds
    ]
    if substantive < threshold:
        deficits.append(f"substantive_assertions={substantive} < {threshold}")
    if deficits:
        raise WscgPhysicsGateError("MISSING_PHYSICS_ASSERTIONS", "; ".join(deficits))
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
        text = _read_test_source(path)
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
