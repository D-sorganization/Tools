"""Doc-hygiene DbC suite for D-sorganization/Tools#6369.

Blocks reintroduction into AGENTS.md of the retired Jules Control Tower,
``JULES_ARCHITECTURE.md``, ``Jules-*`` workflows, the retired ``develop``
integration branch and the retired ``black`` formatter, and cross-checks
cited workflow paths and the formatter contract against the live repo.
Zero mocks; RED on unmodified origin/main, GREEN after the cleanup.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import pytest

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
LIVE_AGENTS_MD: Final[Path] = REPO_ROOT / "AGENTS.md"
LIVE_PYPROJECT: Final[Path] = REPO_ROOT / "pyproject.toml"
LIVE_RUFF_TOML: Final[Path] = REPO_ROOT / "ruff.toml"
LIVE_WORKFLOWS: Final[Path] = REPO_ROOT / ".github" / "workflows"
CODES: Final[frozenset[str]] = frozenset(
    {
        "RETIRED_JULES_REFERENCE",
        "RETIRED_DEVELOP_BRANCH",
        "RETIRED_BLACK_FORMATTER",
        "MISSING_WORKFLOW_REFERENCE",
        "FORMATTER_CONFIG_MISMATCH",
    }
)


class ContractViolationError(ValueError):
    """Raised when a DbC precondition or postcondition is violated."""


@dataclass(frozen=True)
class DocHygieneViolation:
    """One retired reference found at a documented line."""

    code: str
    line_no: int
    matched_text: str
    remediation: str


@dataclass(frozen=True)
class AgentsMdAuditResult:
    """Deterministic, fail-closed outcome of an AGENTS.md audit."""

    passed: bool
    agents_md_path: Path
    line_count: int
    violations: tuple[DocHygieneViolation, ...]


# Anchored alternatives keep "development", "developers", "blackbox" and
# "blacklist" from registering as retired references.
_JULES = (
    r"(?i)(?:JULES_ARCHITECTURE\.md|jules\s+control\s+tower|\bJules-[\w.*-]+"
    r"|\.github/workflows/[^`\s)]*jules[^`\s)]*)"
)
_DEVELOP = (
    r"(?i)(?:\bgit\s+(?:checkout|switch|pull|push|merge|rebase|fetch)\s+"
    r"(?:origin\s+|origin/)?develop\b|`develop`\s*:|`develop`\s*(?:branch"
    r"|integration)|origin/develop|\bdevelop\s*(?:->|to)\s*main|\b(?:merge|pr"
    r"|pull request)s?\s+(?:into|against|targeting)\s+develop\b)"
)
_BLACK = (
    r"(?i)(?:ruff-then-black|\bruff\b[^\n]{0,40}\bthen\b[^\n]{0,20}\bblack\b"
    r"|\b(?:python3? -m |uv run )?black\s+(?:\.|--check\b|--diff\b)|`black"
    r"(?:\s+\.|\s+--check)?`|(?:\bruff\b|\bmypy\b|\bisort\b)[^\n]{0,40}\bblack\b"
    r"|\bblack\b[^\n]{0,40}(?:\bruff\b|\bmypy\b|\bisort\b))"
)
_RULES: Final[tuple[tuple[str, str, str], ...]] = (
    ("RETIRED_JULES_REFERENCE", _JULES, "Delete the retired Jules reference."),
    ("RETIRED_DEVELOP_BRANCH", _DEVELOP, "Document the `main` trunk instead."),
    ("RETIRED_BLACK_FORMATTER", _BLACK, "Use `ruff check` and `ruff format`."),
)
_COMPILED: Final[tuple[tuple[str, re.Pattern[str], str], ...]] = tuple(
    (code, re.compile(pattern), fix) for code, pattern, fix in _RULES
)
_WF_RE: Final[re.Pattern[str]] = re.compile(r"\.github/workflows/([\w.-]+\.ya?ml)")
_FENCE_RE: Final[re.Pattern[str]] = re.compile(r"^\s*(?:```|~~~)")
_RUFF_FMT_RE: Final[re.Pattern[str]] = re.compile(r"(?i)\bruff\s+format\b")
JULES_TEXT = (
    "# AGENTS\nUse `ruff format .`.\nSee Jules Control Tower and "
    "JULES_ARCHITECTURE.md.\nTriggered by Jules-Triage and "
    ".github/workflows/jules-audit.yml.\n"
)
DEVELOP_TEXT = (
    "# AGENTS\nStandard development workflow for developers.\n"
    "Run `ruff format --check .` before pushing.\n"
    "- `develop`: Integration branch.\n"
    "Cut branches from `develop` branch via `git checkout develop`.\n"
    "Open PRs targeting develop (develop -> main).\n"
)
BLACK_TEXT = (
    "# AGENTS\nTreat external binaries as blackbox tools.\n"
    "Formatting uses ruff-then-black ordering.\n"
    "Pass the ruff, black, and mypy requirements in CI.\n"
    "Run `ruff check --fix .` then `black .`.\n"
)
CLEAN_AGENTS = (
    "# AGENTS\nDevelopment guide for developers targeting `main` (`origin/main`).\n"
    "Lint and format via `ruff check --fix .` and `ruff format .`.\n"
    "CI runs `.github/workflows/ci-standard.yml`.\n"
    '```bash\npython -c ".github/workflows/your-workflow.yml"\n```\n'
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractViolationError(f"DbC precondition failed: {message}")


def _ensure(condition: bool, message: str) -> None:
    if not condition:
        raise ContractViolationError(f"DbC postcondition failed: {message}")


def _check_inputs(repo_root: Path, agents_md: Path, pyproject: Path, wf: Path) -> None:
    """Fail closed unless every audit input is a usable repository artifact."""
    _require(repo_root.is_dir(), f"repo_root is not a directory: {repo_root}")
    _require(agents_md.is_file(), f"agents_md_path does not exist: {agents_md}")
    root, resolved = repo_root.resolve(), agents_md.resolve()
    _require(
        resolved.is_relative_to(root),
        f"agents_md_path escapes repo_root: {resolved} not under {root}",
    )
    _require(pyproject.is_file(), f"pyproject_path does not exist: {pyproject}")
    _require(wf.is_dir(), f"workflows_dir is not a directory: {wf}")


def _read_agents(agents_md: Path) -> str:
    try:
        text = agents_md.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ContractViolationError(f"DbC precondition failed: {exc}") from exc
    _require(bool(text.strip()), "AGENTS.md must be non-empty")
    return text


def _read_tools(pyproject: Path) -> dict[str, object]:
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ContractViolationError(f"DbC precondition failed: {exc}") from exc
    _require(isinstance(data, dict), "pyproject.toml must decode to a mapping")
    tools = data.get("tool", {})
    _require(isinstance(tools, dict), "[tool] table must be a mapping")
    return cast("dict[str, object]", tools)


def _scan_retired(lines: list[str]) -> list[DocHygieneViolation]:
    return [
        DocHygieneViolation(code, no, m.group(0), fix)
        for no, line in enumerate(lines, start=1)
        for code, pattern, fix in _COMPILED
        for m in pattern.finditer(line)
    ]


def _scan_workflows(lines: list[str], wf_dir: Path) -> list[DocHygieneViolation]:
    """Flag dead workflow paths, skipping fenced blocks.

    Filenames inside a fenced block are command-template placeholders,
    not claims that the file exists in the repository.
    """
    inside, dead = False, []
    for no, line in enumerate(lines, start=1):
        if _FENCE_RE.match(line):
            inside = not inside
            continue
        if inside:
            continue
        for m in _WF_RE.finditer(line):
            if not (wf_dir / m.group(1)).is_file():
                dead.append(
                    DocHygieneViolation(
                        "MISSING_WORKFLOW_REFERENCE",
                        no,
                        m.group(0),
                        f"Remove dead workflow path `{m.group(0)}`.",
                    )
                )
    return dead


def _scan_formatter(
    root: Path, text: str, tools: dict[str, object]
) -> list[DocHygieneViolation]:
    """Require AGENTS.md to document Ruff whenever Ruff is the live formatter."""
    uses_ruff = "ruff" in tools or (root / "ruff.toml").is_file()
    if not uses_ruff or "black" in tools or _RUFF_FMT_RE.search(text):
        return []
    return [
        DocHygieneViolation(
            "FORMATTER_CONFIG_MISMATCH",
            1,
            "ruff format",
            "Document `ruff format` to match the live Ruff configuration.",
        )
    ]


def _verify(result: AgentsMdAuditResult, lines: list[str]) -> None:
    _ensure(result.passed == (not result.violations), "passed must equal no violations")
    _ensure(result.line_count == len(lines) >= 1, "line_count must match lines read")
    keys = [(v.line_no, v.code, v.matched_text) for v in result.violations]
    _ensure(keys == sorted(keys), "violations must be deterministically ordered")
    for v in result.violations:
        _ensure(v.code in CODES, f"Unknown violation code: {v.code}")
        _ensure(v.line_no >= 1, f"Violation line_no must be >= 1, got {v.line_no}")
        _ensure(bool(v.matched_text.strip()), "matched_text must be non-empty")
        _ensure(bool(v.remediation.strip()), "remediation must be non-empty")


def audit_agents_md(
    repo_root: Path, agents_md: Path, pyproject: Path, wf: Path
) -> AgentsMdAuditResult:
    """Audit AGENTS.md against retired references and live repo configuration."""
    _check_inputs(repo_root, agents_md, pyproject, wf)
    text = _read_agents(agents_md)
    tools = _read_tools(pyproject)
    lines = text.splitlines()
    found = _scan_retired(lines) + _scan_workflows(lines, wf)
    found += _scan_formatter(repo_root, text, tools)
    ordered = tuple(sorted(found, key=lambda v: (v.line_no, v.code, v.matched_text)))
    result = AgentsMdAuditResult(not ordered, agents_md, len(lines), ordered)
    _verify(result, lines)
    return result


def _fixture_repo(tmp_path: Path, agents_text: str) -> tuple[Path, Path, Path, Path]:
    agents = tmp_path / "AGENTS.md"
    agents.write_text(agents_text, encoding="utf-8")
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[tool.ruff]\nline-length = 88\n", encoding="utf-8")
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    (wf_dir / "ci-standard.yml").write_text("name: CI\non: [push]\n", encoding="utf-8")
    return tmp_path, agents, pyproject, wf_dir


def test_live_agents_md_has_no_retired_jules_develop_or_black_references() -> None:
    """RED on unmodified main: AGENTS.md still documents retired tooling."""
    result = audit_agents_md(REPO_ROOT, LIVE_AGENTS_MD, LIVE_PYPROJECT, LIVE_WORKFLOWS)
    assert result.passed, f"AGENTS.md hygiene violations: {result.violations}"


def test_retired_jules_and_black_configuration_is_actually_retired() -> None:
    """Ground-truth the cleanup: the retired artifacts stay retired."""
    dead_link = REPO_ROOT / "JULES_ARCHITECTURE.md"
    assert not dead_link.exists(), "Root JULES_ARCHITECTURE.md must stay absent."
    tools = _read_tools(LIVE_PYPROJECT)
    assert "black" not in tools, "Retired [tool.black] must not be configured."
    assert "ruff" in tools or LIVE_RUFF_TOML.is_file(), (
        "Ruff is the live formatter and must stay configured."
    )
    pre_commit = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert not re.search(r"(?m)^\s*-?\s*id:\s*black\s*$", pre_commit), (
        "The retired black hook must stay out of .pre-commit-config.yaml."
    )


@pytest.mark.parametrize(
    ("text", "code", "min_line", "min_count"),
    [
        (JULES_TEXT, "RETIRED_JULES_REFERENCE", 3, 4),
        (DEVELOP_TEXT, "RETIRED_DEVELOP_BRANCH", 4, 4),
        (BLACK_TEXT, "RETIRED_BLACK_FORMATTER", 3, 3),
    ],
)
def test_detects_retired_reference_without_false_positives(
    tmp_path: Path, text: str, code: str, min_line: int, min_count: int
) -> None:
    root, agents, pyproject, wf_dir = _fixture_repo(tmp_path, text)
    result = audit_agents_md(root, agents, pyproject, wf_dir)
    hits = [v for v in result.violations if v.code == code]
    assert len(hits) >= min_count, f"Missing {code}: {result.violations}"
    assert all(v.line_no >= min_line for v in hits), f"False positive: {hits}"


def test_detects_dead_workflow_path_and_formatter_drift(tmp_path: Path) -> None:
    root, agents, pyproject, wf_dir = _fixture_repo(
        tmp_path, "# AGENTS\nCI runs `.github/workflows/gone.yml`.\n"
    )
    result = audit_agents_md(root, agents, pyproject, wf_dir)
    assert [v.code for v in result.violations] == [
        "FORMATTER_CONFIG_MISMATCH",
        "MISSING_WORKFLOW_REFERENCE",
    ]


def test_clean_agents_md_passes_all_invariants(tmp_path: Path) -> None:
    root, agents, pyproject, wf_dir = _fixture_repo(tmp_path, CLEAN_AGENTS)
    result = audit_agents_md(root, agents, pyproject, wf_dir)
    assert result.passed is True, f"Unexpected violations: {result.violations}"
    assert result.violations == ()
    assert result.line_count == 7


def test_dbc_preconditions_fail_closed_on_invalid_inputs(tmp_path: Path) -> None:
    root, agents, pyproject, wf_dir = _fixture_repo(tmp_path, "# AGENTS\n")
    with pytest.raises(ContractViolationError, match="agents_md_path does not exist"):
        audit_agents_md(root, root / "MISSING.md", pyproject, wf_dir)
    agents.write_text("   \n", encoding="utf-8")
    with pytest.raises(ContractViolationError, match="non-empty"):
        audit_agents_md(root, agents, pyproject, wf_dir)
    outside = tmp_path.parent / "outside_agents_6369.md"
    outside.write_text(CLEAN_AGENTS, encoding="utf-8")
    try:
        with pytest.raises(ContractViolationError, match="escapes repo_root"):
            audit_agents_md(root, outside, pyproject, wf_dir)
    finally:
        outside.unlink(missing_ok=True)
    agents.write_text("# AGENTS\nUse `ruff format .`.\n", encoding="utf-8")
    pyproject.write_text("[tool.ruff\nbroken", encoding="utf-8")
    with pytest.raises(ContractViolationError, match="DbC precondition failed"):
        audit_agents_md(root, agents, pyproject, wf_dir)
