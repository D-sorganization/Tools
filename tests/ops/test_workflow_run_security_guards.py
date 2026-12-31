"""Security contracts for agent workflows (Tools #4923, #4464, #4502).

* Every job in a workflow triggered by ``workflow_run`` must refuse to act on
  a run whose head repository is not this repository. ``workflow_run`` fires
  with the *base* repository's permissions and secrets even when the
  triggering run came from a fork PR, so a write-capable job (``contents:
  write`` / ``pull-requests: write``, or a reusable-workflow call whose callee
  has them) that checks out ``workflow_run.head_branch`` and pushes is the
  classic pwn-request. The guard is the documented
  ``github.event.workflow_run.head_repository.full_name == github.repository``.
* CodeQL must be enabled for python and javascript on PRs and on a schedule.
* The pip-audit step must not carry an undated/unexpired vulnerability ignore.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest
import yaml

from shared_scripts import fleet_hooks

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
SAME_REPO_GUARD = (
    "github.event.workflow_run.head_repository.full_name == github.repository"
)

# The only owner-approved pip-audit ignore right now: a time-bounded ignore for
# CVE-2026-137940 (transitive pillow 13.0.0, no upstream fix yet). The expiry
# cap is the authorised window; removal is tracked in a Tools issue.
PILLOW_TRANSITIVE_IGNORE = "CVE-2026-137940"
APPROVED_TEMPORARY_IGNORES = frozenset({PILLOW_TRANSITIVE_IGNORE})
PILLOW_IGNORE_ADDED = "2026-12-31"
PILLOW_IGNORE_EXPIRY_CAP = date(2027, 1, 14)
PILLOW_IGNORE_OWNER_DECISION = "owner decision, Barb 2026-12-22"
PILLOW_IGNORE_STATED_REASON = "transitive pillow 13.0.0, no upstream fix yet"
PILLOW_IGNORE_TRACKING_ISSUE = "Tools issue #6493"
DATE_TEXT = r"\d{4}-\d{2}-\d{2}"
MAX_IGNORE_WINDOW_DAYS = fleet_hooks.MAX_PIP_AUDIT_IGNORE_WINDOW_DAYS

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _load(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), path
    return data


def _triggers(workflow: dict) -> dict:
    on = workflow.get("on", workflow.get(True, {}))
    return on if isinstance(on, dict) else {}


def _workflow_run_workflows() -> list[Path]:
    return sorted(
        path
        for path in WORKFLOWS.glob("*.yml")
        if "workflow_run" in _triggers(_load(path))
    )


def test_workflow_run_workflows_are_the_known_set() -> None:
    """No ``workflow_run`` consumer is left in this repository.

    ``Jules-Control-Tower.yml`` and ``Jules-PR-AutoFix.yml`` - the two that the
    guard above was written for - were retired by the Jules retirement campaign
    (Repository_Management#1483). The contract is kept, not deleted: any new
    ``workflow_run`` workflow must carry the same-repository guard on every job
    (enforced by the parametrized test below) and must be added here
    deliberately.
    """
    names = {path.name for path in _workflow_run_workflows()}
    assert names == set(), (
        "new workflow_run consumer: extend the guard and this list deliberately"
    )


@pytest.mark.parametrize("path", _workflow_run_workflows(), ids=lambda p: p.name)
def test_every_job_of_a_workflow_run_workflow_carries_the_same_repo_guard(
    path: Path,
) -> None:
    workflow = _load(path)
    for job_id, job in workflow["jobs"].items():
        condition = str(job.get("if", ""))
        assert SAME_REPO_GUARD in condition, (
            f"{path.name}: job {job_id!r} runs on workflow_run without the "
            f"same-repository guard ({SAME_REPO_GUARD})"
        )


def test_codeql_is_enabled_for_python_and_javascript() -> None:
    assert not (WORKFLOWS / "codeql-analysis.yml.disabled").exists()
    workflow = _load(WORKFLOWS / "codeql-analysis.yml")
    triggers = _triggers(workflow)
    assert "pull_request" in triggers
    assert "schedule" in triggers
    analyze = workflow["jobs"]["analyze"]
    assert analyze["strategy"]["matrix"]["language"] == [
        "python",
        "javascript-typescript",
    ]
    assert analyze["permissions"]["security-events"] == "write"
    uses = [str(step.get("uses", "")) for step in analyze["steps"]]
    assert any(u.startswith("github/codeql-action/init@") for u in uses)
    assert any(u.startswith("github/codeql-action/analyze@") for u in uses)
    assert "timeout-minutes" in analyze


def test_codeql_weekly_schedule_uses_github_hosted_runner() -> None:
    workflow = _load(WORKFLOWS / "codeql-analysis.yml")
    runs_on = str(workflow["jobs"]["analyze"]["runs-on"])
    assert "schedule" in runs_on
    assert "ubuntu-latest" in runs_on
    assert "d-sorg-fleet" in runs_on


def _pip_audit_step_text() -> str:
    text = (WORKFLOWS / "ci-standard.yml").read_text(encoding="utf-8")
    return text.split("- name: Security Scan (pip-audit)", maxsplit=1)[1].split(
        "- name:", maxsplit=1
    )[0]


def _pip_audit_command_lines(step: str) -> str:
    # Only real command lines count; the step comment documents the rule and
    # spells the flag out.
    return "\n".join(
        line for line in step.splitlines() if not line.strip().startswith("#")
    )


def _pip_audit_ignores(step: str) -> list[str]:
    return [entry.vuln_id for entry in fleet_hooks.parse_pip_audit_ignores(step)]


def _pip_audit_ignore_dates(step: str, vuln: str) -> tuple[str, str]:
    """Return (added, expires) parsed from the single-source validator."""
    for entry in fleet_hooks.parse_pip_audit_ignores(step):
        if entry.vuln_id == vuln:
            return entry.added.isoformat(), entry.expires.isoformat()
    raise AssertionError(f"{vuln}: ignore entry not found")


def _pip_audit_ignore_block(step: str, vuln: str) -> list[str]:
    """Return comment lines from *vuln*'s dated line to the block's end."""
    for entry in fleet_hooks.parse_pip_audit_ignores(step):
        if entry.vuln_id == vuln:
            dated = re.compile(rf"{re.escape(vuln)}.*(added|since|dated)\s+{DATE_TEXT}")
            start = next(
                (i for i, line in enumerate(entry.comment_block) if dated.search(line)),
                0,
            )
            return list(entry.comment_block[start:])
    raise AssertionError(f"{vuln}: ignore needs a dated justification line")


def _ignore_window_violations(step: str, today: date) -> list[str]:
    """Return one message per ignore in *step* that is outside its window."""
    return fleet_hooks.pip_audit_ignore_violations(step, today)


def test_pip_audit_ignores_carry_a_dated_justification_and_expiry() -> None:
    step = _pip_audit_step_text()
    for vuln in _pip_audit_ignores(step):
        dated = re.search(
            rf"{re.escape(vuln)}.*(added|since|dated)\s+20\d\d-\d\d-\d\d",
            step,
            re.IGNORECASE,
        )
        assert dated, f"{vuln}: pip-audit ignore needs a dated justification comment"
        expiry = re.search(
            rf"{re.escape(vuln)}.*(expires?|until)\s+20\d\d-\d\d-\d\d",
            step,
            re.IGNORECASE,
        )
        assert expiry, f"{vuln}: pip-audit ignore needs an expiry date"


def test_pillow_cve_ignore_exists_with_expiry_and_reason() -> None:
    """The owner-approved CVE-2026-137940 ignore is present and documented."""
    step = _pip_audit_step_text()
    assert PILLOW_TRANSITIVE_IGNORE in _pip_audit_ignores(step), (
        f"{PILLOW_TRANSITIVE_IGNORE} must be ignored via --ignore-vuln in the "
        "pip-audit step (transitive pillow 13.0.0, no upstream fix yet)"
    )
    added, expires = _pip_audit_ignore_dates(step, PILLOW_TRANSITIVE_IGNORE)
    assert added == PILLOW_IGNORE_ADDED
    assert expires
    block = _pip_audit_ignore_block(step, PILLOW_TRANSITIVE_IGNORE)
    assert re.match(r"\s*#\s*Reason:\s*\S", block[1] if len(block) > 1 else ""), (
        f"{PILLOW_TRANSITIVE_IGNORE}: the dated line must be followed by a "
        "'# Reason:' line"
    )
    assert re.search(r"(/Tools/issues/\d+|Tools issue #\d+)", "\n".join(block)), (
        f"{PILLOW_TRANSITIVE_IGNORE}: ignore must cite its tracking issue"
    )


def test_pillow_cve_ignore_is_time_bounded_and_expires() -> None:
    """The ignore must expire inside the authorised window.

    This test intentionally goes red once the expiry date passes while the
    ignore is still in place: that is the removal deadline for the linked
    tracking issue, not a flake to extend.
    """
    step = _pip_audit_step_text()
    _added, expires_text = _pip_audit_ignore_dates(step, PILLOW_TRANSITIVE_IGNORE)
    expires = date.fromisoformat(expires_text)
    assert expires <= PILLOW_IGNORE_EXPIRY_CAP, (
        f"{PILLOW_TRANSITIVE_IGNORE}: expiry {expires} exceeds the authorised "
        f"window (must be on or before {PILLOW_IGNORE_EXPIRY_CAP})"
    )
    assert expires >= date.today(), (
        f"{PILLOW_TRANSITIVE_IGNORE}: ignore expired on {expires} and must be "
        "removed once pillow ships a patched release (see the tracking issue)"
    )


def test_no_broad_or_permanent_pip_audit_ignore() -> None:
    """Only the approved per-CVE ignores exist; the audit itself stays enforced."""
    step = _pip_audit_step_text()
    ignores = _pip_audit_ignores(step)
    assert len(ignores) == len(set(ignores)), "duplicate --ignore-vuln entries"
    for vuln in ignores:
        assert re.fullmatch(
            r"CVE-\d{4}-\d{4,7}|GHSA-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4}", vuln
        ), f"{vuln}: only concrete CVE/GHSA ids may be ignored (no wildcards)"
    unapproved = sorted(set(ignores) - APPROVED_TEMPORARY_IGNORES)
    assert not unapproved, f"unapproved pip-audit ignores: {unapproved}"
    command_lines = _pip_audit_command_lines(step)
    assert "python -m pip_audit -r requirements.txt" in command_lines, (
        "the pip-audit dependency scan must remain executed, not bypassed"
    )
    assert "|| true" not in command_lines, "pip-audit failure must not be swallowed"


def _synthetic_step(added: str, expires: str, vuln: str = "CVE-2030-0001") -> str:
    return (
        f"          # {vuln}: added {added}, expires {expires} (demo).\n"
        f"          python -m pip_audit -r requirements.txt --ignore-vuln {vuln}\n"
    )


@pytest.mark.parametrize(
    ("added", "expires", "today", "expected"),
    [
        ("2030-01-01", "2030-01-15", date(2030, 1, 15), None),
        ("2030-01-01", "2030-01-15", date(2030, 1, 16), "expired"),
        ("2030-01-01", "2030-01-16", date(2030, 1, 2), "window"),
        ("2030-01-10", "2030-01-09", date(2030, 1, 2), "window"),
        ("2030-13-01", "2030-01-09", date(2030, 1, 2), "invalid date"),
    ],
)
def test_ignore_window_guard_applies_to_any_advisory(
    added: str, expires: str, today: date, expected: str | None
) -> None:
    violations = _ignore_window_violations(_synthetic_step(added, expires), today)
    if expected is None:
        assert violations == []
    else:
        assert len(violations) == 1 and expected in violations[0]


def test_live_pip_audit_ignores_are_inside_their_window() -> None:
    """Outlives the CVE-specific tests: applies to whatever is ignored next."""
    assert _ignore_window_violations(_pip_audit_step_text(), date.today()) == []


def test_local_hook_mirrors_the_workflow_ignores() -> None:
    hook_ids = fleet_hooks._ci_pip_audit_ignores()
    assert hook_ids == _pip_audit_ignores(_pip_audit_step_text())


def test_pillow_ignore_justification_ties_to_documented_owner_decision() -> None:
    """The CVE-2026-137940 waiver is tied to the documented owner decision."""
    entries = fleet_hooks.load_ci_pip_audit_ignores(REPO_ROOT, today=date.today())
    assert len(entries) == 1
    entry = entries[0]
    block_text = "\n".join(entry.comment_block)
    assert entry.vuln_id == PILLOW_TRANSITIVE_IGNORE
    assert entry.added == date.fromisoformat(PILLOW_IGNORE_ADDED)
    assert entry.expires == PILLOW_IGNORE_EXPIRY_CAP
    assert PILLOW_IGNORE_OWNER_DECISION in block_text
    assert PILLOW_IGNORE_STATED_REASON in entry.reason
    assert PILLOW_IGNORE_TRACKING_ISSUE in block_text
    with pytest.raises(fleet_hooks.PipAuditIgnoreError, match="expired"):
        fleet_hooks.load_ci_pip_audit_ignores(REPO_ROOT, today=date(2027, 1, 15))


@pytest.mark.parametrize(
    "comment_line",
    [
        "",
        "          # CVE-2030-0001: temporary waiver\n",
        "          # CVE-2030-0001: added 2030-01-01\n",
        "          # CVE-2030-0001: expires 2030-01-15\n",
    ],
    ids=["no-comment", "undated", "missing-expiry", "missing-added"],
)
def test_missing_or_undated_pip_audit_ignore_justification_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, comment_line: str
) -> None:
    """Any pip-audit ignore lacking a dated justification and expiry is refused."""
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    cmd = (
        "          python -m pip_audit -r requirements.txt "
        "--ignore-vuln CVE-2030-0001\n"
    )
    (workflows / "ci-standard.yml").write_text(
        f"      - name: Security Scan (pip-audit)\n        run: |\n{comment_line}{cmd}",
        encoding="utf-8",
    )
    monkeypatch.setattr(fleet_hooks, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="justification|undated|dated"):
        fleet_hooks._ci_pip_audit_ignores()
