"""The local dependency audit mirrors only the CI pip-audit step's ignores."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest

from shared_scripts import fleet_hooks

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _write_workflow(root: Path, text: str) -> None:
    workflows = root / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "ci-standard.yml").write_text(text, encoding="utf-8")


def test_committed_workflow_declares_only_the_approved_ignore() -> None:
    assert fleet_hooks._ci_pip_audit_ignores() == ["CVE-2026-137940"]


def test_ignores_outside_the_pip_audit_step_are_not_mirrored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_workflow(
        tmp_path,
        "      - name: Other Scan\n"
        "        run: tool --ignore-vuln CVE-2020-9999\n"
        "      - name: Security Scan (pip-audit)\n"
        "        run: |\n"
        "          # --ignore-vuln CVE-2020-1111\n"
        "          python -m pip_audit -r requirements.txt\n"
        "      - name: Later Scan\n"
        "        run: tool --ignore-vuln CVE-2020-8888\n",
    )
    monkeypatch.setattr(fleet_hooks, "ROOT", tmp_path)

    assert fleet_hooks._ci_pip_audit_ignores() == []


def test_missing_pip_audit_step_yields_no_ignores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_workflow(tmp_path, "run: tool --ignore-vuln CVE-2020-9999\n")
    monkeypatch.setattr(fleet_hooks, "ROOT", tmp_path)

    assert fleet_hooks._ci_pip_audit_ignores() == []


def test_undated_ignore_in_pip_audit_step_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = "      - name: Security Scan (pip-audit)\n        run: |\n"
    flag = (
        "          python -m pip_audit -r requirements.txt"
        " --ignore-vuln CVE-2030-0001\n"
    )
    _write_workflow(tmp_path, step + flag)
    monkeypatch.setattr(fleet_hooks, "ROOT", tmp_path)
    with pytest.raises(fleet_hooks.PipAuditIgnoreError, match="missing or undated"):
        fleet_hooks._ci_pip_audit_ignores()


def test_check_dependency_audit_refuses_undated_or_expired_ignore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse
    import shutil

    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    _write_workflow(
        tmp_path,
        "      - name: Security Scan (pip-audit)\n        run: |\n"
        "          # CVE-2020-0001: added 2020-01-01, expires 2020-01-10.\n"
        "          python -m pip_audit -r requirements.txt"
        " --ignore-vuln CVE-2020-0001\n",
    )
    monkeypatch.setattr(fleet_hooks, "ROOT", tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/pip-audit")
    monkeypatch.setattr(
        fleet_hooks, "_run", lambda *_a, **_k: pytest.fail("pip-audit must not run")
    )
    assert fleet_hooks.check_dependency_audit(argparse.Namespace(warn_only=False)) == 1


_VALID_STEP = (
    "# CVE-2026-137940: added 2026-12-20, expires 2026-12-30.\n"
    "# Reason: transitive pillow 13.0.0, no upstream fix yet.\n"
    "run: pip-audit --ignore-vuln CVE-2026-137940\n"
)


@pytest.mark.parametrize(
    "bad_window",
    [True, False, 13.5, "14", None, float("nan"), float("inf"), -1],
)
def test_parse_rejects_non_integer_or_negative_window(bad_window: object) -> None:
    with pytest.raises(ValueError, match="max_window_days"):
        fleet_hooks.parse_pip_audit_ignores(
            _VALID_STEP,
            today=date(2026, 12, 25),
            max_window_days=bad_window,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="max_window_days"):
        fleet_hooks.pip_audit_ignore_violations(
            _VALID_STEP,
            date(2026, 12, 25),
            max_window_days=bad_window,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "bad_today",
    ["2026-12-25", True, 20261225, datetime(2026, 12, 25, 12, 0)],
)
def test_parse_rejects_non_date_today(bad_today: object) -> None:
    with pytest.raises(ValueError, match="today"):
        fleet_hooks.parse_pip_audit_ignores(
            _VALID_STEP,
            today=bad_today,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="today"):
        fleet_hooks.pip_audit_ignore_violations(
            _VALID_STEP,
            bad_today,  # type: ignore[arg-type]
        )


def test_future_dated_ignore_is_refused() -> None:
    step = (
        "# CVE-2026-137940: added 2027-01-01, expires 2027-01-05.\n"
        "# Reason: not yet added.\n"
        "run: pip-audit --ignore-vuln CVE-2026-137940\n"
    )
    with pytest.raises(fleet_hooks.PipAuditIgnoreError, match="future|not yet|added"):
        fleet_hooks.parse_pip_audit_ignores(step, today=date(2026, 12, 25))
    violations = fleet_hooks.pip_audit_ignore_violations(step, date(2026, 12, 25))
    assert len(violations) == 1


def test_equals_form_ignore_flag_is_parsed_and_validated() -> None:
    step = _VALID_STEP.replace(
        "--ignore-vuln CVE-2026-137940", "--ignore-vuln=CVE-2026-137940"
    )
    entries = fleet_hooks.parse_pip_audit_ignores(step, today=date(2026, 12, 25))
    assert [entry.vuln_id for entry in entries] == ["CVE-2026-137940"]
    assert fleet_hooks.pip_audit_ignore_violations(step, date(2026, 12, 25)) == []
