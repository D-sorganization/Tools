"""The local dependency audit mirrors only the CI pip-audit step's ignores."""

from __future__ import annotations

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
