"""Contract tests ensuring CI runs tests/web/wscg_explorer/*.test.ts (#6415)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "wscg-explorer-tests.yml"
WSCG_TEST_DIR = REPO_ROOT / "tests" / "web" / "wscg_explorer"


def _load_workflow() -> dict[str, Any]:
    assert WORKFLOW_PATH.is_file(), (
        f"missing CI workflow {WORKFLOW_PATH.relative_to(REPO_ROOT)} "
        "for tests/web/wscg_explorer/*.test.ts"
    )
    data = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _triggers(data: dict[str, Any]) -> dict[str, Any]:
    raw: dict[Any, Any] = data
    return raw.get("on") or raw.get(True) or {}


def test_wscg_explorer_test_files_exist() -> None:
    """At least one *.test.ts file exists under tests/web/wscg_explorer."""
    tests = sorted(WSCG_TEST_DIR.glob("*.test.ts"))
    assert tests, "expected at least one *.test.ts under tests/web/wscg_explorer"


def test_wscg_workflow_triggers_on_wscg_paths() -> None:
    """Workflow runs on PRs and main pushes touching WSCG Explorer sources/tests."""
    data = _load_workflow()
    triggers = _triggers(data)
    for event in ("pull_request", "push"):
        assert event in triggers, f"missing {event} trigger"
        paths = triggers[event].get("paths", [])
        for required in (
            "src/web/wscg_explorer/**",
            "tests/web/wscg_explorer/**",
            "tests/fixtures/wscg_explorer/**",
        ):
            assert required in paths, f"{event}.paths missing {required!r}"
    assert "workflow_dispatch" in triggers


def test_wscg_workflow_runs_vitest_from_repo_root_with_locked_install() -> None:
    """Workflow uses locked npm ci and runs vitest on tests/web/wscg_explorer."""
    data = _load_workflow()
    assert data.get("permissions") == {"contents": "read"}
    jobs = data.get("jobs", {})
    assert jobs, "workflow defines no jobs"
    scripts: list[str] = []
    for job in jobs.values():
        assert "working-directory" not in job.get("defaults", {}).get("run", {}), (
            "wscg tests resolve fixtures from repo root"
        )
        for step in job.get("steps", []):
            if "run" in step:
                scripts.append(str(step["run"]))
    combined = "\n".join(scripts)
    assert "npm ci" in combined, "must use locked npm ci"
    assert "vitest run tests/web/wscg_explorer" in combined, (
        "must execute vitest run tests/web/wscg_explorer"
    )
