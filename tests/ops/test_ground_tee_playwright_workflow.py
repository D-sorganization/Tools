from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "rate-of-closure-visual-evidence.yml"
JOB_NAME = "ground-tee-playwright"


def _load_job() -> dict[str, Any]:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return cast(dict[str, Any], workflow["jobs"][JOB_NAME])


def test_setup_node_does_not_save_npm_cache_in_post_run() -> None:
    """Post-run cache save at ~0.1 MB/s consumed the 20-min job timeout.

    Regression: PR 6457 run 50570158270 passed all 75 Playwright tests
    but was cancelled (``The operation was canceled``) during
    ``Post Run actions/setup-node@v6`` cache upload, failing the job.
    """
    setup_steps = [
        step
        for step in _load_job()["steps"]
        if step.get("uses", "").startswith("actions/setup-node")
    ]

    assert len(setup_steps) == 1
    assert "cache" not in setup_steps[0].get("with", {})


def test_job_keeps_workspace_local_npm_cache_dir() -> None:
    job = _load_job()

    assert job["env"]["NPM_CONFIG_CACHE"].endswith("/.npm-cache")
    assert int(job["timeout-minutes"]) >= 20
