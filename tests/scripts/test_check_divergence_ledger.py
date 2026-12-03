"""Contracts for the divergence ledger and its paired-PR gate (Tools #4915)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import check_divergence_ledger as mod

ROOT = Path(__file__).resolve().parents[2]


def _ledger(rows: list[dict[str, object]]) -> dict[str, object]:
    return {
        "schema_version": mod.SCHEMA_VERSION,
        "title": "t",
        "updated": "2026-09-03",
        "pins": {"tools": "a", "upstreamdrift": "b"},
        "rulings": {},
        "gate": {"rule": "r"},
        "rows": rows,
    }


def _row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "module": "package:ai",
        "tools_path": "src/shared/python/ai",
        "ud_path": "src/shared/python/ai",
        "ruling": "deferred",
        "owner": "seam epic",
        "source_issue": "UpstreamDrift#9406",
        "target_pr": None,
        "status": "pending-inventory",
        "rulings": [],
        "inventory": None,
        "notes": "n",
    }
    base.update(overrides)
    return base


def test_repository_ledger_loads_and_markdown_is_fresh() -> None:
    document = mod.load_ledger(mod.LEDGER_PATH)
    rows = mod.rows_of(document)
    assert len(rows) >= 60
    modules = {row["module"] for row in rows}
    assert "package:launch_monitor" in modules
    assert "package:sidekick" in modules
    assert "rate_of_closure/player_covariation.py" in modules
    d_refs = {
        ref
        for row in rows
        for ref in (
            row["rulings"] if isinstance(row["rulings"], (list, tuple, set)) else []
        )
    }
    assert {"D1", "D15", "D17", "D22", "D23", "D30"} <= d_refs
    assert mod.main(["--check"]) == 0


def test_repository_handoff_points_at_the_ledger() -> None:
    handoff = (ROOT / "AGENT_HANDOFF.md").read_text(encoding="utf-8")
    assert "docs/shared/divergence_ledger.v1.json" in handoff


def test_load_rejects_bad_ruling(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(_ledger([_row(ruling="maybe")])), encoding="utf-8")
    with pytest.raises(mod.LedgerError, match="ruling"):
        mod.load_ledger(path)


def test_gate_ignores_unledgered_files() -> None:
    code, lines = mod.gate(_ledger([_row()]), ["src/other/x.py"], body="")
    assert code == 0
    assert "no ledgered module touched" in lines[0]


def test_gate_requires_pair_for_deferred_row() -> None:
    code, lines = mod.gate(_ledger([_row()]), ["src/shared/python/ai/x.py"], body="")
    assert code == 1
    assert any("UD-PAIR" in line for line in lines)


def test_gate_accepts_pair_reference() -> None:
    body = "Closes #1\n\nUD-PAIR: D-sorganization/UpstreamDrift#9432\n"
    code, _lines = mod.gate(_ledger([_row()]), ["src/shared/python/ai/x.py"], body)
    assert code == 0


def test_calc_backend_mcp_paths_require_ud_pair_in_pr_body() -> None:
    """package:calc_backend is deferred; MCP/agent_api edits need UD-PAIR (#6053)."""
    document = mod.load_ledger()
    touched = [
        "src/shared/python/calc_backend/agent_api.py",
        "src/shared/python/calc_backend/mcp_server.py",
    ]
    code, lines = mod.gate(document, touched, body="")
    assert code == 1
    assert any("package:calc_backend" in line for line in lines)
    paired = "UD-PAIR: D-sorganization/UpstreamDrift#14976\n"
    code, lines = mod.gate(document, touched, body=paired)
    assert code == 0
    assert any("paired UpstreamDrift PR #14976" in line for line in lines)


def test_calc_backend_syngas_compression_router_needs_no_ud_pair() -> None:
    """#6189 edits a REST router that has never existed in UpstreamDrift; the
    file-level row exempts it without weakening the deferred package row."""
    document = mod.load_ledger()
    router = "src/shared/python/calc_backend/routers/syngas_compression.py"
    code, _lines = mod.gate(document, [router], body="")
    assert code == 0
    code, lines = mod.gate(
        document, [router, "src/shared/python/calc_backend/agent_api.py"], body=""
    )
    assert code == 1
    assert any("agent_api.py" in line for line in lines)
    assert not any("syngas_compression.py" in line for line in lines)


def test_calc_backend_syngas_compression_router_row_is_evidence_bearing() -> None:
    rows = {row["module"]: row for row in mod.rows_of(mod.load_ledger())}
    row = rows["calc_backend/routers/syngas_compression.py"]
    assert row["ud_path"] is None
    assert row["ruling"] == "tools-canonical"
    assert row["status"] == "tools-only"
    inventory = row["inventory"]
    assert isinstance(inventory, dict)
    assert inventory["overlap"] == 0
    assert "UpstreamDrift" in str(row["notes"])


@pytest.mark.parametrize(
    "overrides",
    [{"ruling": "tools-canonical"}, {"status": "ud-copy-deleted"}],
)
def test_gate_exempts_tools_canonical_and_deleted_copies(
    overrides: dict[str, object],
) -> None:
    code, _lines = mod.gate(
        _ledger([_row(**overrides)]), ["src/shared/python/ai/x.py"], body=""
    )
    assert code == 0


RETIRED_IN_UPSTREAMDRIFT_9569 = (
    "package:codemap",
    "package:compatibility.py",
    "package:cors.py",
    "package:plot_engine",
    "package:programmatic_pid",
    "package:rotation_transforms",
    "package:tests",
    "package:upstream_drift_tools",
)


def test_load_rejects_ud_copy_deleted_without_citation(tmp_path: Path) -> None:
    """The pair exemption must not be claimable without evidence of the retirement."""
    path = tmp_path / "ledger.json"
    path.write_text(
        json.dumps(_ledger([_row(status="ud-copy-deleted", notes="gone")])),
        encoding="utf-8",
    )
    with pytest.raises(mod.LedgerError, match="ud-copy-deleted"):
        mod.load_ledger(path)


@pytest.mark.parametrize(
    "notes",
    [
        "UD copy retired by UpstreamDrift#9569",
        "ADR-0048 Option 1 moved the vendored copy out of UD",
    ],
)
def test_load_accepts_ud_copy_deleted_with_citation(tmp_path: Path, notes: str) -> None:
    path = tmp_path / "ledger.json"
    path.write_text(
        json.dumps(_ledger([_row(status="ud-copy-deleted", notes=notes)])),
        encoding="utf-8",
    )
    rows = mod.rows_of(mod.load_ledger(path))
    assert rows[0]["status"] == "ud-copy-deleted"


def test_repository_ledger_marks_retired_ud_copies_deleted() -> None:
    """UpstreamDrift#9569 retired these copies, so the rows are no longer pending."""
    rows = {row["module"]: row for row in mod.rows_of(mod.load_ledger())}
    for module in RETIRED_IN_UPSTREAMDRIFT_9569:
        assert module in rows, f"{module} disappeared from the ledger"
        assert rows[module]["status"] == "ud-copy-deleted", module
        assert mod.RETIREMENT_CITATION.search(str(rows[module]["notes"])), module


def test_gate_exempts_retired_plot_engine_edit_without_pair() -> None:
    """A Tools-side edit to a retired shadow package needs no UD pair."""
    document = mod.load_ledger()
    code, lines = mod.gate(
        document, ["src/shared/python/plot_engine/trendline.py"], body=""
    )
    assert code == 0, lines
    assert any("no pair needed" in line for line in lines)


def test_gate_does_not_enforce_outside_pull_requests() -> None:
    code, lines = mod.gate(_ledger([_row()]), ["src/shared/python/ai/x.py"], None)
    assert code == 0
    assert any("not a pull_request" in line for line in lines)


def test_most_specific_row_governs() -> None:
    rows = [
        _row(),
        _row(
            module="ai/special.py",
            tools_path="src/shared/python/ai/special.py",
            ruling="tools-canonical",
            status="in-sync",
        ),
    ]
    code, _ = mod.gate(_ledger(rows), ["src/shared/python/ai/special.py"], body="")
    assert code == 0
    code, _ = mod.gate(_ledger(rows), ["src/shared/python/ai/other.py"], body="")
    assert code == 1


def test_pr_body_from_event(tmp_path: Path) -> None:
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"body": "UD-PAIR: x"}}))
    assert mod.pr_body_from_event(str(event)) == "UD-PAIR: x"
    assert mod.pr_body_from_event(None) is None
    event.write_text(json.dumps({"ref": "refs/heads/main"}))
    assert mod.pr_body_from_event(str(event)) is None


# -- Live PR body (stale event payload on re-run) -----------------------------
# ci-standard triggers on opened/synchronize/reopened only, and a job re-run
# replays the original event payload. A ``UD-PAIR:`` line added to the PR body
# after the push was therefore invisible to the gate until the next commit.
# The workflow now fetches the live body and hands it over via --body-file.

_WORKFLOW = ROOT / ".github" / "workflows" / "ci-standard.yml"


def _event(tmp_path: Path, body: str) -> Path:
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"body": body}}))
    return event


def test_resolve_pr_body_prefers_live_body_file(tmp_path: Path) -> None:
    live = tmp_path / "body.md"
    live.write_text("UD-PAIR: D-sorganization/UpstreamDrift#1", encoding="utf-8")
    event = _event(tmp_path, "stale body without a pair")
    assert mod.resolve_pr_body(live, str(event)) == live.read_text(encoding="utf-8")


def test_resolve_pr_body_falls_back_to_event_payload(tmp_path: Path) -> None:
    event = _event(tmp_path, "UD-PAIR: x")
    assert mod.resolve_pr_body(None, str(event)) == "UD-PAIR: x"
    assert mod.resolve_pr_body(tmp_path / "missing.md", str(event)) == "UD-PAIR: x"
    assert mod.resolve_pr_body(None, None) is None


def test_empty_live_body_still_enforces_the_pair_rule(tmp_path: Path) -> None:
    live = tmp_path / "body.md"
    live.write_text("", encoding="utf-8")
    event = _event(tmp_path, "UD-PAIR: D-sorganization/UpstreamDrift#1")
    # An emptied body is a real pull_request body, not "no PR": it must not
    # silently fall back to an older payload that still carried a pair line.
    assert mod.resolve_pr_body(live, str(event)) == ""


def test_main_uses_live_body_over_stale_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps(_ledger([_row()])), encoding="utf-8")
    monkeypatch.setattr(
        mod, "changed_files", lambda *_a, **_k: ["src/shared/python/ai/x.py"]
    )
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(_event(tmp_path, "no pair yet")))
    assert mod.main(["--ledger", str(ledger)]) == 1
    live = tmp_path / "body.md"
    live.write_text("UD-PAIR: D-sorganization/UpstreamDrift#42", encoding="utf-8")
    assert mod.main(["--ledger", str(ledger), "--body-file", str(live)]) == 0


def test_failure_message_says_to_rerun_after_editing_the_body() -> None:
    code, lines = mod.gate(_ledger([_row()]), ["src/shared/python/ai/x.py"], "")
    assert code == 1
    assert any("re-run" in line for line in lines), lines


def test_workflow_gate_reads_the_live_pr_body() -> None:
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))
    job = workflow["jobs"]["divergence-ledger-gate"]
    assert job["permissions"] == {"contents": "read", "pull-requests": "read"}
    script = "\n".join(step.get("run", "") for step in job["steps"])
    assert "gh api" in script and "/pulls/" in script
    assert "--body-file" in script
