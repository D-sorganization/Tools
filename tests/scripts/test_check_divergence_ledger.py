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


@pytest.mark.parametrize(
    "touched",
    [
        "src/shared/python/calc_backend/mcp_server.py",
        "src/shared/python/calc_backend/app.py",
        "src/shared/python/calc_backend/registry/catalog.py",
        "src/shared/python/calc_backend/routers/flow_rate.py",
    ],
)
def test_calc_backend_paths_need_no_ud_pair(touched: str) -> None:
    """package:calc_backend is tools-canonical since Tools#6324 (2026-12-10).

    Calc_backend edits, including mcp_server.py, pass the gate without
    UD-PAIR; this supersedes the former split ruling (#6053).
    """
    document = mod.load_ledger()
    code, lines = mod.gate(document, [touched], body="")
    assert code == 0, lines
    assert any("no pair needed" in line for line in lines)


def test_calc_backend_package_row_records_tools_canonical_ruling() -> None:
    """The package row records Dieter's 2026-12-10 ruling (Tools#6324)."""
    rows = {row["module"]: row for row in mod.rows_of(mod.load_ledger())}
    row = rows["package:calc_backend"]
    assert row["ruling"] == "tools-canonical"
    assert row["status"] == "tools-only"
    notes = str(row["notes"])
    assert "2026-12-10" in notes
    assert "Tools#6324" in notes
    assert "UpstreamDrift#16497" in notes


def test_calc_backend_syngas_compression_router_needs_no_ud_pair() -> None:
    """#6189 edits a REST router that has never existed in UpstreamDrift; the
    file-level row exempts it, and the package row is tools-canonical (#6324)
    so a mixed calc_backend diff needs no UD-PAIR either."""
    document = mod.load_ledger()
    router = "src/shared/python/calc_backend/routers/syngas_compression.py"
    code, _lines = mod.gate(document, [router], body="")
    assert code == 0
    code, _lines = mod.gate(
        document, [router, "src/shared/python/calc_backend/app.py"], body=""
    )
    assert code == 0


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


def test_calc_backend_agent_api_needs_no_ud_pair() -> None:
    """#6235 edits agent_api.py, which has no UpstreamDrift copy or history, so
    no paired UpstreamDrift PR can carry the change; the file-level row says so,
    and the package row is tools-canonical (#6324) for mixed diffs."""
    document = mod.load_ledger()
    agent_api = "src/shared/python/calc_backend/agent_api.py"
    code, lines = mod.gate(document, [agent_api], body="")
    assert code == 0, lines
    code, _lines = mod.gate(
        document, [agent_api, "src/shared/python/calc_backend/app.py"], body=""
    )
    assert code == 0


def test_calc_backend_pressure_drop_v2_catalog_needs_no_ud_pair() -> None:
    """#6159 adds catalog metadata that has never existed in UpstreamDrift.

    The file-level row exempts that module only. Edits to app.py still fall
    through to the deferred package:calc_backend row and need a real pair.
    """
    document = mod.load_ledger()
    catalog = "src/shared/python/calc_backend/registry/catalog_pressure_drop_v2.py"
    code, lines = mod.gate(document, [catalog], body="")
    assert code == 0, lines
    code, lines = mod.gate(
        document, [catalog, "src/shared/python/calc_backend/app.py"], body=""
    )
    assert code == 1
    assert any("app.py" in line for line in lines)
    assert not any("catalog_pressure_drop_v2.py" in line for line in lines)


def test_calc_backend_pressure_drop_v2_catalog_row_is_evidence_bearing() -> None:
    rows = {row["module"]: row for row in mod.rows_of(mod.load_ledger())}
    row = rows["calc_backend/registry/catalog_pressure_drop_v2.py"]
    assert row["ud_path"] is None
    assert row["ruling"] == "tools-canonical"
    assert row["status"] == "tools-only"
    inventory = row["inventory"]
    assert isinstance(inventory, dict)
    assert inventory["overlap"] == 0
    notes = str(row["notes"])
    ud_main_sha = "3123d4af21582b39a4d1b858cc73d8e374815b31"  # pragma: allowlist secret
    assert ud_main_sha in notes
    assert "no commit history" in notes


def test_calc_backend_agent_api_row_is_evidence_bearing() -> None:
    rows = {row["module"]: row for row in mod.rows_of(mod.load_ledger())}
    row = rows["calc_backend/agent_api.py"]
    assert row["ud_path"] is None
    assert row["ruling"] == "tools-canonical"
    assert row["status"] == "tools-only"
    inventory = row["inventory"]
    assert isinstance(inventory, dict)
    assert inventory["overlap"] == 0
    notes = str(row["notes"])
    ud_main_sha = "5cc5a27deb212bbb59f6b8cf65a3136f25b8ce3f"  # pragma: allowlist secret
    assert ud_main_sha in notes
    assert "no commit history" in notes


_ELECTRODE_PATHS = (
    "src/shared/python/calc_backend/contracts/electrode_advancement.py",
    "src/shared/python/calc_backend/routers/electrode_advancement.py",
)


def test_calc_backend_electrode_paths_need_no_ud_pair() -> None:
    """#6160 adds electrode files that have no UpstreamDrift copy or history.

    A stale historical UD-PAIR must not be what exempts them. The file-level
    rows do, and app.py is exempt via the tools-canonical package row (#6324).
    """
    document = mod.load_ledger()
    code, lines = mod.gate(document, list(_ELECTRODE_PATHS), body="")
    assert code == 0, lines
    code, _lines = mod.gate(
        document,
        [*_ELECTRODE_PATHS, "src/shared/python/calc_backend/app.py"],
        body="",
    )
    assert code == 0


def test_calc_backend_electrode_rows_cite_current_upstreamdrift_tree() -> None:
    rows = {row["module"]: row for row in mod.rows_of(mod.load_ledger())}
    ud_main_sha = "e16ed5bbcf50d9a2b706d1e98fc5a7d0addab796"  # pragma: allowlist secret
    for module in (
        "calc_backend/contracts/electrode_advancement.py",
        "calc_backend/routers/electrode_advancement.py",
    ):
        row = rows[module]
        assert row["ud_path"] is None
        assert row["ruling"] == "tools-canonical"
        assert row["status"] == "tools-only"
        inventory = row["inventory"]
        assert isinstance(inventory, dict)
        assert inventory["overlap"] == 0
        assert inventory["tools_only"] == 1
        notes = str(row["notes"])
        assert ud_main_sha in notes
        assert "no commit history" in notes
        assert "14976" not in notes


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


def test_missing_pair_tells_author_to_rerun_after_editing_body() -> None:
    """A UD-PAIR edit is visible on re-run; the failure must say so (#6242)."""
    code, lines = mod.gate(
        _ledger([_row()]), ["src/shared/python/ai/x.py"], body="no pair yet"
    )
    assert code == 1
    report = "\n".join(lines)
    assert "UD-PAIR: D-sorganization/UpstreamDrift#N" in report
    assert "re-run this job" in report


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


# --- Live PR body (re-runs replay a frozen event payload) ----------------------
#
# GitHub re-runs a pull_request job with the payload captured when the run was
# first triggered, and this workflow does not trigger on ``edited``. A body that
# gained a genuine ``UD-PAIR:`` line after the last push therefore failed the
# gate forever (observed on Tools #6236). The gate now reads the live body.


def _pr_event(tmp_path: Path, body: str | None, number: int = 6236) -> str:
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps({"pull_request": {"number": number, "body": body}}),
        encoding="utf-8",
    )
    return str(event)


_LIVE_ENV = {
    "GITHUB_REPOSITORY": "D-sorganization/Tools",
    "GITHUB_TOKEN": "t",
}


def test_resolve_pr_body_prefers_live_body_over_stale_payload(tmp_path: Path) -> None:
    calls: list[tuple[str, int]] = []

    def fetch(repository: str, number: int, token: str, api_url: str) -> str | None:
        calls.append((repository, number))
        return "UD-PAIR: D-sorganization/UpstreamDrift#16144"

    body = mod.resolve_pr_body(_pr_event(tmp_path, "stale"), _LIVE_ENV, fetch)
    assert body == "UD-PAIR: D-sorganization/UpstreamDrift#16144"
    assert calls == [("D-sorganization/Tools", 6236)]


def test_resolve_pr_body_falls_back_to_payload_when_live_read_fails(
    tmp_path: Path,
) -> None:
    def fetch(repository: str, number: int, token: str, api_url: str) -> str | None:
        return None

    body = mod.resolve_pr_body(_pr_event(tmp_path, "payload"), _LIVE_ENV, fetch)
    assert body == "payload"


def test_resolve_pr_body_uses_payload_without_token(tmp_path: Path) -> None:
    def fetch(repository: str, number: int, token: str, api_url: str) -> str | None:
        raise AssertionError("must not call the API without a token")

    env = {"GITHUB_REPOSITORY": "D-sorganization/Tools"}
    assert mod.resolve_pr_body(_pr_event(tmp_path, "payload"), env, fetch) == "payload"


def test_resolve_pr_body_is_none_outside_pull_requests(tmp_path: Path) -> None:
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"ref": "refs/heads/main"}), encoding="utf-8")

    def fetch(repository: str, number: int, token: str, api_url: str) -> str | None:
        raise AssertionError("not a pull request")

    assert mod.resolve_pr_body(str(event), _LIVE_ENV, fetch) is None
    assert mod.resolve_pr_body(None, _LIVE_ENV, fetch) is None


def test_live_body_turns_a_rerun_green(tmp_path: Path) -> None:
    """End to end on the real ledger: a paired PR still gates a split row (#6236).

    package:calc_backend became tools-canonical in #6324, so this uses the
    still-split package:sidekick row as the gated example.
    """
    document = mod.load_ledger()
    touched = ["src/shared/python/sidekick/example.py"]

    def fetch(repository: str, number: int, token: str, api_url: str) -> str | None:
        return "UD-PAIR: D-sorganization/UpstreamDrift#16144\n"

    stale = mod.resolve_pr_body(_pr_event(tmp_path, "no pair yet"), {}, fetch)
    assert mod.gate(document, touched, stale)[0] == 1
    body = mod.resolve_pr_body(_pr_event(tmp_path, "no pair yet"), _LIVE_ENV, fetch)
    code, lines = mod.gate(document, touched, body)
    assert code == 0, lines


class _Response:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self._payload


def test_fetch_live_pr_body_reads_body_and_sends_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def fake_urlopen(request: object, timeout: float) -> _Response:
        seen["url"] = request.full_url  # type: ignore[attr-defined]
        seen["auth"] = request.get_header("Authorization")  # type: ignore[attr-defined]
        return _Response(json.dumps({"body": "live"}).encode())

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
    body = mod.fetch_live_pr_body("o/r", 7, "tok", "https://api.github.com")
    assert body == "live"
    assert seen["url"] == "https://api.github.com/repos/o/r/pulls/7"
    assert seen["auth"] == "Bearer tok"


def test_fetch_live_pr_body_maps_null_body_to_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mod.urllib.request,
        "urlopen",
        lambda request, timeout: _Response(b'{"body": null}'),
    )
    assert mod.fetch_live_pr_body("o/r", 7, "tok", "https://api.github.com") == ""


def test_fetch_live_pr_body_returns_none_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(request: object, timeout: float) -> _Response:
        raise mod.urllib.error.URLError("offline")

    monkeypatch.setattr(mod.urllib.request, "urlopen", boom)
    assert mod.fetch_live_pr_body("o/r", 7, "tok", "https://api.github.com") is None


def test_ci_gate_job_grants_token_for_live_body() -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci-standard.yml").read_text(
        encoding="utf-8"
    )
    job = workflow.split("  divergence-ledger-gate:", 1)[1].split("\n  ", 1)[1]
    job = job.split("\n  # ", 1)[0]
    assert "pull-requests: read" in job
    assert "GITHUB_TOKEN: ${{ github.token }}" in job
