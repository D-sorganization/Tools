"""Contracts for the seam-rulings SSOT -> divergence-ledger bridge (RM #3193 Phase 0).

The UpstreamDrift file ``docs/shared_tools/seam_rulings.v1.json`` carries the
owner's per-package Tools/UD rulings. ``docs/shared/divergence_ledger.v1.json``
copies them into the ``ruling`` field its paired-PR gate reads. Nothing checked
that the copies agreed, so 22 of the 45 rulings drifted; ``package:sidekick``
reads ``tools-canonical`` here although the owner ruled it ``split``, which
exempts every shared-module edit from the pair rule.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import check_divergence_ledger as ledger_mod
from scripts import check_seam_ssot as mod

ROOT = Path(__file__).resolve().parents[2]
DIGEST = "0" * 64
# Real SSOT pin copied from docs/shared/divergence_ledger.v1.json, so the fixture
# exercises a genuine 40-hex commit rather than a synthetic one.
PINNED_COMMIT = "7352bbe88e8c36561051896e64c5c30f861e7026"  # pragma: allowlist secret


def _ssot(entries: dict[str, dict[str, object]]) -> dict[str, dict[str, object]]:
    return entries


def _entry(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "ruling": "split",
        "status": "pending-cleanup",
        "rationale": "overlapping files remain",
    }
    base.update(overrides)
    return base


def _ledger(rows: list[dict[str, object]], digest: str = DIGEST) -> dict[str, object]:
    return {
        "schema_version": ledger_mod.SCHEMA_VERSION,
        "title": "t",
        "updated": "2026-12-06",
        "pins": {"tools": "a", "upstreamdrift": "b"},
        "ssot": {
            "repo": "D-sorganization/UpstreamDrift",
            "path": "docs/shared_tools/seam_rulings.v1.json",
            "commit": PINNED_COMMIT,
            "sha256": digest,
        },
        "rulings": {},
        "gate": {"rule": "r"},
        "rows": rows,
    }


def _row(module: str, ruling: str = "split", **overrides: object) -> dict[str, object]:
    key = module.removeprefix("package:")
    base: dict[str, object] = {
        "module": module,
        "tools_path": f"src/shared/python/{key}",
        "ud_path": f"src/shared/python/{key}",
        "ruling": ruling,
        "owner": "seam epic UpstreamDrift#9406",
        "source_issue": "UpstreamDrift#9406",
        "target_pr": None,
        "status": "pending-inventory",
        "rulings": [],
        "inventory": None,
        "notes": "seeded",
    }
    base.update(overrides)
    return base


def _package(tmp_path: Path, *names: str) -> Path:
    for name in names:
        (tmp_path / "src" / "shared" / "python" / name).mkdir(
            parents=True, exist_ok=True
        )
    return tmp_path


# --- SSOT validation ---------------------------------------------------------


def test_load_ssot_accepts_the_vendored_copy() -> None:
    entries = mod.load_ssot()
    assert entries["sidekick"]["ruling"] == "split"
    assert entries["plot_engine"]["ruling"] == "tools-canonical"


def test_load_ssot_rejects_an_unsupported_ruling(tmp_path: Path) -> None:
    path = tmp_path / "seam_rulings.v1.json"
    path.write_text(
        json.dumps({"schema_version": 1, "rulings": {"ai": _entry(ruling="maybe")}}),
        encoding="utf-8",
    )
    with pytest.raises(mod.SeamSsotError, match="ruling"):
        mod.load_ssot(path)


def test_load_ssot_rejects_an_unsupported_status(tmp_path: Path) -> None:
    path = tmp_path / "seam_rulings.v1.json"
    path.write_text(
        json.dumps({"schema_version": 1, "rulings": {"ai": _entry(status="done")}}),
        encoding="utf-8",
    )
    with pytest.raises(mod.SeamSsotError, match="status"):
        mod.load_ssot(path)


def test_load_ssot_requires_a_rationale_for_every_entry(tmp_path: Path) -> None:
    path = tmp_path / "seam_rulings.v1.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "rulings": {"ai": {"ruling": "split", "status": "cleaned"}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(mod.SeamSsotError, match="ai"):
        mod.load_ssot(path)


# --- pair-rule vocabulary ----------------------------------------------------


@pytest.mark.parametrize(
    ("ruling", "status", "applies"),
    [
        ("tools-canonical", "pending-cleanup", False),
        ("tools-canonical", "cleaned", False),
        ("split", "cleaned", False),
        ("split", "pending-cleanup", True),
        ("ud-canonical", "pending-cleanup", True),
        ("deferred", "pending-cleanup", True),
    ],
)
def test_pair_rule_applies(ruling: str, status: str, applies: bool) -> None:
    assert mod.pair_rule_applies(_entry(ruling=ruling, status=status)) is applies


# --- mismatch detection ------------------------------------------------------


def test_check_is_quiet_when_the_ledger_matches_the_ssot(tmp_path: Path) -> None:
    root = _package(tmp_path, "ai")
    findings = mod.check(
        _ledger([_row("package:ai")]),
        _ssot({"ai": _entry()}),
        ssot_sha256=DIGEST,
        root=root,
    )
    assert findings == []


def test_check_reports_a_ruling_that_drifted_from_the_ssot(tmp_path: Path) -> None:
    root = _package(tmp_path, "ai")
    findings = mod.check(
        _ledger([_row("package:ai", ruling="deferred")]),
        _ssot({"ai": _entry(ruling="split")}),
        ssot_sha256=DIGEST,
        root=root,
    )
    assert findings == ["package:ai: ruling 'deferred' != seam SSOT 'split'"]


def test_check_reports_a_row_that_exempts_where_the_ssot_requires_a_pair(
    tmp_path: Path,
) -> None:
    """The integrity hole: a tools-canonical row lets a split package land unpaired."""
    root = _package(tmp_path, "sidekick")
    findings = mod.check(
        _ledger([_row("package:sidekick", ruling="tools-canonical")]),
        _ssot({"sidekick": _entry(ruling="split", status="pending-cleanup")}),
        ssot_sha256=DIGEST,
        root=root,
    )
    assert any("exempts" in line for line in findings)


def test_check_reports_a_stale_pending_ruling_note(tmp_path: Path) -> None:
    root = _package(tmp_path, "chat")
    row = _row(
        "package:chat",
        ruling="tools-canonical",
        notes="owner ruling pending on the seam epic.",
    )
    findings = mod.check(
        _ledger([row]),
        _ssot({"chat": _entry(ruling="tools-canonical")}),
        ssot_sha256=DIGEST,
        root=root,
    )
    assert findings == [
        "package:chat: the note still says the owner ruling is pending, "
        "but the seam SSOT rules tools-canonical"
    ]


def test_check_keeps_a_pending_note_for_a_deferred_package(tmp_path: Path) -> None:
    root = _package(tmp_path, "config")
    findings = mod.check(
        _ledger(
            [_row("package:config", ruling="deferred", notes="Owner ruling pending.")]
        ),
        _ssot({"config": _entry(ruling="deferred")}),
        ssot_sha256=DIGEST,
        root=root,
    )
    assert findings == []


def test_check_tolerates_a_row_stricter_than_the_ssot(tmp_path: Path) -> None:
    root = _package(tmp_path, "ui")
    findings = mod.check(
        _ledger([_row("package:ui", ruling="split")]),
        _ssot({"ui": _entry(ruling="split", status="cleaned")}),
        ssot_sha256=DIGEST,
        root=root,
    )
    assert findings == []


def test_check_reports_a_missing_row_for_a_package_that_needs_a_pair(
    tmp_path: Path,
) -> None:
    root = _package(tmp_path, "realtime")
    findings = mod.check(
        _ledger([]),
        _ssot({"realtime": _entry()}),
        ssot_sha256=DIGEST,
        root=root,
    )
    assert findings == [
        "package:realtime: seam SSOT rules split/pending-cleanup (paired PR "
        "required) but the ledger carries no row, so edits under "
        "src/shared/python/realtime pass the gate unchecked"
    ]


def test_check_skips_a_missing_row_whose_tools_path_absent_in_tools(
    tmp_path: Path,
) -> None:
    """``core`` is ruled split upstream but Tools carries no such tree to gate."""
    findings = mod.check(
        _ledger([]),
        _ssot({"core": _entry()}),
        ssot_sha256=DIGEST,
        root=_package(tmp_path),
    )
    assert findings == []


def test_check_skips_a_missing_row_that_needs_no_pair(tmp_path: Path) -> None:
    findings = mod.check(
        _ledger([]),
        _ssot({"camera": _entry(ruling="tools-canonical", status="n/a")}),
        ssot_sha256=DIGEST,
        root=_package(tmp_path, "camera"),
    )
    assert findings == []


def test_check_reports_a_vendored_copy_that_no_longer_matches_the_digest(
    tmp_path: Path,
) -> None:
    findings = mod.check(
        _ledger([], digest="1" * 64),
        _ssot({}),
        ssot_sha256=DIGEST,
        root=tmp_path,
    )
    assert any("sha256" in line for line in findings)


def test_check_reports_a_ledger_without_ssot_provenance(tmp_path: Path) -> None:
    document = _ledger([], digest="")
    del document["ssot"]
    findings = mod.check(document, _ssot({}), ssot_sha256=DIGEST, root=tmp_path)
    assert any("provenance" in line for line in findings)


# --- regeneration ------------------------------------------------------------


def test_sync_rewrites_only_the_drifted_ruling_lines() -> None:
    text = json.dumps(
        _ledger(
            [_row("package:ai", ruling="deferred"), _row("package:ui", ruling="split")]
        ),
        indent=2,
    )
    synced, changes = mod.sync_ledger_text(
        text, _ssot({"ai": _entry(ruling="split"), "ui": _entry(ruling="split")})
    )
    assert changes == ["package:ai: ruling 'deferred' -> 'split'"]
    assert json.loads(synced) == _ledger(
        [_row("package:ai", ruling="split"), _row("package:ui", ruling="split")]
    )


def test_sync_replaces_a_pending_ruling_clause() -> None:
    text = json.dumps(
        _ledger(
            [
                _row(
                    "package:chat",
                    ruling="deferred",
                    notes="17 diverged; owner ruling pending on the seam epic.",
                )
            ]
        ),
        indent=2,
    )
    synced, changes = mod.sync_ledger_text(
        text, _ssot({"chat": _entry(ruling="tools-canonical")})
    )
    assert changes == [
        "package:chat: ruling 'deferred' -> 'tools-canonical'",
        "package:chat: notes record the SSOT ruling",
    ]
    row = json.loads(synced)["rows"][0]
    assert row["ruling"] == "tools-canonical"
    assert row["notes"] == "17 diverged; owner ruling recorded in the seam SSOT."


@pytest.mark.parametrize(
    ("notes", "synced_notes"),
    [
        (
            "1 diverged; owner ruling pending on the seam epic.",
            "1 diverged; owner ruling recorded in the seam SSOT.",
        ),
        (
            "2 diverged. Owner ruling pending.",
            "2 diverged. Owner ruling recorded in the seam SSOT.",
        ),
    ],
)
def test_sync_keeps_the_sentence_capitalisation(notes: str, synced_notes: str) -> None:
    text = json.dumps(
        _ledger([_row("package:chat", ruling="deferred", notes=notes)]), indent=2
    )
    _synced, changes = mod.sync_ledger_text(
        text, _ssot({"chat": _entry(ruling="tools-canonical")})
    )
    assert len(changes) == 2
    assert json.loads(_synced)["rows"][0]["notes"] == synced_notes


# --- repository state (the regression pin) -----------------------------------


def test_vendored_ssot_matches_the_recorded_provenance() -> None:
    document = ledger_mod.load_ledger()
    block = document["ssot"]
    assert isinstance(block, dict)
    assert block["repo"] == "D-sorganization/UpstreamDrift"
    assert block["path"] == "docs/shared_tools/seam_rulings.v1.json"
    assert mod.ssot_sha256() == block["sha256"]


def test_repository_ledger_matches_the_vendored_ssot() -> None:
    findings = mod.check(
        ledger_mod.load_ledger(),
        mod.load_ssot(),
        ssot_sha256=mod.ssot_sha256(),
        root=ROOT,
    )
    assert findings == []


def test_main_check_passes_on_the_repository() -> None:
    assert mod.main(["--check"]) == 0


def test_cli_fails_closed_on_a_drifted_row(tmp_path: Path) -> None:
    ssot = tmp_path / "seam_rulings.v1.json"
    ssot.write_text(
        json.dumps({"schema_version": 1, "rulings": {"ai": _entry(ruling="split")}}),
        encoding="utf-8",
    )
    ledger_path = tmp_path / "ledger.json"
    ledger_path.write_text(
        json.dumps(_ledger([_row("package:ai", ruling="deferred")]), indent=2),
        encoding="utf-8",
    )
    assert mod.main(["--ledger", str(ledger_path), "--ssot", str(ssot)]) == 1


def test_sync_is_a_noop_on_the_repository_ledger() -> None:
    text = (
        (ROOT / "docs/shared/divergence_ledger.v1.json")
        .read_text(encoding="utf-8")
        .replace("\r\n", "\n")
    )
    synced, changes = mod.sync_ledger_text(text, mod.load_ssot())
    assert changes == []
    assert synced == text


def test_ruled_rows_no_longer_claim_a_pending_owner_ruling() -> None:
    """Only a package the SSOT still defers may say the owner has not ruled."""
    entries = mod.load_ssot()
    rows = {row["module"]: row for row in ledger_mod.rows_of(ledger_mod.load_ledger())}
    deferred = [key for key, entry in entries.items() if entry["ruling"] == "deferred"]
    assert sorted(deferred) == ["__init__.py", "config", "gui_launcher", "reporting"]
    for key, entry in entries.items():
        row = rows.get(f"package:{key}")
        if row is None or entry["ruling"] == "deferred":
            continue
        assert "owner ruling pending" not in str(row["notes"]).lower(), key


def test_ci_job_runs_the_ssot_check_before_the_pair_gate() -> None:
    """A drifted ledger must fail CI, not just local runs (RM #3193 Phase 0)."""
    workflow = (ROOT / ".github" / "workflows" / "ci-standard.yml").read_text(
        encoding="utf-8"
    )
    job = workflow.split("  divergence-ledger-gate:", 1)[1]
    job = job.split("\n  # ", 1)[0]
    assert "python3 -m scripts.check_seam_ssot" in job
    assert job.index("check_seam_ssot") < job.index(
        "check_divergence_ledger.py --check"
    )


@pytest.mark.parametrize(
    ("module", "path", "needs_pair"),
    [
        ("package:sidekick", "src/shared/python/sidekick/lab/x.py", True),
        ("package:realtime", "src/shared/python/realtime/transport.py", True),
        ("package:chat", "src/shared/python/chat/_chat_dock_widget_qt.py", False),
        ("package:plot_engine", "src/shared/python/plot_engine/trendline.py", False),
    ],
)
def test_gate_outcome_follows_the_ssot_ruling(
    module: str, path: str, needs_pair: bool
) -> None:
    """The gate's verdict for a Tools edit is the SSOT's, not a stale copy."""
    document = ledger_mod.load_ledger()
    rows = {row["module"]: row for row in ledger_mod.rows_of(document)}
    entry = mod.load_ssot()[module.removeprefix("package:")]
    assert rows[module]["ruling"] == entry["ruling"]
    code, _lines = ledger_mod.gate(document, [path], body="")
    assert (code == 1) is needs_pair
