"""Contracts for the seam-rulings SSOT -> divergence-ledger bridge (RM #3193 Phase 0).

The UpstreamDrift file ``docs/shared_tools/seam_rulings.v1.json`` carries the
owner's per-package Tools/UD rulings. ``docs/shared/divergence_ledger.v1.json``
copies them into the ``ruling`` field its paired-PR gate reads. Nothing checked
that the copies agreed, so 22 of the 45 rulings drifted; ``package:sidekick``
reads ``tools-canonical`` here although the owner ruled it ``split``, which
exempts every shared-module edit from the pair rule.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from scripts import check_divergence_ledger as ledger_mod
from scripts import check_seam_ssot as mod

ROOT = Path(__file__).resolve().parents[2]
DIGEST = "0" * 64
SSOT_REPO = "D-sorganization/UpstreamDrift"
SSOT_UPSTREAM_PATH = "docs/shared_tools/seam_rulings.v1.json"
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
            "repo": SSOT_REPO,
            "path": SSOT_UPSTREAM_PATH,
            "commit": PINNED_COMMIT,
            "local_copy": mod.VENDORED_PATH,
            "sha256": digest,
        },
        "rulings": {},
        "gate": {"rule": "r"},
        "rows": rows,
    }


def _tools_only_inventory() -> dict[str, int]:
    return {"identical": 0, "diverged": 0, "ud_only": 0, "tools_only": 1, "overlap": 0}


def _carveout(module: str, **overrides: object) -> dict[str, object]:
    """A Tools-side row carved out of a package the SSOT still pairs.

    Mirrors the shape the four live ``calc_backend/*`` rows use: no upstream
    counterpart, a tools_only inventory and a note naming the UpstreamDrift
    commit where the absence was verified.
    """
    base: dict[str, object] = {
        "ud_path": None,
        "ruling": "tools-canonical",
        "status": "tools-only",
        "inventory": _tools_only_inventory(),
        "notes": f"Verified absent from UpstreamDrift main {PINNED_COMMIT}.",
    }
    base.update(overrides)
    ruling = base.pop("ruling")
    assert isinstance(ruling, str)
    return _row(module, ruling=ruling, **base)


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


# --- leaf carve-outs: rows the SSOT does not name ----------------------------


def _carveout_findings(row: dict[str, object], tmp_path: Path) -> list[str]:
    """Run the bridge over a governed package plus one unbacked leaf row."""
    return mod.check(
        _ledger([_row("package:calc_backend"), row]),
        _ssot({"calc_backend": _entry()}),
        ssot_sha256=DIGEST,
        root=_package(tmp_path, "calc_backend"),
    )


@pytest.mark.parametrize(
    ("tools_path", "expected"),
    [
        ("src/shared/python/calc_backend/agent_api.py", "calc_backend"),
        ("src/shared/python/calc_backend", "calc_backend"),
        ("src/shared/python/ui/camera_controls", "ui"),
        ("src/shared/python/plot_engine.py", None),
        ("manuals/tools/build.py", None),
    ],
)
def test_governing_package_matches_the_longest_tree(
    tools_path: str, expected: str | None
) -> None:
    """A leaf carve-out is judged against the deepest SSOT tree that covers it."""
    entries = _ssot(
        {
            "calc": _entry(),
            "calc_backend": _entry(),
            "ui": _entry(),
        }
    )
    assert mod.governing_package(tools_path, entries) == expected


def test_check_reports_an_unbacked_row_that_exempts_a_paired_tree(
    tmp_path: Path,
) -> None:
    """The bypass: a hand-added tools-canonical row deletes a governed file from
    the pair rule without the owner ever ruling it."""
    row = _carveout(
        "calc_backend/agent_api.py",
        inventory=None,
        notes="Tools-only adapter.",
    )
    findings = _carveout_findings(row, tmp_path)
    assert findings == [
        "calc_backend/agent_api.py: ruling 'tools-canonical' exempts "
        "src/shared/python/calc_backend/agent_api.py from the pair rule, but the "
        "seam SSOT rules calc_backend split/pending-cleanup; a carve-out needs "
        "ud_path null, a tools_only inventory and an UpstreamDrift citation"
    ]


def test_check_accepts_a_carveout_backed_by_absence_evidence(
    tmp_path: Path,
) -> None:
    assert _carveout_findings(_carveout("calc_backend/agent_api.py"), tmp_path) == []


@pytest.mark.parametrize(
    ("module", "overrides", "reason"),
    [
        (
            "calc_backend/app.py",
            {"ud_path": "src/shared/python/calc_backend/app.py"},
            "ud_path",
        ),
        (
            "calc_backend/app.py",
            {"inventory": {"tools_only": 1, "ud_only": 3}},
            "inventory",
        ),
        (
            "calc_backend/app.py",
            {"inventory": {"tools_only": 1, "diverged": 1}},
            "inventory",
        ),
        ("calc_backend/app.py", {"inventory": None}, "inventory"),
        ("calc_backend/app.py", {"notes": "Local only."}, "citation"),
    ],
)
def test_check_rejects_a_carveout_whose_evidence_does_not_hold(
    tmp_path: Path, module: str, overrides: dict[str, object], reason: str
) -> None:
    findings = _carveout_findings(_carveout(module, **overrides), tmp_path)
    assert len(findings) == 1
    assert reason in findings[0] or "exempts" in findings[0]


def test_check_accepts_a_carveout_whose_ud_copy_was_retired(
    tmp_path: Path,
) -> None:
    """``ud-copy-deleted`` is the ledger's own release, already citation-gated."""
    findings = _carveout_findings(
        _carveout(
            "calc_backend/app.py",
            status="ud-copy-deleted",
            inventory=None,
            notes="Copy removed in UpstreamDrift#16206.",
        ),
        tmp_path,
    )
    assert findings == []


@pytest.mark.parametrize("module", ["calc_backend/routers", "calc_backend"])
def test_check_reports_a_carveout_that_releases_a_subtree(
    tmp_path: Path, module: str
) -> None:
    """One directory row must not free a whole tree on one file's evidence.

    The pair gate gives the longest ``tools_path`` the governing role, so a row
    carved at ``calc_backend/routers`` releases every current and future file
    under it while its inventory counts a single Tools-only file.
    """
    findings = _carveout_findings(_carveout(module), tmp_path)
    assert len(findings) == 1
    assert "subtree" in findings[0]


def test_check_reports_a_retired_copy_row_that_still_names_upstream(
    tmp_path: Path,
) -> None:
    """``ud-copy-deleted`` cannot release a path the row still points at upstream."""
    findings = _carveout_findings(
        _carveout(
            "calc_backend/app.py",
            status="ud-copy-deleted",
            inventory=None,
            ud_path="src/shared/python/calc_backend/app.py",
            notes="Copy removed in UpstreamDrift#16206.",
        ),
        tmp_path,
    )
    assert len(findings) == 1
    assert "ud_path" in findings[0]


def test_check_ignores_a_carveout_under_a_released_package(tmp_path: Path) -> None:
    """``ui`` is ruled split but cleaned upstream, so its Tools-side leaves are
    already free of the pair rule and need no evidence."""
    findings = mod.check(
        _ledger(
            [
                _row("package:ui", ruling="split", status="ported"),
                _row(
                    "package:ui/camera_controls",
                    ruling="tools-canonical",
                    status="tools-only",
                ),
            ]
        ),
        _ssot({"ui": _entry(ruling="split", status="cleaned")}),
        ssot_sha256=DIGEST,
        root=_package(tmp_path, "ui"),
    )
    assert findings == []


def test_check_ignores_an_unbacked_row_that_still_requires_a_pair(
    tmp_path: Path,
) -> None:
    """Stricter-than-the-SSOT rows stay allowed, exactly as for backed rows."""
    findings = _carveout_findings(
        _row("calc_backend/new_file.py", ruling="split", status="pending-inventory"),
        tmp_path,
    )
    assert findings == []


def test_check_ignores_an_unbacked_row_outside_the_shared_tree(
    tmp_path: Path,
) -> None:
    findings = mod.check(
        _ledger(
            [_row("scripts/build.py", ruling="tools-canonical", status="tools-only")]
        ),
        _ssot({"build": _entry()}),
        ssot_sha256=DIGEST,
        root=tmp_path,
    )
    assert findings == []


def test_calc_backend_leaf_rows_carry_absence_evidence() -> None:
    """Pin the calc_backend leaf rows so their evidence cannot decay.

    They were carve-outs under the former split package ruling; since
    Tools#6324 the governing SSOT package is tools-canonical, so they are
    ordinary evidence-bearing rows whose absence proof stays pinned here.
    """
    entries = mod.load_ssot()
    rows = ledger_mod.rows_of(ledger_mod.load_ledger())
    leaves = [
        "calc_backend/agent_api.py",
        "calc_backend/contracts/electrode_advancement.py",
        "calc_backend/registry/catalog_pressure_drop_v2.py",
        "calc_backend/routers/electrode_advancement.py",
        "calc_backend/routers/syngas_compression.py",
    ]
    by_module = {str(row["module"]): row for row in rows}
    for module in leaves:
        row = by_module[module]
        assert row["ud_path"] is None, row["module"]
        assert row["inventory"], row["module"]
        key = mod.governing_package(str(row["tools_path"]), entries)
        assert key == "calc_backend", row["module"]
        assert entries[key]["ruling"] == "tools-canonical", row["module"]


# --- CI mypy pin contract ----------------------------------------------------


def test_shipped_script_avoids_the_max_default_shape_ci_mypy_rejects() -> None:
    """quality-gate pins mypy==1.13.0, which infers ``max``'s element type from
    ``default`` too, so ``max(seq, key=len, default=None)`` fails with
    [arg-type] there while a newer local typeshed accepts it (seen red at head
    d3853526). Pin the rejected call shape itself, because a locally green
    mypy run cannot prove the required check green.
    """
    source = (ROOT / "scripts" / "check_seam_ssot.py").read_text(encoding="utf-8")
    offenders: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        if node.func.id not in {"max", "min"}:
            continue
        kwargs = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
        default = kwargs.get("default")
        optional_default = isinstance(default, ast.Constant) and default.value is None
        if "key" in kwargs and optional_default:
            offenders.append(node.lineno)
    assert offenders == [], (
        f"scripts/check_seam_ssot.py line(s) {offenders} call max/min with "
        "key= and default=None, which quality-gate's pinned mypy 1.13.0 "
        "rejects with [arg-type]"
    )


# --- pin provenance ----------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("commit", "7352bbe"),
        ("commit", "z" * 40),
        ("repo", "D-sorganization/Gasification_Model"),
        ("path", "docs/shared_tools/other.json"),
        ("local_copy", "docs/shared/renamed.json"),
    ],
)
def test_check_reports_a_pin_that_no_longer_names_the_ssot(
    field: str, value: str
) -> None:
    document = _ledger([])
    document["ssot"][field] = value  # type: ignore[index]
    findings = mod.check(document, _ssot({}), ssot_sha256=DIGEST, root=Path("."))
    assert any(field in line for line in findings)


def test_check_reports_a_pin_missing_its_local_copy() -> None:
    document = _ledger([])
    ssot = document["ssot"]
    assert isinstance(ssot, dict)
    del ssot["local_copy"]
    findings = mod.check(document, _ssot({}), ssot_sha256=DIGEST, root=Path("."))
    assert any("local_copy" in line for line in findings)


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
    assert block["local_copy"] == mod.VENDORED_PATH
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
