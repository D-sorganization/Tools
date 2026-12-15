"""Contract tests for the cross-repo governance ADR recorded from Tools#6023.

The 2026-12-02 Expert Panel ``th_3afe18d15040`` (3/3 unanimous) added three
cross-repo governance artifacts to Tools#6023 as an issue comment only. These
tests bind the durable copy in ``docs/adr`` so the policy cannot silently
drift from the repository it governs:

- owner-of-record table (default owner Tools, per UpstreamDrift ADR-0005);
- four-step crate retirement checklist with an explicit candidate order;
- parked-list sequencing principle (WASM freeze, parked Rust kernels).

No mocks: the tests read the ADR and the filesystem directly.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADR_DIR = ROOT / "docs" / "adr"
README_PATH = ADR_DIR / "README.md"
PANEL_ID = "th_3afe18d15040"
ORIGIN_ISSUE = "Tools#6023"
RETIREMENT_STEPS = (
    "prove zero consumers",
    "prove fallback parity",
    "remove from Cargo workspace",
    "delete",
)
WASM_TARGETS = ("upstream-physics", "tools-core", "swing-core", "pendulum-core")


def _adr_path() -> Path:
    """Return the single ADR-0052 record.

    Precondition: exactly one ``ADR-0052-*.md`` file is tracked in ``docs/adr``.
    """
    matches = sorted(ADR_DIR.glob("ADR-0052-*.md"))
    assert len(matches) == 1, (
        f"expected exactly one ADR-0052 record in {ADR_DIR}, found {len(matches)}"
    )
    return matches[0]


def _adr_text() -> str:
    return _adr_path().read_text(encoding="utf-8")


def _table_rows(text: str) -> dict[str, list[str]]:
    """Parse markdown table rows keyed by the first cell, lowercased."""
    rows: dict[str, list[str]] = {}
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not cells or set(cells[0]) <= {"-", " ", ":"}:
            continue
        key = cells[0].strip("`").lower()
        rows[key] = cells[1:]
    return rows


def _section(text: str, heading: str) -> str:
    """Return the body of one markdown ``###`` subsection."""
    pattern = re.compile(
        rf"^### {re.escape(heading)}\s*$(.*?)(?=^### |^## |\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(text)
    assert match is not None, f"missing ADR subsection: {heading}"
    return match.group(1)


def test_adr_0052_exists_with_panel_provenance() -> None:
    text = _adr_text()
    assert text.startswith("# ADR-0052:")
    assert "- Status: Accepted" in text
    assert "- Date: 2026-12-02" in text
    assert PANEL_ID in text
    assert "3/3 unanimous" in text
    assert ORIGIN_ISSUE in text


def test_adr_follows_the_template_sections() -> None:
    text = _adr_text()
    for heading in (
        "## Context",
        "## Decision Flow",
        "## Decision",
        "## Alternatives Considered",
        "## Consequences",
        "## Validation",
    ):
        assert heading in text, f"ADR-0052 is missing template section {heading}"


def test_owner_of_record_defaults_to_tools() -> None:
    text = _adr_text()
    assert "default: `Tools`" in text
    assert "UpstreamDrift ADR-0005" in text


def test_owner_of_record_names_each_component() -> None:
    rows = _table_rows(_section(_adr_text(), "1. Cross-Repo Owner-of-Record Table"))
    for component in ("ball_flight", "swing_plane", "double pendulum", "ai_backend"):
        assert component in rows, f"owner-of-record table has no row for {component}"
    assert "tools" in " ".join(rows["ball_flight"]).lower()
    assert "#5684" in " ".join(rows["ai_backend"]), (
        "ai_backend ownership gap must record that it blocks Tools#5684"
    )


def test_retirement_checklist_keeps_the_panel_order() -> None:
    section = _section(_adr_text(), "2. Four-Step Crate Retirement Checklist")
    positions = [section.lower().find(step.lower()) for step in RETIREMENT_STEPS]
    assert all(position >= 0 for position in positions), (
        f"retirement checklist is missing a step: {RETIREMENT_STEPS}"
    )
    assert positions == sorted(positions), "retirement steps are out of panel order"
    first = section.lower().find("movement_optimizer/rust_core")
    second = section.lower().find("data-processor-core")
    assert 0 <= first < second, "movement_optimizer must precede data-processor-core"


def test_retirement_candidate_paths_exist_in_the_repo() -> None:
    section = _section(_adr_text(), "2. Four-Step Crate Retirement Checklist")
    cited = set(re.findall(r"`((?:src|rust_core)/[A-Za-z0-9_./-]+)`", section))
    assert cited, "retirement section must cite repo-relative crate paths"
    for relative in sorted(cited):
        assert (ROOT / relative).exists(), (
            f"crate path {relative} is retired or renamed; update ADR-0052 with it"
        )


def test_parked_wasm_targets_are_frozen() -> None:
    section = _section(_adr_text(), "3. Parked List & Sequencing Principle")
    assert "Freeze" in section
    for target in WASM_TARGETS:
        assert target in section, f"WASM freeze does not name {target}"


def test_adr_is_listed_in_the_index() -> None:
    adr_name = _adr_path().name
    readme = README_PATH.read_text(encoding="utf-8")
    row = next(
        (line for line in readme.splitlines() if f"]({adr_name})" in line),
        None,
    )
    assert row is not None, f"{adr_name} is not listed in docs/adr/README.md"
    assert "Accepted" in row
    assert "Tools" in row
