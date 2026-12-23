"""Screw Axis Lab step 5: hosted-lab link contract for downstream docs (#6394)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "docs/rate_of_closure/screw_axis_lab_links.v1.json"
GUIDE = ROOT / "docs/rate_of_closure/screw_axis_lab_links.md"
MIRROR_SCRIPT = ROOT / "scripts/check_mirror_freshness.py"
MIRROR_DOC = ROOT / "docs/rate_of_closure/mirror_freshness.md"
ALLOWED_REPOS = {"D-sorganization/AffineDrift", "D-sorganization/UpstreamDrift"}


def _contract() -> dict:
    assert CONTRACT.is_file(), (
        "missing docs/rate_of_closure/screw_axis_lab_links.v1.json"
    )
    return json.loads(CONTRACT.read_text(encoding="utf-8"))


@pytest.mark.unit
def test_hosted_url_is_the_one_mirror_url_the_freshness_check_guards() -> None:
    url = _contract()["hosted_url"]
    assert url == "https://d-sorganization.github.io/rate-of-closure-explorer/"
    assert url in MIRROR_SCRIPT.read_text(encoding="utf-8")
    assert url in MIRROR_DOC.read_text(encoding="utf-8")


@pytest.mark.unit
def test_contract_covers_both_downstream_repos_with_only_allowed_hosts() -> None:
    sites = _contract()["inbound_docs"]
    assert {site["repo"] for site in sites} == ALLOWED_REPOS
    for site in sites:
        assert site["path"] and not site["path"].startswith(("/", ".."))
        assert site["link_text"].startswith("Screw Axis Lab")
        assert site["status"] in {"planned", "linked"}


@pytest.mark.unit
def test_contract_states_the_lab_is_not_live_until_the_mirror_syncs() -> None:
    data = _contract()
    assert data["lab_live"] is False
    # The panel is on main, so naming its merged pull request as a blocker is wrong.
    panel = ROOT / "src/rate_of_closure/web/src/components/ScrewAxisLabPanel.tsx"
    assert panel.is_file()
    assert data["blocked_by"] == ["mirror sync"]
    assert data["issue"] == 6394 and data["epic"] == 6391
    assert "deep_link" not in data, "no deep link until the lab has its own route"


@pytest.mark.unit
def test_guide_names_the_url_every_site_and_the_mirror_sync_caveat() -> None:
    text = " ".join(GUIDE.read_text(encoding="utf-8").split())
    data = _contract()
    assert data["hosted_url"] in text
    for site in data["inbound_docs"]:
        assert site["repo"] in text and site["path"] in text
    assert "scripts/check_mirror_freshness.py" in text
    assert "not live" in text.lower()
    assert "are not merged" not in text
