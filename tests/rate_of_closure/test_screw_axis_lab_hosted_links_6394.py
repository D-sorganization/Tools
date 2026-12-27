"""Screw Axis Lab step 5: hosted-lab link contract for downstream docs (#6394)."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pytest
from PIL import Image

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
    data = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "expected a hosted-link contract object"
    return data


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
def test_hosted_panel_has_a_verified_deployment_without_a_deep_link() -> None:
    """A live panel needs deployment evidence even when later changes drift."""
    data = _contract()
    assert data["lab_live"] is True
    assert data["blocked_by"] == []
    assert data["issue"] == 6394 and data["epic"] == 6391
    assert "deep_link" not in data, "no deep link until the lab has its own route"
    # The panel is on main, so naming its merged pull request as a blocker is wrong.
    panel = ROOT / "src/rate_of_closure/web/src/components/ScrewAxisLabPanel.tsx"
    assert panel.is_file()
    evidence = data["verified_deployment"]
    assert re.fullmatch(r"[0-9a-f]{40}", evidence["mirror_commit"])
    assert re.fullmatch(
        r"https://github[.]com/D-sorganization/rate-of-closure-explorer/actions/runs/[0-9]+",
        evidence["run_url"],
    )


@pytest.mark.unit
def test_guide_distinguishes_panel_access_from_mirror_freshness() -> None:
    """Keep the access instructions and the evidence tied to the same release."""
    text = " ".join(GUIDE.read_text(encoding="utf-8").split())
    data = _contract()
    assert data["hosted_url"] in text
    for site in data["inbound_docs"]:
        assert site["repo"] in text and site["path"] in text
    assert "scripts/check_mirror_freshness.py" in text
    assert "not live" not in text.lower() and "are not merged" not in text
    assert "Simulation" in text and "Screw axis lab" in text
    evidence = data["verified_deployment"]
    assert evidence["mirror_commit"] in text and evidence["run_url"] in text
    assert date.fromisoformat(evidence["checked_on"]).isoformat() in text
    for width in (1280, 390):
        image = ROOT / f"docs/development/receipts/6391-hosted/lab-{width}.png"
        link = f"../{image.relative_to(ROOT / 'docs').as_posix()}"
        assert f"({link})" in text
        with Image.open(image) as screenshot:
            assert screenshot.format == "PNG" and screenshot.size == (width, 844)
            screenshot.verify()
