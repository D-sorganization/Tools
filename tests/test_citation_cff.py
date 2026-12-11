"""Contract tests for repository citation metadata (issue #6318)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CITATION_PATH = REPO_ROOT / "CITATION.cff"


def _load_citation() -> dict:
    assert CITATION_PATH.is_file(), "CITATION.cff must exist at repository root"
    data = yaml.safe_load(CITATION_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "CITATION.cff must parse to a mapping"
    return data


def _load_pyproject() -> dict:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_citation_has_required_cff_fields() -> None:
    data = _load_citation()
    assert data["cff-version"] == "1.2.0"
    assert isinstance(data["message"], str) and data["message"].strip()
    assert isinstance(data["title"], str) and data["title"].strip()
    authors = data["authors"]
    assert isinstance(authors, list) and authors, "authors must be a non-empty list"
    for author in authors:
        assert isinstance(author, dict)
        assert author.get("name") or (
            author.get("family-names") and author.get("given-names")
        ), "each author needs name or family/given names"


def _license_text(project: dict) -> str:
    """Return the license identifier from project metadata.

    PEP 639 represents the license as a plain SPDX string, while the
    legacy table form carried it under a ``text`` key. Tolerate both so
    the citation contract tracks the identifier, not the table shape.
    """
    license_value = project["license"]
    if isinstance(license_value, dict):
        return str(license_value["text"])
    return str(license_value)


def test_citation_matches_package_and_license_metadata() -> None:
    data = _load_citation()
    project = _load_pyproject()["project"]
    assert str(data["version"]) == str(project["version"])
    assert data["license"] == _license_text(project) == "MIT"
    assert data["url"] == "https://github.com/D-sorganization/Tools"
    assert "Tools" in data["title"]
    date_released = str(data["date-released"])
    assert len(date_released) == 10
    assert date_released[4] == "-" and date_released[7] == "-"
