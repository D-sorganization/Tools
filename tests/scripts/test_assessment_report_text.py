"""Check assessment data and text only, with no report writer or CLI."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

# The script configures child paths and global logging on import.
with patch("utils.path_helpers.add_utils_to_path"), patch("logging.basicConfig"):
    from scripts import generate_assessment_summary as summary


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Overall: 8.25\nScore: 5/10", 8.25),
        ("score: 9/10", 9.0),
        ("Rating **6.75** /10", 6.75),
        ("Overall: 0.0/10", 0.0),
        ("No numeric rating supplied", 7.0),
    ],
)
def test_score_formats(tmp_path: Path, content: str, expected: float) -> None:
    """Prefer the overall score and distinguish a zero from a missing value."""
    path = tmp_path / "report.md"
    path.write_text(content, encoding="utf-8")
    assert summary.extract_score_from_report(path) == expected


def test_missing_and_unreadable_input(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Use neutral defaults on absence and log explicit reader failures."""
    path = tmp_path / "missing.md"
    assert summary.extract_score_from_report(path) == 7.0
    assert summary.extract_issues_from_report(path) == []
    with patch.object(summary, "safe_read_text", side_effect=OSError("read failed")):
        assert summary.extract_score_from_report(path) == 7.0
        assert summary.extract_issues_from_report(path) == []
    assert "Could not extract score" in caplog.text
    assert "Could not extract issues" in caplog.text
    assert path.name in caplog.text


def test_collection_preserves_sources_and_weights_only_known_categories(
    tmp_path: Path,
) -> None:
    """Ignore unrelated files and keep severity, punctuation and source names."""
    first = tmp_path / "Assessment_A_Results.md"
    second = tmp_path / "Assessment_M_Results.md"
    unrelated = tmp_path / "Assessment_Z_Results.md"
    first.write_text(
        "Overall: 9\nMAJOR: Heading 1\nBLOCKER: Label: axis\nMAJOR Heading 2\n",
        encoding="utf-8",
    )
    second.write_text(
        "Score: 5/10\nMINOR:  Typo  \nCRITICAL: Missing μm\n", encoding="utf-8"
    )
    unrelated.write_text("Overall: 1\nBLOCKER: unrelated", encoding="utf-8")
    scores, items = summary._collect_scores_and_issues([first, unrelated, second])
    assert scores == {"A": 9.0, "M": 5.0}
    assert [(i["source"], i["severity"], i["description"]) for i in items] == [
        (first.stem, "BLOCKER", "Label: axis"),
        (first.stem, "MAJOR", "Heading 1"),
        (first.stem, "MAJOR", "Heading 2"),
        (second.stem, "CRITICAL", "Missing μm"),
        (second.stem, "MINOR", "Typo"),
    ]
    assert summary._calculate_weighted_score({**scores, "Z": 0}) == pytest.approx(
        23 / 3
    )
    assert summary._calculate_weighted_score({}) == 7.0
    assert summary._calculate_weighted_score({"Z": 8.0}) == 7.0


def test_zero_weight_categories_keep_their_name_but_carry_no_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow an informational category in the output without weighting it."""
    category = summary.CategoryInfo("Appendix", 0.0)
    monkeypatch.setitem(summary.ASSESSMENT_CATEGORIES, "Z", category)
    scores = {"A": 8.5, "Z": 0.0}
    average = summary._calculate_weighted_score(scores)
    assert average == 8.5
    assert summary._calculate_weighted_score({"Z": 3.0}) == 7.0
    payload = summary._generate_json_data(scores, average, [], [], 2)
    assert payload["category_scores"]["Z"] == {
        "name": category.name,
        "weight": category.weight,
        "score": 0.0,
    }


def test_markdown_previews_ten_issues_but_json_retains_all() -> None:
    """Check rounding, category order, report counts and the summary preview."""
    scores = {"M": 5.0, "A": 9.0, "Z": 3.0}
    critical = [
        {"severity": "BLOCKER", "description": f"Label {i}", "source": "Outline"}
        for i in range(1, 12)
    ]
    all_items = [*critical, {"severity": "MINOR", "description": "Typo"}]
    instant = datetime(2025, 1, 2, 3, 4, 5)
    with patch.object(summary, "datetime") as clock:
        clock.now.return_value = instant
        markdown = summary._generate_markdown_content(scores, 23 / 3, critical)
        payload = summary._generate_json_data(scores, 23 / 3, critical, all_items, 3)

    assert "**Date**: 2025-01-02" in markdown
    assert "**Overall Score**: 7.7/10" in markdown
    assert markdown.index("| **A** |") < markdown.index("| **M** |")
    assert "| **Z** |" not in markdown
    assert "Found 11 critical issues" in markdown
    assert "10. **[BLOCKER]** Label 10 (Source: Outline)" in markdown
    assert "Label 11" not in markdown
    assert json.loads(json.dumps(payload)) == {
        "timestamp": "2025-01-02T03:04:05",
        "overall_score": 7.67,
        "category_scores": {
            "A": {"name": "Architecture & Implementation", "score": 9.0, "weight": 2},
            "M": {"name": "Educational Resources", "score": 5.0, "weight": 1},
        },
        "critical_issues": critical,
        "total_issues": 12,
        "reports_analyzed": 3,
    }
