"""Format synthetic issue metadata without invoking an issue client."""

from __future__ import annotations

from unittest.mock import patch

import pytest

# Keep the script's import-time path and logging setup local to these tests.
with patch("utils.path_helpers.add_utils_to_path"), patch("logging.basicConfig"):
    from scripts import create_issues_from_assessment as issues


def test_duplicate_titles_require_an_open_match_in_either_direction() -> None:
    """Check case-insensitive containment in local records only."""
    title = "Missing figure captions"
    archived = {"state": "CLOSED", "title": title}
    unrelated = {"state": "OPEN", "title": "Missing table headings"}
    assert not issues.issue_exists(title, [])
    assert not issues.issue_exists(title, [archived, unrelated])
    opened = {"state": "OPEN", "title": title.upper()}
    assert issues.issue_exists("figure captions", [unrelated, opened])
    assert issues.issue_exists(title + " on page two", [archived, opened])


@pytest.mark.parametrize(
    ("source", "description", "expected"),
    [
        ("Assessment_A_Results", "Revisit module boundaries", "Architecture"),
        ("Assessment_M_Results", "Add examples", "Documentation"),
        ("Review", "Add DOCUMENTATION for plots", "Documentation"),
        ("Review", "Slow chart performance", "Performance"),
        ("Review", "Improve error messages", "Error Handling"),
        ("Notes", "Adjust chart labels", "General"),
    ],
)
def test_category_uses_source_or_description(
    source: str, description: str, expected: str
) -> None:
    """Recognize assessment IDs and descriptive terms, with a general fallback."""
    assert issues._classify_category(source, description) == expected


def test_title_cleaning_precedes_the_sixty_character_limit() -> None:
    """Remove emphasis and truncate only when the first line exceeds the limit."""
    prefix = "[Demo] MINOR Documentation: "
    boundary = "é" * 60
    description = "**" + boundary + "**\nOther paragraph"
    assert (
        issues._generate_issue_title("Demo", "MINOR", "Documentation", description)
        == prefix + boundary
    )
    assert (
        issues._generate_issue_title("Demo", "MINOR", "Documentation", boundary + "a")
        == prefix + "é" * 57 + "..."
    )
    assert (
        issues._generate_issue_title(
            "Demo", "MINOR", "Documentation", "Fix *label* in `table`"
        )
        == prefix + "Fix label in table"
    )


def test_body_preserves_multiline_description_and_dates_the_reference() -> None:
    """Use a full timestamp for identification and just the date in the filename."""
    timestamp = "2025-07-04T12:03:04+00:00"
    description = "Missing **legend**\n\n- Add units\n- Label axes"
    body = issues._generate_issue_body(
        "CRITICAL", "Visualization", "Assessment_N_Results", description, timestamp
    )
    assert "**Severity**: CRITICAL" in body
    assert "**Category**: Visualization" in body
    assert "**Source**: Assessment_N_Results" in body
    assert f"**Identified**: {timestamp}" in body
    assert f"### Problem\n\n{description}" in body
    assert "COMPREHENSIVE_ASSESSMENT_SUMMARY_2025-07-04.md" in body


@pytest.mark.parametrize(
    ("severity", "kind"),
    [
        ("BLOCKER", "bug"),
        ("CRITICAL", "bug"),
        ("MAJOR", "enhancement"),
        ("MINOR", "enhancement"),
    ],
)
def test_severity_labels_are_independent(severity: str, kind: str) -> None:
    """Formatting one record must not leak additional labels to later records."""
    labels = issues._get_issue_labels(severity)
    labels.append("example")
    assert issues._get_issue_labels(severity) == [
        "auto-generated",
        "quality-control",
        kind,
    ]
