"""Revision boundaries and line-by-line comparisons for the URDF text editor."""

from __future__ import annotations

from typing import Any

import pytest

from shared.python.model_generation.editor import URDFTextEditor

pytestmark = pytest.mark.unit


def _document(name: str) -> str:
    return f'<robot name="{name}"/>\n'


def test_bounded_history_renumbers_revisions_and_forks_after_undo() -> None:
    """Evict the oldest revision without changing the loaded diff baseline."""
    editor = URDFTextEditor(max_history=3)
    editor.load_string(_document("start"), "start")
    for name in ("one", "two", "three"):
        editor.set_content(_document(name), name)
    history = editor.get_history()
    assert [(row["index"], row["description"]) for row in history] == [
        (0, "one"),
        (1, "two"),
        (2, "three"),
    ]
    assert editor.go_to_version(0)
    assert editor.get_content() == _document("one")
    assert not editor.can_undo() and not editor.undo()
    assert editor.can_redo() and editor.redo()
    assert editor.get_content() == _document("two")
    editor.set_content(_document("two"), "no change")
    assert editor.can_redo()
    editor.set_content(_document("branch"), "branch")
    assert not editor.can_redo() and not editor.redo()
    assert [
        (row["description"], row["is_current"]) for row in editor.get_history()
    ] == [("one", False), ("two", False), ("branch", True)]
    diff = editor.get_diff_from_original()
    assert (diff.original_content, diff.modified_content) == (
        _document("start"),
        _document("branch"),
    )


@pytest.mark.parametrize("index", [-1, 1])
def test_bad_history_indices_preserve_the_current_revision(index: int) -> None:
    """Invalid navigation is a no-op and comparisons reject either bad endpoint."""
    editor = URDFTextEditor()
    editor.load_string(_document("only"))
    before = editor.get_history()
    assert not editor.go_to_version(index)
    with pytest.raises(IndexError):
        editor.get_diff_between_versions(index, 0)
    with pytest.raises(IndexError):
        editor.get_diff_between_versions(0, index)
    assert editor.get_history() == before
    assert editor.get_content() == _document("only")


def test_separated_hunks_track_shifted_line_numbers_on_both_sides() -> None:
    """An early insertion shifts the later deletion only on the new side."""
    links = [f'<link name="slot{i}"/>\n' for i in range(11)]
    added = '<link name="extra"/>\n'
    original = ['<robot name="rack">\n', *links, "</robot>\n"]
    revised = [*original[:2], added, *original[2:-2], original[-1]]
    editor = URDFTextEditor()
    editor.load_string("".join(original))
    editor.set_content("".join(revised))
    assert editor.undo()
    diff = editor.get_diff_between_versions(0, 1)
    assert (diff.additions, diff.deletions) == (1, 1)
    assert [
        (h.old_start, h.old_count, h.new_start, h.new_count) for h in diff.hunks
    ] == [(1, 5, 1, 6), (9, 5, 10, 4)]
    first, last = diff.hunks
    assert "+" + added in first.lines
    assert "-" + links[-1] in last.lines
    assert editor.get_content() == "".join(original)
    assert editor.get_diff_with_string("".join(revised)) == diff


def test_first_insertion_and_last_deletion_have_empty_hunk_ranges() -> None:
    """The empty side of a diff starts at zero and consumes no lines."""
    editor = URDFTextEditor()
    editor.load_string("")
    line = _document("first")
    editor.set_content(line)
    (added,) = editor.get_diff_from_original().hunks
    (removed,) = editor.get_diff_between_versions(1, 0).hunks
    assert (added.old_start, added.old_count, added.new_start, added.new_count) == (
        0,
        0,
        1,
        1,
    )
    assert (removed.old_start, removed.old_count) == (1, 1)
    assert (removed.new_start, removed.new_count) == (0, 0)
    assert added.lines == ["+" + line] and removed.lines == ["-" + line]


def test_side_by_side_aligns_gaps_and_unequal_replacements_in_both_directions() -> None:
    """The blank side of a missing row is distinct from an empty line."""
    editor = URDFTextEditor()
    before = "base\nremoved\npivot\narm\ntip\nend\n"
    after = "base\npivot\nwrist\nend\n\n"
    editor.load_string(before)
    editor.set_content(after, validate=False)
    assert editor.get_side_by_side_diff() == [
        ("base", "base", "equal"),
        ("removed", None, "delete"),
        ("pivot", "pivot", "equal"),
        ("arm", "wrist", "replace"),
        ("tip", None, "replace"),
        ("end", "end", "equal"),
        (None, "", "insert"),
    ]
    reverse = editor.get_side_by_side_diff(after, before)
    assert (None, "tip", "replace") in reverse
    assert ("", None, "delete") in reverse


def test_missing_revision_arguments_are_rejected() -> None:
    """Report an omitted index, description or context count at the boundary."""
    editor = URDFTextEditor()
    missing: Any = None
    with pytest.raises(ValueError, match="index"):
        editor.go_to_version(missing)
    with pytest.raises(ValueError, match="context_lines"):
        editor.get_side_by_side_diff(context_lines=missing)
    with pytest.raises(ValueError, match="description"):
        editor.load_string(_document("invalid"), description=missing)
