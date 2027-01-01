"""Parse isolated synthetic scan records and summarize their counts."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import analyze_completist_data as scan


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Route every scan source to a fresh, initially empty directory."""
    files = {key: tmp_path / f"{key}.txt" for key in scan.FILES_MAP}
    monkeypatch.setattr(scan, "FILES_MAP", {k: str(v) for k, v in files.items()})
    return files


def test_markers_use_complete_words_keep_colons_and_ignore_exclusions(
    inputs: dict[str, Path],
) -> None:
    """Retain source line numbers and give task markers priority on mixed lines."""
    assert scan.analyze_todos() == ([], [])
    inputs["MARKERS"].write_bytes(
        b"noise\n:3: TODO\nsrc/a.py:: TODO\n"
        b"docs/guide.md:2: TODO\n.\\docs\\plan.md:1: FIXME\n"
        b"src/a.py:12:   TODO: add legend: FIXME   \n"
        b"src/a.py:13: TEMPERATURE and TODOs\n"
        b"src/b.py:5: FIXME header\nsrc/b.py:6: XXX note\n"
        b"src/b.py:7: HACK note\nsrc/b.py:8: TEMP \xff\n"
    )
    tasks, defects = scan.analyze_todos()
    assert tasks == [
        {
            "file": "src/a.py",
            "line": "12",
            "type": "TRACKED_TASK",
            "text": "TODO: add legend: FIXME",
        }
    ]
    assert [(item["type"], item["line"]) for item in defects] == [
        ("FIXME", "5"),
        ("XXX", "6"),
        ("HACK", "7"),
        ("TEMP", "8"),
    ]
    assert defects[-1]["text"] == "TEMP \ufffd"


def test_named_findings_use_final_space_and_colon(inputs: dict[str, Path]) -> None:
    """Keep spaces in paths and skip malformed or documentation-only entries."""
    records = (
        "bad\nmissing_line name\ndocs/guide.py:3 skip\n"
        "src/chart tools/labels.py:29 render_labels\n"
    )
    for key in ("STUBS", "DOCS"):
        inputs[key].write_text(records, encoding="utf-8")
    record = {
        "file": "src/chart tools/labels.py",
        "line": "29",
        "name": "render_labels",
    }
    assert scan.analyze_stubs() == [{**record, "type": "Stub"}]
    assert scan.analyze_docs() == [{**record, "type": "DocGap"}]


def test_symbol_scans_distinguish_errors_and_decorators(
    inputs: dict[str, Path],
) -> None:
    """Keep the matching expression and ignore unrelated or incomplete records."""
    lines = (
        "malformed\nsrc/plot.py:1: @staticmethod\nsrc/plot.py:2: @abstractmethod\n"
        "src/plot.py:4: raise NotImplementedError('area: missing')\n"
        "./docs/plot.py:6: @abstractmethod\n"
    )
    for key in ("ABSTRACT", "NOT_IMPL"):
        inputs[key].write_text(lines, encoding="utf-8")
    assert scan.analyze_abstract_methods() == [
        {
            "file": "src/plot.py",
            "line": "2",
            "type": "Abstract",
            "text": "@abstractmethod",
        }
    ]
    assert scan.analyze_not_implemented() == [
        {
            "file": "src/plot.py",
            "line": "4",
            "type": "NotImplementedError",
            "text": "raise NotImplementedError('area: missing')",
        }
    ]


def test_exclusions_normalize_paths_without_dropping_ordinary_sources() -> None:
    """Recognize relative and nested documentation paths in either separator style."""
    assert scan.is_excluded("")
    assert scan.is_excluded("./docs/help.md")
    assert scan.is_excluded(r"src\demo\docs\overview.md")
    assert not scan.is_excluded("./src/plots/docs_view.py")


@pytest.mark.parametrize(
    ("path", "kind", "expected"),
    [
        ("src/shared/python/plots.py", "Stub", (5, 3, 4)),
        ("src/engines/tests/test_plot.py", "TRACKED_DEFECT", (5, 5, 2)),
        ("api/chart.py", "NotImplementedError", (5, 2, 4)),
        ("tools/axis.py", "DocGap", (3, 2, 1)),
        ("src/plots.py", "Abstract", (1, 2, 5)),
        ("tests/plots.py", "Other", (1, 5, 3)),
    ],
)
def test_metrics_distinguish_location_from_kind(
    path: str, kind: str, expected: tuple[int, int, int]
) -> None:
    """Location drives impact and coverage while finding type drives complexity."""
    assert scan.calculate_metrics({"file": path, "type": kind}) == expected


def test_charts_separate_documentation_and_limit_module_breakdown() -> None:
    """Count every finding in the overview and rank only the top five code groups."""
    records: list[scan.Finding] = [
        {"file": f"src/{module}/plot.py", "line": "1", "type": "Stub"}
        for module in ("a", "b", "c", "d", "e", "f", "c")
    ]
    task: scan.Finding = {"file": "./a/tasks.py", "line": "4", "type": "TRACKED_TASK"}
    defect: scan.Finding = {"file": "c/axis.py", "line": "7", "type": "FIXME"}
    doc: scan.Finding = {"file": "guide/text.py", "line": "2", "type": "DocGap"}
    chart = scan.generate_mermaid_charts(records, [task], [defect], [doc])
    overview, modules = chart.split("pie title Issues by Module")
    assert '"Impl Gaps (Critical)" : 7' in overview
    assert '"Feature Requests (TRACKED_TASK)" : 1' in overview
    assert '"Technical Debt (TRACKED_DEFECT)" : 1' in overview
    assert '"Doc Gaps" : 1' in overview
    rows = [line.strip() for line in modules.splitlines() if '"' in line]
    assert rows == ['"c" : 3', '"a" : 2', '"b" : 1', '"d" : 1', '"e" : 1']
    docs_only = scan.generate_mermaid_charts([], [], [], [doc])
    assert '"Doc Gaps" : 1' in docs_only
    assert "Top Impacted Modules" not in docs_only
