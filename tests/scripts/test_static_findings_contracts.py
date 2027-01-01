"""Regression contracts for the batch-1254 static findings."""

from __future__ import annotations

import ast
from pathlib import Path

from scripts import analyze_completist_data as scan
from scripts import create_issues_from_assessment as issues
from scripts import enhanced_batch_fix_dry as batch
from scripts import generate_assessment_summary as summary
from scripts import tools_module_inventory_extractors as extract


def _report(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "report.md"
    path.write_text(text, encoding="utf-8")
    return path


def test_ensure_import_after_parenthesized_import_parses() -> None:
    """Inserting after a parenthesized import header must stay valid syntax."""
    source = "from math import (\n    floor,\n    ceil,\n)\nvalue = 5\n"
    result = batch.ensure_import(source, "from pathlib import Path")
    ast.parse(result)
    assert "from pathlib import Path" in result


def test_ensure_import_ignores_nested_imports() -> None:
    """A function-local import must not anchor a top-level insertion."""
    source = "def report():\n    import os\n    return 1\n"
    result = batch.ensure_import(source, "from pathlib import Path")
    ast.parse(result)
    assert result.startswith("from pathlib import Path")


def test_csv_fallback_writes_instead_of_recursing() -> None:
    """The generated safe_write_csv fallback must call the DataFrame writer."""
    result, fixes = batch.fix_csv_patterns("import pandas as pd\nrows.to_csv(dest)\n")
    assert fixes == 1
    assert "df.to_csv(path" in result
    assert "safe_write_csv(df, path, **kwargs)" not in result


def test_json_fallback_imports_path() -> None:
    """The generated safe_write_json fallback uses Path, so it must import it."""
    result, _fixes = batch.fix_json_dump_patterns(
        "import json\njson.dump(data, open(dest, 'w'))\n"
    )
    fallback = result.split("except ImportError:", 1)[1]
    assert "from pathlib import Path" in fallback


def test_path_join_parenthesizes_binary_parts_and_skips_empty() -> None:
    """Joined parts keep their grouping; an empty join is not a replacement."""
    result, fixes = batch.fix_path_join_patterns(
        "import os\np = os.path.join(root, name + suffix)\nq = os.path.join( )\n"
    )
    assert "Path(root) / (name + suffix)" in result
    assert "os.path.join( )" in result
    assert fixes == 1


def test_score_extraction_skips_status_year_and_keeps_sign(tmp_path: Path) -> None:
    """The score is the number labelled as score, with its sign intact."""
    report = _report(tmp_path, "Overall status for 2026\nScore: 8.5/10\n")
    assert summary.extract_score_from_report(report) == 8.5
    negative = _report(tmp_path, "Score: -1.5/10\n")
    assert summary.extract_score_from_report(negative) == -1.5


def test_score_extraction_allows_label_words_before_colon(tmp_path: Path) -> None:
    """Words between Overall and the number still label the score."""
    assert (
        summary.extract_score_from_report(_report(tmp_path, "Overall Grade: 8.5\n"))
        == 8.5
    )
    assert (
        summary.extract_score_from_report(
            _report(tmp_path, "Overall (weighted): 6.0\n")
        )
        == 6.0
    )
    assert (
        summary.extract_score_from_report(
            _report(tmp_path, "Overall completeness: 8.0/10\n")
        )
        == 8.0
    )


def test_score_extraction_accepts_pipe_separator_in_table_rows(
    tmp_path: Path,
) -> None:
    """Table-row scores use ``|`` rather than ``:`` as the label separator."""
    assert (
        summary.extract_score_from_report(
            _report(tmp_path, "| **Overall**  | **6.0**      | - |\n")
        )
        == 6.0
    )
    assert (
        summary.extract_score_from_report(
            _report(tmp_path, "| **Overall Grade**   | **6.4/10** |\n")
        )
        == 6.4
    )
    assert (
        summary.extract_score_from_report(
            _report(tmp_path, "| **Overall**    | **7.1** | **6.8** |\n")
        )
        == 7.1
    )


def test_score_extraction_accepts_slash10_heading_without_separator(
    tmp_path: Path,
) -> None:
    """A colon-less ``N/10`` heading still labels the overall score."""
    assert (
        summary.extract_score_from_report(_report(tmp_path, "## Overall 8.5/10\n"))
        == 8.5
    )


def test_score_extraction_still_skips_years_without_separator(tmp_path: Path) -> None:
    """Years are not scores in table rows or ``/10`` headings either."""
    report = _report(tmp_path, "## Overall status for 2026\nScore: 8.5/10\n")
    assert summary.extract_score_from_report(report) == 8.5
    assert (
        summary.extract_score_from_report(
            _report(tmp_path, "## Overall 2026\nScore: 8.5/10\n")
        )
        == 8.5
    )


def test_csv_fixer_is_idempotent_on_rerun() -> None:
    """Re-running the CSV fixer over its own fallback changes nothing."""
    source = "import pandas as pd\ndf = pd.read_csv(path)\nrows.to_csv(dest)\n"
    once, first_fixes = batch.fix_csv_patterns(source)
    assert first_fixes == 2
    twice, second_fixes = batch.fix_csv_patterns(once)
    assert second_fixes == 0
    assert twice == once


def test_severity_extraction_uses_word_boundaries(tmp_path: Path) -> None:
    """Bare severity lines stay on their line; NONCRITICAL is not CRITICAL."""
    report = _report(
        tmp_path, "CRITICAL:\nMINOR: missing caption\nNONCRITICAL: reviewed\n"
    )
    found = summary.extract_issues_from_report(report)
    assert [(i["severity"], i["description"]) for i in found] == [
        ("CRITICAL", ""),
        ("MINOR", "missing caption"),
    ]


def test_classify_category_does_not_match_ci_inside_words() -> None:
    """'Spacing' contains the letters ci but is not CI/CD work."""
    assert issues._classify_category("Notes", "Spacing") == "General"


def test_issue_body_does_not_link_other_repositories() -> None:
    """The generated footer must not point at another repository's workflow."""
    body = issues._generate_issue_body(
        "MINOR", "General", "src", "desc", "2026-01-01T00:00:00"
    )
    assert "Gasification_Model" not in body
    assert "D-sorganization/Tools" in body


def test_parse_grep_line_keeps_windows_drive() -> None:
    """A drive-letter colon belongs to the path, not the field separator."""
    assert scan._parse_grep_line(r"D:\examples\report.py:12: notes: revised") == (
        r"D:\examples\report.py",
        "12",
        "notes: revised",
    )


def test_is_excluded_matches_path_components_not_substrings() -> None:
    """mydocs is not docs; a real docs component still excludes."""
    assert not scan.is_excluded("src/mydocs/overview.py")
    assert scan.is_excluded("src/demo/docs/overview.md")


def test_mermaid_chart_uses_one_label_per_module_prefix() -> None:
    """./src/charts/a.py and src/charts/b.py count under the same label."""
    records = [
        {"file": "./src/charts/a.py"},
        {"file": "src/charts/b.py"},
    ]
    chart = scan.generate_mermaid_charts(records, [], [], [])  # type: ignore[arg-type]
    assert '"charts" : 2' in chart
    assert '"src" : 1' not in chart


def test_typescript_comment_is_not_an_export() -> None:
    """A commented-out export declaration is not a public surface."""
    surfaces, _purpose, blocked = extract.public_surfaces(
        Path("demo.ts"), "// export function demo() {}\nexport function real() {}\n"
    )
    assert [s["name"] for s in surfaces] == ["real"]
    assert not blocked


def test_matlab_multi_output_function_is_found() -> None:
    """function [gain, offset] = fit(x, y) declares fit."""
    surfaces, _purpose, _blocked = extract.public_surfaces(
        Path("fit.m"), "function [gain, offset] = fit(x, y)\nend\n"
    )
    assert [s["name"] for s in surfaces] == ["fit"]


def test_python_dotted_import_resolves_through_all() -> None:
    """import package.part binds package; __all__ naming it must resolve."""
    source = 'import package.part\n__all__ = ["package"]\n'
    surfaces, _purpose, _blocked = extract.public_surfaces(Path("mod.py"), source)
    assert [s["name"] for s in surfaces] == ["package"]


def test_python_underscore_constant_is_not_public() -> None:
    """Without __all__, _INTERNAL must not appear as a public constant."""
    source = "_INTERNAL = 5\nPUBLIC_VALUE = 6\n"
    surfaces, _purpose, _blocked = extract.public_surfaces(Path("mod.py"), source)
    assert [s["name"] for s in surfaces] == ["PUBLIC_VALUE"]
