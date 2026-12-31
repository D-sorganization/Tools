"""Test inventory parsing with source strings and a synthetic set of paths."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest

from scripts import tools_module_inventory_extractors as extract


def test_python_exports_keep_signature_docstring_and_aliases() -> None:
    """Resolve a declared public surface without importing the input module."""
    source = dedent('''\
        """Chart helpers.
        Details for callers.
        """
        from samples import Chart as View, _hidden
        import colors as palette
        class Panel: ...
        class Internal: ...
        LABEL: str = "x"
        OMITTED = 1
        async def plot(data: list[int], *, scale: int = 1): ...
        def _helper(): ...
        __all__: tuple[str, ...] = ("View", "Panel", "plot", "LABEL", "palette")
    ''')
    surfaces, purpose, blocked = extract.public_surfaces(Path("charts.pyi"), source)
    assert not blocked
    assert purpose == "Chart helpers."
    assert surfaces == [
        {"kind": "class", "name": "Panel", "signature": None},
        {"kind": "constant", "name": "LABEL", "signature": None},
        {
            "kind": "function",
            "name": "plot",
            "signature": "data: list[int], *, scale: int=1",
        },
        {"kind": "re-export", "name": "View", "signature": None},
        {"kind": "re-export", "name": "palette", "signature": None},
    ]


def test_python_defaults_include_only_top_level_declarations() -> None:
    """Ignore unexported imports and nested definitions and deduplicate by signature."""
    source = dedent("""\
        import palette
        from sample import Chart
        class _Private: ...
        class Line:
            def color(self): ...
        SCALE = 1
        caption = "demo"
        def plot(x):
            def nested(): ...
        def plot(x): ...
        def plot(x, y): ...
    """)
    surfaces, purpose, blocked = extract.public_surfaces(Path("chart.PY"), source)
    assert purpose is None and not blocked
    assert [(item["name"], item["signature"]) for item in surfaces] == [
        ("Line", None),
        ("SCALE", None),
        ("plot", "x"),
        ("plot", "x, y"),
    ]
    dynamic = source + "\n__all__ = compute_names()\n"
    assert extract.public_surfaces(Path("chart.py"), dynamic) == (surfaces, None, False)
    empty = source + "\n__all__ = []\n"
    assert extract.public_surfaces(Path("chart.py"), empty) == ([], None, False)


@pytest.mark.parametrize(
    ("name", "source", "expected"),
    [
        (
            "plot.tsx",
            "export default async function draw() {}\nexport interface Axis {}\n"
            "const hidden = 1\nexport function draw() {}",
            [("export", "Axis"), ("export", "draw")],
        ),
        (
            "plot.rs",
            "pub struct Axis;\nfn private() {}\npub async fn draw() {}",
            [("fn", "draw"), ("struct", "Axis")],
        ),
        (
            "plot.m",
            "function y = scale(x)\nend\nfunction render(x)\nend",
            [("function", "render"), ("function", "scale")],
        ),
    ],
)
def test_public_names_are_unique_and_sorted(
    name: str, source: str, expected: list[tuple[str, str]]
) -> None:
    """Keep public language-specific exports and omit unexported declarations."""
    items, purpose, blocked = extract.public_surfaces(Path(name), source)
    assert not blocked and purpose is None
    assert [(item["kind"], item["name"]) for item in items] == expected
    assert all(item["signature"] is None for item in items)


@pytest.mark.parametrize(
    ("name", "source", "blocked"),
    [
        ("bad.py", "def broken(", True),
        ("bad.json", '{"title":', True),
        ("ordinary.json", '{"title":"Example"}', False),
        ("list.json", "[]", False),
        ("readme.txt", "class Sample: ...", False),
    ],
)
def test_parse_errors_are_distinct_from_absent_exports(
    name: str, source: str, blocked: bool
) -> None:
    """Signal malformed input separately from valid files with no public surface."""
    assert extract.public_surfaces(Path(name), source) == ([], None, blocked)


@pytest.mark.parametrize(
    ("text", "title"),
    [
        ('{"$id": "chart", "title": "Chart legend"}', "Chart legend"),
        ('{"$id": "chart", "title": 10}', None),
    ],
)
def test_json_schema_id_and_optional_text_title(text: str, title: str | None) -> None:
    """An identifier creates a schema surface even when no text title is available."""
    assert extract.public_surfaces(Path("schema.json"), text) == (
        [{"kind": "schema", "name": "chart", "signature": None}],
        title,
        False,
    )


def test_path_filtering_and_newlines_use_only_local_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Filter a synthetic path list and normalize bytes without decoding them."""
    paths = tuple(
        map(
            Path,
            [
                "src/plot.py",
                "config/view.yml",
                "schemas/chart.json",
                "src/sample.json",
                "vendor/chart.py",
                "tests/plot.py",
                "src/plot_test.py",
                "src/unknown.txt",
            ],
        )
    )
    for path in paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"abc\r\ndef\rghi\n\xff")
    tracked = (*paths, paths[0], Path("src/missing.py"))
    monkeypatch.setattr(extract, "tracked_files", lambda root: tracked)
    assert extract.discover_governed_paths(tmp_path) == (
        Path("config/view.yml"),
        Path("schemas/chart.json"),
        Path("src/plot.py"),
    )
    assert extract.normalized_bytes(tmp_path / paths[0]) == b"abc\ndef\nghi\n\xff"


def test_index_matches_exact_stems_and_import_tokens_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Combine normalized names and imports while avoiding ambiguous stems."""
    files = {
        "tests/test_axis-label.py": "import demo.axis_label\n",
        "tests/other.py": "from shared.python.demo.axis_label import draw\n",
        "src/demo/axis_label_test.py": "pass\n",
        "tests/test_core.py": "import demo.axis_labels\n",
        "tests/test_xy.py": "pass\n",
        "tests/readme.txt": "import demo.axis_label",
        "src/extra.py": "import demo.axis_label",
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    tracked = (*map(Path, files), Path("tests/absent.py"))
    monkeypatch.setattr(extract, "tracked_files", lambda root: tracked)
    index = extract.build_test_index(tmp_path)
    assert index.by_stem["axis_label"] == (
        "src/demo/axis_label_test.py",
        "tests/test_axis-label.py",
    )
    assert extract.mapped_test_paths(
        Path("src/shared/python/demo/axis-label.py"), index
    ) == ["src/demo/axis_label_test.py", "tests/other.py", "tests/test_axis-label.py"]
    assert extract.mapped_test_paths(Path("src/other/core.py"), index) == []
    assert extract.mapped_test_paths(Path("src/other/xy.py"), index) == []
    assert extract.mapped_test_paths(Path("src/demo/axis_labels.py"), index) == [
        "tests/test_core.py"
    ]
