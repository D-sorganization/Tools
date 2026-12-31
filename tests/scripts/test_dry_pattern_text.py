"""Check source text transformations in memory. Never run the rewritten text."""

from __future__ import annotations

import ast
from collections.abc import Callable
from unittest.mock import patch

import pytest

with patch("logging.basicConfig"):
    from scripts import enhanced_batch_fix_dry as patterns


def _statements(text: str) -> list[str]:
    return [ast.unparse(node) for node in ast.parse(text).body]


@pytest.mark.parametrize("prefix", ["", "import os\nfrom math import floor\n\n"])
@pytest.mark.parametrize("fallback", ["", "alias = ceil"])
def test_import_placement_and_idempotence(prefix: str, fallback: str) -> None:
    """Keep previous imports and insert the optional line before the user code."""
    statement = "from math import ceil"
    text = prefix + "result = ceil(value)\n"
    result = patterns.ensure_import(text, statement, fallback)
    expected = _statements(prefix) + [statement] + _statements(fallback)
    assert _statements(result) == [*expected, "result = ceil(value)"]
    assert patterns.ensure_import(result, statement, fallback) == result


@pytest.mark.parametrize(
    ("rewrite", "source", "expected"),
    [
        (
            patterns.fix_json_load_patterns,
            "with open(src, 'r', encoding='utf-8') as handle:\n"
            "    first = json.load(handle)\nsecond = json.load(open(other))",
            [
                "first = safe_read_json(src, default=None)",
                "second = safe_read_json(other, default=None)",
            ],
        ),
        (
            patterns.fix_json_dump_patterns,
            "json.dump(record, open(dest, 'w'))\n"
            "with open(other, 'w') as stream:\n    json.dump(data, stream, indent=4)",
            [
                "safe_write_json(dest, record, indent=2)",
                "safe_write_json(other, data, indent=4)",
            ],
        ),
        (
            patterns.fix_text_file_patterns,
            "with open(src) as reader:\n    note = reader.read()\n"
            "with open(dest, 'w') as writer:\n    writer.write(note)",
            ["note = safe_read_text(src, default='')", "safe_write_text(dest, note)"],
        ),
        (
            patterns.fix_csv_patterns,
            "a = pd.read_csv(src)\nb = pd.read_csv(other, sep='|')\n"
            "a.to_csv(dest)\nb.to_csv(out, index=False, sep='|')",
            [
                "a = safe_read_csv(src)",
                "b = safe_read_csv(other, sep='|')",
                "safe_write_csv(a, dest)",
                "safe_write_csv(b, out, index=False, sep='|')",
            ],
        ),
        (
            patterns.fix_sys_path_patterns,
            "sys.path.append(str(root))\nsys.path.insert(0, str(helpers))",
            ["ensure_utils_in_path()", "ensure_utils_in_path()"],
        ),
    ],
)
def test_supported_snippets_keep_argument_order_and_options(
    rewrite: Callable[[str], tuple[str, int]], source: str, expected: list[str]
) -> None:
    """Count changed expressions, parse the result and reject repeated edits."""
    original = "import os\n" + source + "\nresult = 7\n"
    transformed, count = rewrite(original)
    assert count == len(expected)
    statements = _statements(transformed)
    assert statements[0] == "import os"
    assert statements[1].startswith("try:\n    from utils.")
    assert statements[2:] == [*expected, "result = 7"]
    assert rewrite(transformed) == (transformed, 0)


@pytest.mark.parametrize("prefix", ["", "from pathlib import Path\n"])
def test_path_operations_preserve_quoted_commas_and_add_one_import(prefix: str) -> None:
    """Distinguish argument separators from commas inside both quote styles."""
    source = (
        prefix + "item = os.path.join(root, 'one, two', \"a,b\", name,)\n"
        "relative = os.path.join(root, name)\n"
        "found = os.path.exists(item)\nparent = os.path.dirname(item)\n"
        "label = os.path.basename(item)"
    )
    transformed, count = patterns.fix_path_join_patterns(source)
    assert count == 5
    assert _statements(transformed) == [
        "from pathlib import Path",
        "item = Path(root) / 'one, two' / 'a,b' / name",
        "relative = Path(root) / name",
        "found = Path(item).exists()",
        "parent = Path(item).parent",
        "label = Path(item).name",
    ]
    assert patterns.fix_path_join_patterns(transformed) == (transformed, 0)


@pytest.mark.parametrize(
    ("rewrite", "source"),
    [
        (patterns.fix_json_load_patterns, "with open(src) as f:\n    x = json.load(g)"),
        (patterns.fix_json_dump_patterns, "json.dump(data, stream, indent=4)"),
        (patterns.fix_text_file_patterns, "with open(src) as f:\n    x = g.read()"),
        (patterns.fix_csv_patterns, "table = pd.read_table(source)"),
        (patterns.fix_path_join_patterns, "location = os.path.abspath(root)"),
        (patterns.fix_sys_path_patterns, "sys.path.insert(2, str(root))"),
    ],
)
def test_other_syntax_is_preserved_verbatim(
    rewrite: Callable[[str], tuple[str, int]], source: str
) -> None:
    """Leave unsupported forms and mismatched file handles unchanged."""
    assert rewrite(source) == (source, 0)
