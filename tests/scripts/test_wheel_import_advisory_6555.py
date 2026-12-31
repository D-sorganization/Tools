"""Shadow rollout of the shared-wheel import warning (#6555)."""

from __future__ import annotations

import os
import subprocess
import sys
from io import StringIO
from pathlib import Path

import pytest
import yaml

import scripts.ci.wheel_import_advisory as advisory

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
SHARED = Path("src/shared/python")
ROOT = Path(__file__).resolve().parents[2]


def test_replays_incompatible_benchmark_imports() -> None:
    """Catch the eager import pattern from rejected #6562 head 488becab9."""
    source = (
        "from src.example.geometry import Mesh\n"
        "from src.example.model import Run, simulate\n"
        "import os, src.example as example\n"
        "from src import shared\n"
        "import src\n"
    )
    assert advisory.import_lines(source) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize(
    ("package", "module", "symbol"),
    [
        ("humanoid_character_builder", "core.body_parameters", "BodyParameters"),
        ("model_generation", "_lazy_map", "LAZY_IMPORTS"),
        ("programmatic_pid", "document", "PIDDocument"),
        ("rotation_transforms", "reference_frame_operations", "OperationName"),
    ],
)
def test_checkout_shims_and_their_installed_forms(
    package: str, module: str, symbol: str
) -> None:
    """Replay production imports corrected by #3497 and their replacements."""
    target = f"{package}.{module} import {symbol}"
    assert advisory.import_lines(f"from {target}") == [1]
    assert advisory.import_lines(f"from shared.python.{target}") == []


@pytest.mark.parametrize(
    "source",
    [
        "from shared.python.foo import src",
        "from .src import bar",
        "import src_tools, vendor.src",
        "if TYPE_CHECKING:\n    from src import optional",
        "try:\n    import src.foo\nexcept ImportError:\n    import foo",
        "def lazy():\n    import src.foo",
        "'import src.foo'  # from src import bar",
        "import rotation_converter, sidekick, model_generation_tools",
        "import shared.python.model_generation as model_generation",
        "from vendor.model_generation import model_generation",
        "from shared.python import rotation_transforms as rotations",
        "from .programmatic_pid import document",
        "if TYPE_CHECKING:\n    import humanoid_character_builder",
        "try:\n    import model_generation\nexcept ImportError:\n    pass",
        "def load():\n    import rotation_transforms",
        "'import programmatic_pid'  # import model_generation",
    ],
)
def test_ignores_non_eager_or_installed_imports(source: str) -> None:
    """The pilot covers only direct eager dependencies on the checkout root."""
    assert advisory.import_lines(source) == []


def test_shim_warnings_from_module_entry_point(tmp_path: Path) -> None:
    """Report one warning per statement, leaving checkout tests outside the scan."""
    source = SHARED / "example.py"
    control = SHARED / "model_generation/tests/test_example.py"
    (tmp_path / control.parent).mkdir(parents=True)
    (tmp_path / control).write_text("import model_generation\n", encoding="utf-8")
    (tmp_path / source).write_text(
        "raise AssertionError('do not execute')\n"
        "import os, rotation_transforms as rt, model_generation\n"
        "import programmatic_pid as pid, programmatic_pid as diagram\n"
        "from shared.python import model_generation\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-m", "scripts.ci.wheel_import_advisory"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        input=f"{source}\0{control}\0",
        capture_output=True,
        text=True,
        check=True,
    )
    messages = result.stdout.splitlines()
    assert len(messages) == 3
    first, second, summary = messages
    assert first.startswith(f"::warning file={source.as_posix()},line=2::")
    assert "rotation_transforms" in first and "model_generation" in first
    assert second.startswith(f"::warning file={source.as_posix()},line=3::")
    assert second.count("programmatic_pid") == 1
    assert summary.startswith("wheel_import_advisory scanned=1 warnings=2 skipped=0 ")


def test_warning_is_advisory_and_escapes_annotation_paths(tmp_path: Path) -> None:
    """A filename cannot emit another workflow command or change its properties."""
    name = SHARED / "odd, %:path\n::error::.py"
    if os.name == "nt":
        pytest.skip("Windows forbids colon and newline in filenames")
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_text("# preface\nimport src.foo", encoding="utf-8")
    output = StringIO()
    assert advisory.report(tmp_path, [name], output) == 0
    messages = output.getvalue().splitlines()
    assert len(messages) == 2
    assert messages[0].startswith("::warning file=src/shared/python/odd%2C %25%3A")
    assert "%0A%3A%3Aerror%3A%3A.py,line=2::" in messages[0]
    assert "The ud-tools wheel does not ship the src namespace." in messages[0]
    assert "scanned=1 warnings=1 skipped=0" in messages[1]


def test_scope_and_unreadable_inputs_are_distinct(tmp_path: Path) -> None:
    """Out-of-scope paths stay untouched and parse failures never look clean."""
    paths = [
        SHARED / "tests/model.py",
        SHARED / "test_x.py",
        SHARED / "y_test.py",
        SHARED / "pkg/file.pyi",
        Path("src/example.py"),
        SHARED / "../other.py",
        SHARED / "invalid.py",
        SHARED / "missing.py",
        SHARED / "normal.py",
    ]
    for path in paths:
        if path.name == "missing.py":
            continue
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("import" if path.name == "invalid.py" else "import src.foo")
    output = StringIO()
    assert advisory.report(tmp_path, paths, output) == 0
    assert "scanned=1 warnings=1 skipped=2" in output.getvalue()


def test_shadow_step_has_a_separate_off_switch() -> None:
    """PR and merge queue measurements can be disabled without changing gates."""
    workflow = ROOT / ".github/workflows/ci-standard.yml"
    jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
    steps = jobs["quality-gate"]["steps"]
    (step,) = [s for s in steps if "wheel_import_advisory" in s.get("run", "")]
    assert step["continue-on-error"] is True
    assert "vars.DISABLE_WHEEL_IMPORT_ADVISORY" in step["if"]
    assert "github.event.merge_group.base_sha" in step["env"]["BASE_SHA"]
    assert "github.event.pull_request.base.sha" in step["env"]["BASE_SHA"]
    assert "git diff" in step["run"] and '-z "$BASE_SHA" HEAD' in step["run"]


@pytest.mark.skipif(os.name == "nt", reason="symlinks require Windows privileges")
def test_nul_path_replay_does_not_follow_symlinks(tmp_path: Path) -> None:
    """Replay the CI wire format without exposing files via checkout aliases."""
    source = SHARED / "real module.py"
    link = SHARED / "linked.py"
    clean = SHARED / "clean.py"
    (tmp_path / SHARED).mkdir(parents=True)
    (tmp_path / source).write_text("from src.example import missing\n")
    (tmp_path / link).symlink_to(tmp_path / source)
    (tmp_path / clean).write_text("from .example import available\n")
    result = subprocess.run(
        [sys.executable, advisory.__file__],
        cwd=tmp_path,
        input="".join(f"{path}\0" for path in (source, link, clean)),
        check=True,
        text=True,
        capture_output=True,
    )
    assert f"::warning file={source},line=1::" in result.stdout
    assert "scanned=2 warnings=1 skipped=1" in result.stdout
