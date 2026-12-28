"""Contracts for scripts/check_wheel_manylinux_floor.py.

Headless: no Rust, no maturin, no network. These pin the routing defect of
`.github/workflows/maturin-ai-backend.yml`: the Linux wheel's ``manylinux`` tag
was whatever glibc the *build* runner happened to have (``manylinux_2_38`` from
a glibc 2.39 host), so the same commit passed qualification on a glibc 2.43
runner and was refused by pip on a glibc 2.35/2.36 runner. The build job now
pins the tag, and this oracle refuses anything above the pinned floor.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
SCRIPT = SCRIPTS / "check_wheel_manylinux_floor.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "maturin-ai-backend.yml"
WHEEL_2_28 = "ai_backend-2.1.0-cp313-cp313-manylinux_2_28_x86_64.whl"
WHEEL_2_38 = "ai_backend-2.1.0-cp313-cp313-manylinux_2_38_x86_64.whl"

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _load(name: str) -> Any:
    """Load a scripts/ module by path, registering it like a real import."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def floor_module() -> Any:
    _load("qualify_ai_backend_wheel")
    return _load("check_wheel_manylinux_floor")


def _workflow() -> dict[str, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps(job: str) -> list[dict[str, Any]]:
    return _workflow()["jobs"][job]["steps"]


def _step(job: str, needle: str) -> dict[str, Any]:
    matches = [s for s in _steps(job) if needle.lower() in s.get("name", "").lower()]
    assert len(matches) == 1, f"expected one {needle!r} step, found {len(matches)}"
    return matches[0]


# ── floor extraction ────────────────────────────────────────────────────────


def test_manylinux_tag_yields_its_glibc_floor(floor_module: Any) -> None:
    assert floor_module.wheel_glibc_floor(WHEEL_2_28) == (2, 28)


def test_manylinux_floor_reads_the_series_not_the_architecture(
    floor_module: Any,
) -> None:
    wheel = "ai_backend-2.1.0-cp312-cp312-manylinux_2_35_aarch64.whl"
    assert floor_module.wheel_glibc_floor(wheel) == (2, 35)


@pytest.mark.parametrize(
    ("alias", "floor"),
    [
        ("manylinux1", (2, 5)),
        ("manylinux2010", (2, 12)),
        ("manylinux2014", (2, 17)),
    ],
)
def test_legacy_alias_with_architecture_yields_its_floor(
    floor_module: Any, alias: str, floor: tuple[int, int]
) -> None:
    """Real wheel names carry the architecture after the alias."""
    wheel = f"ai_backend-2.1.0-cp313-cp313-{alias}_x86_64.whl"
    assert floor_module.wheel_glibc_floor(wheel) == floor


def _cli_exit(floor_module: Any, tag: str) -> int:
    """Exit code under a 2.38 ceiling, which no floor used here exceeds."""
    wheel = f"ai_backend-2.1.0-cp313-cp313-{tag}.whl"
    return floor_module.main(["--wheel", wheel, "--max-glibc", "2.38"])


@pytest.mark.parametrize(
    "tag",
    ["manylinux_2_28_x86_64", "manylinux_2_28_aarch64", "manylinux2014_aarch64"],
)
def test_well_formed_tag_is_admitted(floor_module: Any, tag: str) -> None:
    """Honest control: the refusals below must not reject real tags."""
    assert _cli_exit(floor_module, tag) == 0


@pytest.mark.parametrize(
    "tag",
    [
        "manylinux1",
        "manylinux2010",
        "manylinux2014",
        "manylinux_2_28",
    ],
)
def test_tag_without_an_architecture_is_refused(floor_module: Any, tag: str) -> None:
    """No host reports a manylinux tag that names no architecture."""
    assert _cli_exit(floor_module, tag) == 1


@pytest.mark.parametrize(
    "tag",
    [
        "manylinux2014_x86_64 ",
        "manylinux_2_28_x86_64 ",
    ],
)
def test_tag_with_a_trailing_space_is_refused(floor_module: Any, tag: str) -> None:
    """The space is part of the tag, so pip would match no host."""
    assert _cli_exit(floor_module, tag) == 1


@pytest.mark.parametrize(
    "tag",
    [
        "manylinux2028_x86_64",
        "manylinux2_x86_64",
    ],
)
def test_unknown_alias_is_refused(floor_module: Any, tag: str) -> None:
    """Only the three aliases that were ever defined name a floor."""
    assert _cli_exit(floor_module, tag) == 1


@pytest.mark.parametrize(
    "tag",
    [
        "manylinux2014_garbage",
        "manylinux2014_",
        "manylinux1_99_x86_64",
        "manylinux1_aarch64",
        "manylinux_2_28_garbage",
        "manylinux_2_28_x86_64_extra",
        "manylinux_2_028_x86_64",
        "manylinux_2_\u0662\u0668_x86_64",
        "xmanylinux_2_28_x86_64",
    ],
)
def test_malformed_tag_is_refused(floor_module: Any, tag: str) -> None:
    """A readable floor inside a tag no host reports proves nothing."""
    assert _cli_exit(floor_module, tag) == 1


@pytest.mark.parametrize(
    "tag",
    [
        "MANYLINUX2014_X86_64",
        "MANYLINUX_2_28_X86_64",
    ],
)
def test_upper_case_tag_is_refused(floor_module: Any, tag: str) -> None:
    """Hosts report lower-case tags and the oracle does not fold case."""
    assert _cli_exit(floor_module, tag) == 1


def test_native_linux_tag_has_no_glibc_floor(floor_module: Any) -> None:
    """A ``linux_x86_64`` wheel is portable to no older glibc at all."""
    with pytest.raises(floor_module.WheelFloorError):
        floor_module.wheel_glibc_floor("ai_backend-2.1.0-cp313-cp313-linux_x86_64.whl")


def test_musllinux_tag_is_not_a_glibc_floor(floor_module: Any) -> None:
    """musllinux wheels link musl, so a glibc host cannot install them."""
    with pytest.raises(floor_module.WheelFloorError):
        floor_module.wheel_glibc_floor(
            "ai_backend-2.1.0-cp313-cp313-musllinux_1_2_x86_64.whl"
        )


def test_non_wheel_basename_is_refused(floor_module: Any) -> None:
    with pytest.raises(floor_module.WheelFloorError):
        floor_module.wheel_glibc_floor("ai_backend-2.1.0.tar.gz")


def test_blank_and_non_string_names_are_refused(floor_module: Any) -> None:
    for value in ("", "   ", None, 42):
        with pytest.raises(floor_module.WheelFloorError):
            floor_module.wheel_glibc_floor(value)


# ── the routing contract: floor must not exceed the fleet ceiling ───────────


def test_pinned_floor_wheel_is_admitted(floor_module: Any) -> None:
    floor_module.assert_installs_on_glibc(WHEEL_2_28, (2, 28))


def test_wheel_above_the_ceiling_is_refused(floor_module: Any) -> None:
    """The regression: manylinux_2_38 was refused by pip on glibc 2.35/2.36."""
    with pytest.raises(floor_module.WheelFloorError) as excinfo:
        floor_module.assert_installs_on_glibc(WHEEL_2_38, (2, 28))
    assert "manylinux_2_28" in str(excinfo.value)
    assert "manylinux_2_38" in str(excinfo.value)


def test_wheel_below_the_ceiling_is_admitted(floor_module: Any) -> None:
    wheel = "ai_backend-2.1.0-cp313-cp313-manylinux_2_17_x86_64.whl"
    floor_module.assert_installs_on_glibc(wheel, (2, 28))


def test_multi_tag_wheel_is_admitted_on_its_lowest_tag(floor_module: Any) -> None:
    """pip picks the highest *compatible* tag, so one fitting tag is enough."""
    wheel = (
        "ai_backend-2.1.0-cp313-cp313-manylinux_2_17_x86_64.manylinux_2_39_x86_64.whl"
    )
    floor_module.assert_installs_on_glibc(wheel, (2, 28))


def test_native_linux_wheel_is_refused_by_the_ceiling_rule(
    floor_module: Any,
) -> None:
    with pytest.raises(floor_module.WheelFloorError):
        floor_module.assert_installs_on_glibc(
            "ai_backend-2.1.0-cp313-cp313-linux_x86_64.whl", (2, 28)
        )


# ── CLI ─────────────────────────────────────────────────────────────────────


def test_cli_exits_zero_for_an_admissible_wheel(
    floor_module: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        assert floor_module.main(["--wheel", WHEEL_2_28, "--max-glibc", "2.28"]) == 0
    assert "manylinux_2_28" in caplog.text


def test_cli_exits_nonzero_for_a_newer_wheel(
    floor_module: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        assert floor_module.main(["--wheel", WHEEL_2_38, "--max-glibc", "2.28"]) == 1
    assert "manylinux_2_38" in caplog.text


@pytest.mark.parametrize("value", ["2", "2.x", "", "three.one"])
def test_cli_refuses_a_malformed_ceiling(
    floor_module: Any, value: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        assert floor_module.main(["--wheel", WHEEL_2_28, "--max-glibc", value]) == 2
    assert "max-glibc" in caplog.text


# ── the workflow must build deterministically and call the oracle ───────────


def test_build_installs_maturin_with_the_zig_extra() -> None:
    step = _step("build-wheels", "install maturin")
    assert "maturin[zig]" in step["run"]


def test_build_pins_the_manylinux_floor_through_zig() -> None:
    step = _step("build-wheels", "build wheel")
    run = step["run"]
    assert "python -m maturin build" in run
    assert "--zig" in run.split()
    assert ["--compatibility", "manylinux_2_28"] == run.split()[
        run.split().index("--compatibility") : run.split().index("--compatibility") + 2
    ]


def test_build_cache_is_not_shared_with_native_linker_builds() -> None:
    """Cargo does not fingerprint a linker change, so the cache key must name zig."""
    # Wave 1 (#6632): restore/save split; both keys must name zig.
    steps = [
        step
        for step in _steps("build-wheels")
        if "Cargo registry" in step.get("name", "")
    ]
    assert len(steps) == 2
    assert all("-zig-" in step["with"]["key"] for step in steps)
    restore = next(s for s in steps if "restore" in str(s.get("uses", "")))
    restore_keys = str(restore["with"]["restore-keys"]).splitlines()
    assert restore_keys and all("-zig-" in key for key in restore_keys)


def test_manylinux_oracle_calls_the_floor_check_with_the_pinned_ceiling() -> None:
    step = _step("build-wheels", "manylinux policy")
    run = step["run"]
    assert "scripts/check_wheel_manylinux_floor.py" in run
    assert "--max-glibc 2.28" in run


def test_qualify_job_still_installs_the_built_wheel() -> None:
    """The floor oracle must not replace the real clean-install qualification."""
    step = _step("linux-wheel-qualify", "clean-install")
    assert "pip install --no-index --find-links wheel-only" in step["run"]


def test_qualify_job_keeps_its_own_runner_assignment() -> None:
    """Qualification must stay a *different* host's install, not a same-host echo."""
    assert (
        _workflow()["jobs"]["linux-wheel-qualify"]["runs-on"]
        == (_workflow()["jobs"]["build-wheels"]["runs-on"])
    )
    assert _workflow()["jobs"]["linux-wheel-qualify"]["needs"] == "build-wheels"


# ── console scripts must not be resolved through PATH ───────────────────────


def test_tools_run_through_the_selected_interpreter() -> None:
    """A seeded tool cache keeps another runner slot's shebangs in ``bin/``.

    Bare ``pip`` then installed into that slot and bare ``maturin`` exited 127,
    so every step must go through ``python -m``.
    """
    bare = re.compile(r"^\s*(?:pip|maturin|auditwheel)\s", re.MULTILINE)
    offenders = [
        f"{job}: {step.get('name')}"
        for job, spec in _workflow()["jobs"].items()
        for step in spec["steps"]
        if job != "linux-wheel-qualify" and bare.search(step.get("run", ""))
    ]
    assert offenders == []
