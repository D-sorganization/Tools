"""Contracts for scripts/qualify_ai_backend_wheel.py (Tools #5684).

Headless: no Rust, no maturin, no network. These pin the anti-fake-pass rule of
#5684 -- "a Linux wheel built under a Windows/macOS job name is not native
qualification" -- as code the harness must obey, and the reporting rule that a
system without real native evidence stays an OPEN blocker instead of dropping off.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "qualify_ai_backend_wheel.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "maturin-ai-backend.yml"
WIN_WHEEL = "ai_backend-2.1.0-cp312-cp312-win_amd64.whl"

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("qualify_ai_backend_wheel", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _pass(module: Any, **overrides: str) -> dict[str, str]:
    return {key: "PASS" for key in module.ORACLE_IDS} | overrides


def _facts(module: Any, **overrides: Any) -> dict[str, Any]:
    """What the clean-venv probe prints for a native Windows 3.12 build."""
    facts = {
        "runner_os": "Windows",
        "runner_arch": "AMD64",
        "machine": "AMD64",
        "python_executable": "C:/Python312/python.exe",
        "python_version": "3.12.10",
        "wheel_file": WIN_WHEEL,
        "wheel_tags": ["cp312", "win_amd64"],
        "compatible_tags": ["cp312-cp312-win_amd64"],
    }
    facts.update(overrides)
    assert set(facts) >= module.CI_COMPATIBLE_EVIDENCE_KEYS
    return facts


def _record(
    module: Any,
    *,
    version: str = "3.12",
    oracles: dict[str, str] | None = None,
    **fact_overrides: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = module.evidence_record(
        _facts(module, **fact_overrides),
        python_requested=version,
        oracles=oracles or _pass(module),
    )
    return record


def _win_wheel(version: str) -> str:
    """Wheel basename a native Windows build of ``version`` produces."""
    tag = f"cp{version.replace('.', '')}"
    return f"ai_backend-2.1.0-{tag}-{tag}-win_amd64.whl"


def _windows(
    module: Any, versions: tuple[str, ...] = ("3.12",), **kwargs: Any
) -> list[dict[str, Any]]:
    """Records shaped like a real native build of each requested version."""
    return [
        _record(module, version=v, wheel_file=_win_wheel(v), **kwargs) for v in versions
    ]


def test_wheel_platform_tags_reads_every_pep427_field() -> None:
    module = _load()
    assert module.wheel_platform_tags(WIN_WHEEL) == ("win_amd64",)
    universal = "ai_backend-2.1.0-cp311-cp311-macosx_11_0_arm64.macosx_13_0_x86_64.whl"
    assert module.wheel_platform_tags(universal) == (
        "macosx_11_0_arm64",
        "macosx_13_0_x86_64",
    )
    for bad in ("ai_backend-2.1.0-cp312-win_amd64.whl", "x.zip"):
        with pytest.raises(ValueError):
            module.wheel_platform_tags(bad)


def test_native_prefixes_are_declared_per_system_and_fail_closed_otherwise() -> None:
    """Guessing tags for an unlisted OS would manufacture a native verdict."""
    module = _load()
    assert set(module.WHEEL_OS_TAG_PREFIXES) == set(module.DOCUMENTED_SYSTEMS)
    with pytest.raises(ValueError):
        module.native_platform_prefixes("FreeBSD")


@pytest.mark.parametrize(
    ("tag", "system", "expected"),
    [
        ("win_amd64", "Windows", True),
        ("manylinux_2_28_x86_64", "Windows", False),
        ("macosx_11_0_arm64", "Windows", False),
        ("macosx_11_0_arm64", "Darwin", True),
        ("manylinux_2_28_x86_64", "Linux", True),
        ("any", "Windows", False),
    ],
)
def test_wheel_is_native_only_for_its_own_platform_tags(
    tag: str, system: str, expected: bool
) -> None:
    module = _load()
    assert (
        module.wheel_is_native(f"ai_backend-2.1.0-cp312-cp312-{tag}.whl", system)
        is expected
    )


def test_evidence_record_refuses_a_foreign_wheel_under_a_native_label() -> None:
    """The #5684 fake pass: a manylinux wheel filed as a Windows build."""
    module = _load()
    for foreign in ("manylinux_2_28_x86_64", "any"):
        with pytest.raises(module.NativeMismatchError):
            _record(module, wheel_file=f"ai_backend-2.1.0-cp312-cp312-{foreign}.whl")


def test_evidence_record_enforces_its_preconditions_and_strict_pass() -> None:
    module = _load()
    facts = _facts(module)
    del facts["compatible_tags"]
    with pytest.raises(ValueError):
        module.evidence_record(facts, python_requested="3.12", oracles=_pass(module))
    record = _record(module)
    assert module.CI_COMPATIBLE_EVIDENCE_KEYS <= set(record)
    assert (record["native"], record["qualified"]) == (True, True)
    assert record["artifact_name"] == "wheel-Windows-AMD64-py3.12"
    broken = _record(module, oracles=_pass(module, **{"2_install": "FAIL"}))
    assert broken["qualified"] is False and broken["failed_oracles"] == ["2_install"]


def test_ci_keys_do_not_drift_from_the_workflow_step_they_mirror() -> None:
    """A silent rename in CI would let local evidence lose a provenance field."""
    module = _load()
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    step = next(
        s["run"]
        for s in workflow["jobs"]["build-wheels"]["steps"]
        if s["name"] == "Record native wheel evidence"
    )
    for key in module.CI_COMPATIBLE_EVIDENCE_KEYS:
        assert f'"{key}"' in step, f"CI evidence step no longer writes {key}"


def test_wheel_gate_reused_for_exports_and_rust_path_still_exists() -> None:
    """Oracles 4 and 5 run the repo's own gate; it must stay that contract."""
    module = _load()
    smoke = (REPO_ROOT / module.WHEEL_SMOKE).read_text(encoding="utf-8")
    for marker in ("ai_backend_available", "RustAgentAdapter", "validate_connection"):
        assert marker in smoke, f"wheel gate no longer checks {marker}"


def test_verdicts_stay_open_without_full_native_coverage() -> None:
    module = _load()
    verdicts = module.platform_verdicts(_windows(module))
    assert verdicts["Darwin"].startswith("OPEN") and verdicts["Linux"].startswith(
        "OPEN"
    )
    # One interpreter is not the documented four, so Windows cannot qualify.
    assert verdicts["Windows"].startswith("OPEN") and "3.13" in verdicts["Windows"]


def test_verdict_is_open_when_an_oracle_did_not_pass() -> None:
    """NOT_RUN is not a pass: a skipped oracle never qualifies a wheel."""
    module = _load()
    oracles = _pass(module, **{"5_rust_path": "NOT_RUN (offline)"})
    records = _windows(module, versions=module.DOCUMENTED_PYTHONS, oracles=oracles)
    verdict = module.platform_verdicts(records)["Windows"]
    assert verdict.startswith("OPEN") and "5_rust_path" in verdict


def test_verdict_qualifies_windows_without_implying_the_other_systems() -> None:
    """Real Windows evidence must never read as three-OS acceptance."""
    module = _load()
    verdicts = module.platform_verdicts(
        _windows(module, versions=module.DOCUMENTED_PYTHONS)
    )
    assert verdicts["Windows"] == "QUALIFIED"
    assert all(verdicts[s].startswith("OPEN") for s in ("Darwin", "Linux"))


def test_summary_points_the_native_blocker_at_the_harness() -> None:
    """There is no native fleet runner, so the row must name the real route."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    report = next(
        s["run"]
        for s in workflow["jobs"]["summary"]["steps"]
        if s["name"] == "Report results"
    )
    assert report.count("qualify_ai_backend_wheel.py") >= 2


def test_main_reports_the_blockers_this_host_cannot_close(tmp_path: Path) -> None:
    """No requested interpreter means no evidence: exit 1 and every row OPEN."""
    module = _load()
    assert module.main(["--python-versions", "", "--outdir", str(tmp_path)]) == 1
    payload = json.loads(
        (tmp_path / "native-wheel-evidence.json").read_text(encoding="utf-8")
    )
    assert payload["records"] == []
    assert all(v.startswith("OPEN") for v in payload["verdicts"].values())
