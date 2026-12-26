"""Contracts for scripts/qualify_ai_backend_wheel.py (Tools #5684).

Headless: no Rust, no maturin, no network. These pin the anti-fake-pass rule of
#5684 -- "a Linux wheel built under a Windows/macOS job name is not native
qualification" -- as code the harness must obey, and the reporting rule that a
system without real native evidence stays an OPEN blocker instead of dropping off.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "qualify_ai_backend_wheel.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "maturin-ai-backend.yml"
WIN_WHEEL = "ai_backend-2.1.0-cp312-cp312-win_amd64.whl"
# Both producers store ``str(packaging.tags.Tag)``, so the fixtures must spell
# tags the same way or they certify a shape no real record ever has.
WIN_TAG = "cp312-cp312-win_amd64"

# The probe files ``sys.executable``, and every OS prints that path in its own
# layout, so a fixture's default interpreter path follows the OS it claims. The
# launcher is unversioned so one default serves fixtures of every matrix row.
NATIVE_INTERPRETER_PATHS = {
    "Windows": "C:/Python312/python.exe",
    "Linux": "/opt/hostedtoolcache/Python/3.12.10/x64/bin/python",
    "Darwin": "/Users/runner/hostedtoolcache/Python/3.12.10/x64/bin/python",
}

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
        "python_executable": NATIVE_INTERPRETER_PATHS["Windows"],
        "python_version": "3.12.10",
        "wheel_file": WIN_WHEEL,
        "wheel_tags": [WIN_TAG],
        "compatible_tags": [WIN_TAG],
    }
    facts.update(overrides)
    if "python_executable" not in overrides:
        facts["python_executable"] = NATIVE_INTERPRETER_PATHS[facts["runner_os"]]
    assert set(facts) >= module.CI_COMPATIBLE_EVIDENCE_KEYS
    return facts


def _record(
    module: Any,
    *,
    version: str = "3.12",
    oracles: dict[str, str] | None = None,
    **fact_overrides: Any,
) -> dict[str, Any]:
    """A Windows record whose interpreter facts really are ``version``.

    Every derived fact is keyed on the requested row so a fixture cannot qualify
    a version it never ran, unless a test overrides that fact on purpose.
    """
    tag = f"cp{version.replace('.', '')}"
    facts = {
        "python_version": f"{version}.10",
        "wheel_tags": [f"{tag}-{tag}-win_amd64"],
        "compatible_tags": [f"{tag}-{tag}-win_amd64"],
        **fact_overrides,
    }
    record: dict[str, Any] = module.evidence_record(
        _facts(module, **facts),
        python_requested=version,
        oracles=oracles or _pass(module),
    )
    return record


def _win_wheel(version: str) -> str:
    """Wheel basename a native Windows build of ``version`` produces."""
    tag = f"cp{version.replace('.', '')}"
    return f"ai_backend-2.1.0-{tag}-{tag}-win_amd64.whl"


def _mac_wheel(version: str) -> str:
    """Wheel basename a native macOS arm64 build of ``version`` produces."""
    tag = f"cp{version.replace('.', '')}"
    return f"ai_backend-2.1.0-{tag}-{tag}-macosx_11_0_arm64.whl"


def _mac_record(
    module: Any, version: str = "3.12", machine: str = "arm64", **fact_overrides: Any
) -> Any:
    """A trusted-looking macOS arm64 record for ``version``."""
    tag = f"cp{version.replace('.', '')}"
    facts = _facts(
        module,
        **{
            "runner_os": "Darwin",
            "runner_arch": "ARM64",
            "machine": machine,
            "wheel_file": _mac_wheel(version),
            "wheel_tags": [f"{tag}-{tag}-macosx_11_0_arm64"],
            "compatible_tags": [f"{tag}-{tag}-macosx_11_0_arm64"],
            "python_version": f"{version}.10",
            **fact_overrides,
        },
    )
    return module.evidence_record(
        facts, python_requested=version, oracles=_pass(module)
    )


def _windows(
    module: Any, versions: tuple[str, ...] = ("3.12",), **kwargs: Any
) -> list[dict[str, Any]]:
    """Records shaped like a real native build of each requested version."""
    return [
        _record(module, version=v, wheel_file=_win_wheel(v), **kwargs) for v in versions
    ]


def _os(name: str) -> Any:
    """os seam so a test can choose the host shape instead of inheriting it."""
    return SimpleNamespace(name=name, pathsep=";" if name == "nt" else ":", environ={})


def _shutil(found: dict[str, str] | None = None) -> Any:
    """shutil seam: PATH hits answered from ``found``, rmtree is a recorded no-op."""
    table = found or {}
    removed: list[str] = []
    return SimpleNamespace(
        which=lambda name: table.get(name),
        rmtree=lambda path, ignore_errors=False: removed.append(str(path)),
        removed=removed,
    )


def _process(returncode: int, stdout: str = "", stderr: str = "") -> Any:
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def _runner(
    rules: list[tuple[str, Any]], effects: dict[str, Callable[[], None]] | None = None
) -> Any:
    """Stand in for ``_run`` so the whole harness stays headless.

    ``rules`` are (needle, process) matched in order, so a needle has to be
    unique enough not to swallow an earlier command. An unmatched command
    raises: the tests then fail loudly when the harness changes shape instead of
    quietly passing on a command it no longer runs. ``run.cmds`` records them.
    """
    calls: list[str] = []
    hooks = effects or {}

    def run(cmd: list[Any], **kwargs: Any) -> Any:
        joined = " ".join(str(part) for part in cmd)
        calls.append(joined)
        for needle, proc in rules:
            if needle in joined:
                hook = hooks.get(needle)
                if hook is not None:
                    hook()
                return proc
        raise AssertionError(f"unexpected command: {joined}")

    run.cmds = calls  # type: ignore[attr-defined]
    return run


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


@pytest.mark.parametrize(
    "forge",
    [
        # A stored PASS verdict over a failed oracle is a claim, not evidence.
        lambda record: (
            record["oracles"].update({"2_install": "FAIL"}),
            record.update({"qualified": True, "failed_oracles": []}),
        )[-1],
        # No oracle results at all can never read as a pass.
        lambda record: record.update({"qualified": True, "oracles": {}}),
        # A truthy non-bool verdict flag is not a PASS either.
        lambda record: record.update({"qualified": 1, "oracles": {}}),
    ],
)
def test_verdict_recomputes_from_oracles_not_a_stored_qualified_flag(
    forge: Callable[[dict[str, Any]], Any],
) -> None:
    """Forged ``qualified`` flags must not flip the published verdict (#5684)."""
    module = _load()
    records = _windows(module, versions=module.DOCUMENTED_PYTHONS)
    for record in records:
        forge(record)
    verdict = module.platform_verdicts(records)["Windows"]
    assert verdict.startswith("OPEN"), verdict


@pytest.mark.parametrize(
    "forge",
    [
        # A renamed Linux wheel under Windows-shaped PASS oracles.
        lambda record: record.update(
            {
                "wheel_file": record["wheel_file"].replace(
                    "win_amd64", "manylinux_2_28_x86_64"
                )
            }
        ),
        # Another project's native wheel is not ai_backend evidence.
        lambda record: record.update(
            {"wheel_file": record["wheel_file"].replace("ai_backend-", "other-", 1)}
        ),
        # A PASS oracle map cannot carry a wheel from another release.
        lambda record: record.update(
            {"wheel_file": record["wheel_file"].replace("-2.1.0-", "-9.9.9-")}
        ),
        # Linux can print x86_64; Windows evidence must name an AMD64 host.
        lambda record: record.update({"machine": "x86_64"}),
        # Compatible tags must describe the named wheel, not a macOS build.
        lambda record: record.update(
            {
                "compatible_tags": [
                    tag.replace("win_amd64", "macosx_11_0_arm64")
                    for tag in record["compatible_tags"]
                ]
            }
        ),
        # Non-string oracle/version facts are not a PASS or a release.
        lambda record: record["oracles"].update({"2_install": True}),
        lambda record: record.update({"python_version": float("nan")}),
    ],
)
def test_verdict_recomputes_wheel_and_host_binding_not_just_oracles(
    forge: Callable[[dict[str, Any]], Any],
) -> None:
    """All-PASS oracles over forged wheel/host facts must stay OPEN (#5684)."""
    module = _load()
    records = _windows(module, versions=module.DOCUMENTED_PYTHONS)
    for record in records:
        forge(record)
        record.update({"qualified": True, "failed_oracles": []})
    verdict = module.platform_verdicts(records)["Windows"]
    assert verdict.startswith("OPEN"), verdict


def test_verdict_names_the_recomputed_failed_oracle_not_a_stored_list() -> None:
    """The OPEN detail comes from the oracles, not a stored (empty) list."""
    module = _load()
    records = _windows(module, versions=module.DOCUMENTED_PYTHONS)
    for record in records:
        record["oracles"] = _pass(module, **{"5_rust_path": "NOT_RUN (offline)"})
        record["qualified"] = True
        record["failed_oracles"] = []
    verdict = module.platform_verdicts(records)["Windows"]
    assert verdict.startswith("OPEN") and "5_rust_path" in verdict


def test_verdict_fails_closed_on_a_record_without_verdict_fields() -> None:
    """A record stripped of oracles/qualified is OPEN, never a crash or a pass."""
    module = _load()
    stripped = [{"system": "Windows", "python_requested": "3.12", "qualified": True}]
    verdicts = module.platform_verdicts(stripped)  # type: ignore[arg-type]
    assert verdicts["Windows"].startswith("OPEN")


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
    # Isolate this host's run: retention from committed evidence is covered by
    # test_main_retains_other_platforms_records_when_a_host_writes_evidence.
    assert (
        module.main(
            [
                "--python-versions",
                "",
                "--outdir",
                str(tmp_path),
                "--retain-from",
                "",
            ]
        )
        == 1
    )
    payload = json.loads(
        (tmp_path / "native-wheel-evidence.json").read_text(encoding="utf-8")
    )
    assert payload["records"] == []
    assert all(v.startswith("OPEN") for v in payload["verdicts"].values())


# --- #5684: a dispatch names a platform, so the host must actually be it ---


def test_require_platform_refuses_a_host_that_is_not_the_requested_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A macOS dispatch must never file evidence from a Windows/Linux host."""
    module = _load()
    monkeypatch.setattr(module.platform, "system", lambda: "Windows")
    outdir = tmp_path / "out"

    assert (
        module.main(
            [
                "--python-versions",
                "",
                "--outdir",
                str(outdir),
                "--retain-from",
                "",
                "--require-platform",
                "Darwin",
            ]
        )
        == 2
    )
    assert not outdir.exists(), "a refused run must not create evidence"


def test_require_platform_accepts_the_host_that_reports_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The positive control: Darwin on Darwin still writes the OPEN payload."""
    module = _load()
    monkeypatch.setattr(module.platform, "system", lambda: "Darwin")
    outdir = tmp_path / "out"

    assert (
        module.main(
            [
                "--python-versions",
                "",
                "--outdir",
                str(outdir),
                "--retain-from",
                "",
                "--require-platform",
                "Darwin",
            ]
        )
        == 1
    )
    payload = json.loads(
        (outdir / "native-wheel-evidence.json").read_text(encoding="utf-8")
    )
    assert payload["host"]["system"] == "Darwin"
    assert payload["verdicts"]["Darwin"].startswith("OPEN")


def test_require_platform_rejects_an_undocumented_platform(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Guessing a platform would be the same fake pass as guessing wheel tags."""
    module = _load()
    with pytest.raises(SystemExit):
        module.main(["--require-platform", "FreeBSD", "--outdir", str(tmp_path)])
    assert "invalid choice" in capsys.readouterr().err


# --- review item 2: a POSIX host with a plain CPython found no interpreter ---


def test_resolve_interpreter_accepts_a_versioned_name_on_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """python.org/Homebrew CPython has neither uv nor the Windows py launcher."""
    module = _load()
    exe = tmp_path / "python3.12"
    exe.write_text("", encoding="utf-8")
    monkeypatch.setattr(module, "os", _os("posix"))
    monkeypatch.setattr(module, "shutil", _shutil({"python3.12": str(exe)}))
    monkeypatch.setattr(
        module,
        "_run",
        _runner(
            [
                ("version_info", _process(0, "3.12")),
                ("sys.executable", _process(0, str(exe))),
            ]
        ),
    )
    assert module.resolve_interpreter("3.12") == str(exe)


def test_resolve_interpreter_keeps_uv_as_the_preferred_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """uv wins when present; the _work/_tool interpreters are the reason."""
    module = _load()
    uv = tmp_path / "uv"
    uv.write_text("", encoding="utf-8")
    managed = tmp_path / "cpython-3.12" / "bin" / "python3"
    managed.parent.mkdir(parents=True)
    managed.write_text("", encoding="utf-8")
    pathed = tmp_path / "python3.12"
    pathed.write_text("", encoding="utf-8")
    monkeypatch.setattr(module, "os", _os("posix"))
    monkeypatch.setattr(
        module, "shutil", _shutil({"uv": str(uv), "python3.12": str(pathed)})
    )
    runner = _runner(
        [
            ("version_info", _process(0, "3.12")),
            ("find 3.12", _process(0, str(managed))),
            ("sys.executable", _process(0, str(pathed))),
        ]
    )
    monkeypatch.setattr(module, "_run", runner)
    assert module.resolve_interpreter("3.12") == str(managed)
    assert not any("sys.executable" in cmd for cmd in runner.cmds)


def test_resolve_interpreter_does_not_invent_an_unknown_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A version that is not on the host must not be probed, let alone claimed."""
    module = _load()
    monkeypatch.setattr(module, "os", _os("posix"))
    monkeypatch.setattr(module, "shutil", _shutil({}))
    runner = _runner([])
    monkeypatch.setattr(module, "_run", runner)
    assert module.resolve_interpreter("3.99") is None
    assert runner.cmds == []


def test_resolve_interpreter_rejects_a_path_hit_that_reports_another_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """python3.12 on PATH that is really 3.11 cannot be filed as 3.12 coverage."""
    module = _load()
    exe = tmp_path / "python3.12"
    exe.write_text("", encoding="utf-8")
    monkeypatch.setattr(module, "os", _os("posix"))
    monkeypatch.setattr(module, "shutil", _shutil({"python3.12": str(exe)}))
    monkeypatch.setattr(
        module,
        "_run",
        _runner(
            [
                ("version_info", _process(0, "3.11")),
                ("sys.executable", _process(0, str(exe))),
            ]
        ),
    )
    assert module.resolve_interpreter("3.12") is None


# --- review item 1: any non-zero pip exit used to prove the mismatch oracle ---


def test_mismatch_oracle_passes_only_on_pips_unsupported_wheel_refusal() -> None:
    module = _load()
    refusal = (
        "ERROR: ai_backend-2.1.0-cp312-cp312-win_amd64.whl is not a supported "
        "wheel on this platform."
    )
    assert (
        module.mismatch_verdict(
            exit_code=1, pip_text=refusal, other_version="3.13", version="3.12"
        )
        == "PASS"
    )


def test_mismatch_oracle_does_not_pass_when_pip_never_ran() -> None:
    """The fail-open: a missing pip module exits non-zero without proving tags."""
    module = _load()
    for code, text in (
        (1, "/usr/bin/python3.13: No module named pip"),
        (2, "no such option: --dry-run"),
        (1, ""),
    ):
        verdict = module.mismatch_verdict(
            exit_code=code, pip_text=text, other_version="3.13", version="3.12"
        )
        assert verdict.startswith("NOT_RUN"), verdict


def test_mismatch_oracle_fails_when_the_other_interpreter_took_the_wheel() -> None:
    module = _load()
    verdict = module.mismatch_verdict(
        exit_code=0,
        pip_text="Would install ai_backend-2.1.0",
        other_version="3.13",
        version="3.12",
    )
    assert verdict == "FAIL (3.13 took 3.12 wheel)"


def _qualify_setup(
    module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mismatch: Any
) -> tuple[Any, Path]:
    """Wire qualify_interpreter for a Windows 3.12 build with one probe answer."""
    monkeypatch.setattr(module, "os", _os("nt"))
    monkeypatch.setattr(
        module, "resolve_interpreter", lambda version: f"/opt/cpython-{version}/bin/itp"
    )
    monkeypatch.setattr(
        module,
        "interpreter_candidates",
        lambda version: [f"/opt/cpython-{version}/bin/itp"],
    )
    dist = tmp_path / "dist" / "3.12"
    wheel = dist / _win_wheel("3.12")
    venv_exe = tmp_path / "venv" / "3.12" / "Scripts" / "python.exe"

    def emit_wheel() -> None:
        dist.mkdir(parents=True, exist_ok=True)
        wheel.write_bytes(b"")

    def emit_venv() -> None:
        venv_exe.parent.mkdir(parents=True, exist_ok=True)
        venv_exe.write_text("", encoding="utf-8")

    facts = _facts(module, wheel_file=wheel.name)
    runner = _runner(
        [
            ("-m maturin", _process(0)),
            ("-m venv", _process(0)),
            ("install --no-index", _process(0, "Successfully installed")),
            ("import json, platform, sys", _process(0, json.dumps(facts))),
            ("install -q pytest", _process(0)),
            ("-m pytest", _process(0, "5 passed")),
            ("--no-deps --dry-run", mismatch),
        ],
        effects={"-m maturin": emit_wheel, "-m venv": emit_venv},
    )
    monkeypatch.setattr(module, "_run", runner)
    return runner, wheel


def test_qualify_interpreter_refuses_to_claim_a_mismatch_it_never_observed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Missing pip in the second interpreter leaves 7_mismatch NOT_RUN, not PASS."""
    module = _load()
    runner, _ = _qualify_setup(
        module,
        monkeypatch,
        tmp_path,
        _process(1, "", "No module named pip"),
    )
    record, gaps = module.qualify_interpreter("3.12", tmp_path, other_version="3.13")
    assert record is not None and runner.cmds
    assert record["oracles"]["7_mismatch"].startswith("NOT_RUN")
    assert record["qualified"] is False
    assert record["failed_oracles"] == ["7_mismatch"]
    assert gaps == ["Python 3.12: 7_mismatch"]


def test_qualify_interpreter_qualifies_on_pips_real_tag_refusal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The honest pass: pip named the platform refusal, so every oracle holds."""
    module = _load()
    _qualify_setup(
        module,
        monkeypatch,
        tmp_path,
        _process(
            1, "", f"{_win_wheel('3.12')} is not a supported wheel on this platform."
        ),
    )
    record, gaps = module.qualify_interpreter("3.12", tmp_path, other_version="3.13")
    assert record is not None
    assert record["oracles"]["7_mismatch"] == "PASS"
    assert record["qualified"] is True and gaps == []


def _summary_row(text: str, label: str) -> str:
    rows = [line for line in text.splitlines() if label in line]
    assert len(rows) == 1, label
    return rows[0]


def _evidence(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {"records": records}


def _open_row(text: str, label: str) -> str:
    row = _summary_row(text, label)
    assert "OPEN" in row and "#5684" in row
    assert "QUALIFIED" not in row
    return row


def test_summary_stays_open_when_native_evidence_is_absent(tmp_path: Path) -> None:
    """#5684: no file and a corrupt file both stay OPEN."""
    module = _load()
    absent = module.render_wheel_summary(
        "success", "success", tmp_path / "missing.json"
    )
    for label in ("Native Windows Python matrix", "Native macOS Python matrix"):
        row = _open_row(absent, label)
        assert "success" not in row.lower()

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{", encoding="utf-8")
    corrupt_text = module.render_wheel_summary("success", "success", corrupt)
    _open_row(corrupt_text, "Native Windows Python matrix")


def test_committed_evidence_qualifies_windows_and_keeps_macos_open() -> None:
    """Retained native Windows evidence must be complete and trustworthy.

    #5684 asks for real wheels, not labels. The committed file may flip Windows
    to QUALIFIED only because it carries a native ``cpXY-cpXY-win_amd64`` wheel
    and every oracle PASS for each documented interpreter. macOS has no such
    evidence yet, so it must stay an OPEN blocker. The file is public, so it
    must not carry workstation paths either.
    """
    module = _load()
    path = module.NATIVE_WHEEL_EVIDENCE
    assert path.is_file(), "commit native Windows wheel evidence for #5684"
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload["records"]

    for version in module.DOCUMENTED_PYTHONS:
        matching = [r for r in records if r.get("python_requested") == version]
        assert len(matching) == 1, version
        record = matching[0]
        assert record["system"] == "Windows"
        assert record["runner_os"] == "Windows"
        assert record["wheel_file"] == _win_wheel(version)
        assert set(record["oracles"].values()) == {"PASS"}
        assert "\\" not in str(record.get("python_executable", ""))
        assert "\\" not in str(record.get("notes", ""))

    assert "\\" not in str(payload["host"].get("orchestrator_python", ""))

    text = module.render_wheel_summary("success", "success")
    windows = _summary_row(text, "Native Windows Python matrix")
    assert "QUALIFIED" in windows and "OPEN" not in windows
    _open_row(text, "Native macOS Python matrix")


def test_summary_retains_partial_borrowed_and_foreign_wheels(tmp_path: Path) -> None:
    """A short matrix, a reused cp312 wheel, or a manylinux wheel stays OPEN."""
    module = _load()
    partial = tmp_path / "partial.json"
    partial.write_text(
        json.dumps(_evidence(_windows(module, versions=("3.11", "3.12", "3.13")))),
        encoding="utf-8",
    )
    partial_text = module.render_wheel_summary("success", "success", partial)
    windows = _open_row(partial_text, "Native Windows Python matrix")
    assert "3.10" in windows
    _open_row(partial_text, "Native macOS Python matrix")

    borrowed = []
    for version in module.DOCUMENTED_PYTHONS:
        record = _record(module, version=version, wheel_file=_win_wheel(version))
        record["wheel_file"] = _win_wheel("3.12")
        borrowed.append(record)
    borrowed_path = tmp_path / "borrowed.json"
    borrowed_path.write_text(json.dumps(_evidence(borrowed)), encoding="utf-8")
    borrowed_text = module.render_wheel_summary("success", "success", borrowed_path)
    _open_row(borrowed_text, "Native Windows Python matrix")

    foreign = []
    for version in module.DOCUMENTED_PYTHONS:
        tag = f"cp{version.replace('.', '')}"
        wheel = f"ai_backend-2.1.0-{tag}-{tag}-manylinux_2_28_x86_64.whl"
        foreign.append(
            {
                "system": "Windows",
                "runner_os": "Windows",
                "python_requested": version,
                "wheel_file": wheel,
                "qualified": True,
                "oracles": _pass(module),
            }
        )
    foreign_path = tmp_path / "foreign.json"
    foreign_path.write_text(json.dumps(_evidence(foreign)), encoding="utf-8")
    foreign_text = module.render_wheel_summary("success", "success", foreign_path)
    _open_row(foreign_text, "Native Windows Python matrix")


def test_trusted_records_reject_compatible_tags_from_another_platform() -> None:
    """A hand-edited record cannot borrow a macOS tag for a Windows wheel."""
    module = _load()
    record = _record(module)
    record["compatible_tags"] = ["cp312-cp312-macosx_11_0_arm64"]
    assert module._trusted_native_records([record]) == []


def test_trusted_records_reject_a_wheel_architecture_the_host_cannot_run() -> None:
    """win_amd64 filed from an ARM64 host is not native evidence."""
    module = _load()
    record = _record(module, runner_arch="ARM64", machine="ARM64")
    assert module._trusted_native_records([record]) == []


def test_trusted_records_keep_a_matching_native_wheel() -> None:
    """The positive control: Windows AMD64 evidence still qualifies."""
    module = _load()
    records = _windows(module, versions=module.DOCUMENTED_PYTHONS)
    assert len(module._trusted_native_records(records)) == len(records)


def _native_record(module: Any, system: str, version: str = "3.12") -> dict[str, Any]:
    """One record that qualifies on ``system`` before any fact is edited."""
    if system == "Windows":
        return _record(module, version=version, wheel_file=_win_wheel(version))
    if system == "Darwin":
        return _mac_record(module, version=version)
    tag = f"cp{version.replace('.', '')}"
    wheel = f"ai_backend-2.1.0-{tag}-{tag}-manylinux_2_28_x86_64.whl"
    return _record(
        module,
        version=version,
        runner_os="Linux",
        runner_arch="X64",
        machine="x86_64",
        wheel_file=wheel,
        wheel_tags=[f"{tag}-{tag}-manylinux_2_28_x86_64"],
        compatible_tags=[f"{tag}-{tag}-manylinux_2_28_x86_64"],
    )


@pytest.mark.parametrize(
    ("system", "machine"),
    [
        ("Windows", "x86_64"),
        ("Windows", "aarch64"),
        ("Darwin", "aarch64"),
        ("Darwin", "AMD64"),
        ("Linux", "AMD64"),
        ("Linux", "ARM64"),
    ],
)
def test_trusted_records_reject_a_machine_the_claimed_os_cannot_report(
    system: str, machine: str
) -> None:
    """A Linux host renamed to Windows keeps its `x86_64` machine name (#5684)."""
    module = _load()
    record = _native_record(module, system)
    assert len(module._trusted_native_records([record])) == 1, "positive control"
    record["machine"] = machine
    assert module._trusted_native_records([record]) == []


@pytest.mark.parametrize("machine", [None, 12345, True, "", "   "])
def test_trusted_records_reject_a_machine_fact_that_is_not_a_name(machine: Any) -> None:
    """DbC boundary: a blank or non-string machine proves nothing."""
    module = _load()
    record = _native_record(module, "Windows")
    record["machine"] = machine
    assert module._trusted_native_records([record]) == []


def test_evidence_record_refuses_a_machine_the_claimed_os_cannot_report() -> None:
    """The producer must refuse to file the record, not just the consumer."""
    module = _load()
    with pytest.raises(module.NativeMismatchError):
        _record(module, machine="x86_64")
    with pytest.raises(module.NativeMismatchError):
        _mac_record(module, machine="aarch64")


@pytest.mark.parametrize("machine", [None, 12345, True, "", "   "])
def test_evidence_record_rejects_a_machine_fact_that_is_not_a_name(
    machine: Any,
) -> None:
    module = _load()
    with pytest.raises(module.NativeMismatchError):
        _record(module, machine=machine)


@pytest.mark.parametrize(
    ("requested", "recorded"),
    [
        ("3.13", "3.12.10"),
        ("3.10", "3.12.10"),
        ("3.13", "3.11.15 (main, Jun 12 2025, 15:19:41) [MSC v.1943 64 bit (AMD64)]"),
    ],
)
def test_trusted_records_reject_an_interpreter_from_another_release_series(
    requested: str, recorded: str
) -> None:
    """#5684: a 3.12 interpreter cannot fill the 3.13 row however its wheel is named.

    ``python_version`` is the only recorded fact that names the interpreter which
    actually built and imported the wheel, yet the consumer of the committed JSON
    compared nothing but the wheel filename, so editing one field moved real
    coverage onto a row it was never collected for.
    """
    module = _load()
    record = _native_record(module, "Windows", requested)
    assert len(module._trusted_native_records([record])) == 1, "positive control"
    record["python_version"] = recorded
    assert module._trusted_native_records([record]) == []


@pytest.mark.parametrize(
    "recorded", [None, 3.13, True, float("nan"), "", "   ", "nan", "3.1", "three"]
)
def test_trusted_records_reject_a_python_version_fact_that_is_not_a_release(
    recorded: Any,
) -> None:
    """DbC boundary: a blank, non-string or malformed release proves nothing."""
    module = _load()
    record = _native_record(module, "Windows", "3.13")
    record["python_version"] = recorded
    assert module._trusted_native_records([record]) == []


@pytest.mark.parametrize(
    "recorded",
    [
        "3.13",
        "3.13.3",
        "3.13.3 (main, Jun 12 2025, 15:19:41) [MSC v.1943 64 bit (AMD64)]",
        "  3.13.3  ",
    ],
)
def test_trusted_records_accept_every_spelling_of_the_qualifying_release(
    recorded: str,
) -> None:
    """No false positive: the workflow records ``sys.version`` verbatim (#5684)."""
    module = _load()
    record = _native_record(module, "Windows", "3.13")
    record["python_version"] = recorded
    assert len(module._trusted_native_records([record])) == 1, recorded


def test_evidence_record_refuses_an_interpreter_from_another_release_series() -> None:
    """The producer must not file a 3.12 run under the 3.13 row either."""
    module = _load()
    with pytest.raises(module.NativeMismatchError):
        _record(
            module,
            version="3.13",
            wheel_file=_win_wheel("3.13"),
            python_version="3.12.10",
        )


@pytest.mark.parametrize("recorded", [None, 3.13, True, float("nan"), "", "nan"])
def test_evidence_record_rejects_a_python_version_fact_that_is_not_a_release(
    recorded: Any,
) -> None:
    module = _load()
    with pytest.raises(module.NativeMismatchError):
        _record(
            module,
            version="3.13",
            wheel_file=_win_wheel("3.13"),
            python_version=recorded,
        )


def test_trusted_records_reject_compatible_tags_for_another_interpreter() -> None:
    """A cp313 wheel whose only compatible tag is cp312 never ran on 3.13."""
    module = _load()
    record = _record(module, version="3.13", wheel_file=_win_wheel("3.13"))
    record["compatible_tags"] = ["cp312-cp312-win_amd64"]
    assert module._trusted_native_records([record]) == []


@pytest.mark.parametrize(
    "distribution",
    ["numpy", "torch", "scipy", "pandas", "ai_backend_utils", "ai_backend_rs"],
)
def test_trusted_records_reject_a_wheel_that_is_not_the_ai_backend_crate(
    distribution: str,
) -> None:
    """Evidence about somebody else's wheel cannot qualify the ai_backend matrix.

    #5684 asks for ``ai_backend`` to build, install and import natively, yet the
    consumer of the committed JSON never read the distribution half of the PEP 427
    name: it compared only the interpreter pair and the platform tags. A record
    filing ``numpy`` wheels therefore printed
    ``| Native Windows Python matrix | QUALIFIED |`` with no ``ai_backend`` build
    anywhere in it. ``ai_backend_utils`` and ``ai_backend_rs`` are the prefix
    traps -- they start with the crate's name but are different distributions.
    """
    module = _load()
    record = _native_record(module, "Windows")
    assert len(module._trusted_native_records([record])) == 1, "positive control"
    record["wheel_file"] = record["wheel_file"].replace("ai_backend", distribution, 1)
    assert module._trusted_native_records([record]) == []


def test_trusted_records_keep_a_pep427_spelling_of_the_crate_name() -> None:
    """The rule must not reject a real build over capitalisation.

    PEP 427 escapes the distribution name and the comparison is case-insensitive,
    so ``AI_Backend`` is the same distribution ``ai_backend`` built by maturin.
    Rejecting it would fail the honest evidence to make a fake one impossible.
    """
    module = _load()
    record = _native_record(module, "Windows")
    record["wheel_file"] = record["wheel_file"].replace("ai_backend", "AI_Backend", 1)
    assert len(module._trusted_native_records([record])) == 1


def test_evidence_record_refuses_to_file_a_wheel_that_is_not_the_crate() -> None:
    """The producer must refuse, not just the consumer."""
    module = _load()
    with pytest.raises(module.NativeMismatchError):
        _record(module, wheel_file="numpy-2.1.0-cp312-cp312-win_amd64.whl")
    with pytest.raises(module.NativeMismatchError):
        _mac_record(module, wheel_file="torch-2.1.0-cp312-cp312-macosx_11_0_arm64.whl")


@pytest.mark.parametrize("wheel", [None, 12345, True, "", "   ", "not_a_wheel.whl"])
def test_wheel_under_qualification_rejects_a_name_that_is_not_a_wheel(
    wheel: Any,
) -> None:
    """DbC boundary: only a parseable PEP 427 basename can name the subject."""
    module = _load()
    with pytest.raises(ValueError):
        module.wheel_is_under_qualification(wheel)


# --- #5684: the same discipline for the wheel's release half ---


def _pyproject_release() -> str:
    """The ``[project]`` version maturin stamps into the wheel basename."""
    text = (REPO_ROOT / "rust_core" / "ai_backend" / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    table = re.search(r"^\[project\]\s*$(.*?)^\[", text, re.MULTILINE | re.DOTALL)
    assert table is not None
    declared = re.search(
        r"""^version\s*=\s*["']([^"']+)["']""", table.group(1), re.MULTILINE
    )
    assert declared is not None
    return declared.group(1)


def test_crate_release_is_the_pyproject_version_the_wheel_carries() -> None:
    module = _load()
    assert module.crate_release() == _pyproject_release()
    assert module.wheel_version(WIN_WHEEL) == module.crate_release()
    assert module.wheel_is_current_release(WIN_WHEEL) is True


@pytest.mark.parametrize(
    "release", ["9.9.9", "2.1", "2.1.0rc1", "2.1.0+local", "0.1.0"]
)
def test_evidence_record_refuses_a_wheel_from_another_release(release: str) -> None:
    """A stale or foreign ai_backend build is not this release's evidence."""
    module = _load()
    with pytest.raises(module.NativeMismatchError):
        _record(
            module,
            wheel_file=f"ai_backend-{release}-cp312-cp312-win_amd64.whl",
        )


@pytest.mark.parametrize(
    "wheel", [None, 12345, True, float("nan"), float("inf"), "", "x.zip"]
)
def test_wheel_version_rejects_a_name_that_is_not_a_wheel(wheel: Any) -> None:
    """DbC boundary: bool/NaN/inf/wrong-type names raise, never read as a release."""
    module = _load()
    with pytest.raises(ValueError):
        module.wheel_version(wheel)
    with pytest.raises(ValueError):
        module.wheel_is_current_release(wheel)


def test_trusted_records_reject_a_forged_release(record_version: str = "9.9.9") -> None:
    """The consumer recomputes: a forged release cannot flip the verdict."""
    module = _load()
    record = _native_record(module, "Windows")
    assert len(module._trusted_native_records([record])) == 1, "positive control"
    record["wheel_file"] = record["wheel_file"].replace(
        module.crate_release(), record_version, 1
    )
    assert module._trusted_native_records([record]) == []


def test_summary_stays_open_when_native_evidence_is_another_release(
    tmp_path: Path,
) -> None:
    """Forged evidence for every Python row still renders OPEN, not QUALIFIED."""
    module = _load()
    forged = []
    for version in module.DOCUMENTED_PYTHONS:
        record = _record(module, version=version, wheel_file=_win_wheel(version))
        record["wheel_file"] = record["wheel_file"].replace(
            module.crate_release(), "9.9.9", 1
        )
        forged.append(record)
    path = tmp_path / "other-release.json"
    path.write_text(json.dumps(_evidence(forged)), encoding="utf-8")
    assert module._trusted_native_records(forged) == []
    summary = module.render_wheel_summary("success", "success", path)
    _open_row(summary, "Native Windows Python matrix")


def test_summary_stays_open_when_native_evidence_describes_another_project(
    tmp_path: Path,
) -> None:
    """The published verdict is the thing a forged distribution must not flip."""
    module = _load()
    others = {
        "3.10": "numpy",
        "3.11": "torch",
        "3.12": "scipy",
        "3.13": "pandas",
    }
    assert set(others) == set(module.DOCUMENTED_PYTHONS)
    forged = []
    for version, distribution in others.items():
        record = _record(module, version=version, wheel_file=_win_wheel(version))
        stem = record["wheel_file"]
        record["wheel_file"] = stem.replace("ai_backend", distribution, 1)
        forged.append(record)
    path = tmp_path / "other-project.json"
    path.write_text(json.dumps(_evidence(forged)), encoding="utf-8")
    assert module._trusted_native_records(forged) == []
    summary = module.render_wheel_summary("success", "success", path)
    _open_row(summary, "Native Windows Python matrix")


def test_qualification_target_is_the_crate_under_qualification() -> None:
    """The gate must name the same distribution the crate metadata publishes.

    Two sources for one fact drift apart, so the constant is locked to
    ``rust_core/ai_backend/pyproject.toml`` rather than trusted on its own. The
    crate declares ``ai-backend`` while maturin writes the PEP 427 escaped
    ``ai_backend`` into the wheel basename, so the lock escapes before comparing
    instead of demanding the literal spelling.
    """
    module = _load()
    pyproject = REPO_ROOT / "rust_core" / "ai_backend" / "pyproject.toml"
    # Parsed with a regex, not tomllib: Python 3.10 is in this harness's matrix
    # and tomllib is 3.11+ only, so the module must stay importable there.
    text = pyproject.read_text(encoding="utf-8")
    project_table = re.search(
        r"^\[project\]\s*$(.*?)^\[", text, re.MULTILINE | re.DOTALL
    )
    assert project_table is not None, "ai_backend pyproject must declare [project]"
    declared = re.search(
        r"""^name\s*=\s*["']([^"']+)["']""",
        project_table.group(1),
        re.MULTILINE,
    )
    assert declared is not None, "ai_backend [project] must declare a name"
    escaped = re.sub(r"[-_.]+", "_", declared.group(1)).lower()
    assert module.QUALIFIED_DISTRIBUTION == escaped
    assert module.wheel_is_under_qualification(
        f"{escaped}-2.1.0-cp312-cp312-win_amd64.whl"
    )


def test_interpreter_series_rule_is_the_producers_own_version_probe() -> None:
    """The harness already refuses a launcher that reports another series.

    ``_reports_version`` gates the interpreter the producer selects, so the
    evidence consumer must state the same rule or a hand-edited record bypasses
    the only guard the producer has.
    """
    module = _load()
    assert module.interpreter_reports_series("3.13.3", "3.13") is True
    assert module.interpreter_reports_series("3.12.10", "3.13") is False
    assert module.interpreter_reports_series(True, "3.13") is False


def test_reported_machine_names_agree_with_the_matrix_validator() -> None:
    """Both #5684 gates must state the same OS-to-machine-name contract."""
    from scripts.ci.validate_ai_backend_native_matrix import _RUNNER_ARCH

    module = _load()
    validator_key = {"Linux": "linux", "Windows": "windows", "Darwin": "macos"}
    assert set(module.OS_REPORTED_MACHINES) == set(validator_key)
    for system, names in module.OS_REPORTED_MACHINES.items():
        admitted = {name.casefold() for name in _RUNNER_ARCH[validator_key[system]]}
        assert {name.casefold() for name in names} == admitted, system


def test_committed_native_wheel_evidence_still_qualifies_only_windows() -> None:
    """Guard the claim main publishes: Windows qualified, macOS still OPEN."""
    module = _load()
    payload = json.loads(module.NATIVE_WHEEL_EVIDENCE.read_text(encoding="utf-8"))
    trusted = module._trusted_native_records(payload["records"])
    assert len(trusted) == len(module.DOCUMENTED_PYTHONS)
    verdicts = module.platform_verdicts(trusted)
    assert verdicts["Windows"] == "QUALIFIED"
    assert verdicts["Darwin"].startswith("OPEN")


def test_main_retains_other_platforms_records_when_a_host_writes_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Collecting on macOS must not erase the committed Windows matrix."""
    module = _load()
    committed = tmp_path / "committed.json"
    committed.write_text(
        json.dumps(_evidence(_windows(module, versions=module.DOCUMENTED_PYTHONS))),
        encoding="utf-8",
    )
    monkeypatch.setattr(module.platform, "system", lambda: "Darwin")
    outdir = tmp_path / "out"

    assert (
        module.main(
            [
                "--python-versions",
                "",
                "--outdir",
                str(outdir),
                "--retain-from",
                str(committed),
            ]
        )
        == 1
    )
    payload = json.loads(
        (outdir / "native-wheel-evidence.json").read_text(encoding="utf-8")
    )
    assert {record["system"] for record in payload["records"]} == {"Windows"}
    assert payload["verdicts"]["Windows"] == "QUALIFIED"
    assert payload["verdicts"]["Darwin"].startswith("OPEN")


def test_main_drops_stale_records_for_the_host_it_is_running_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed macOS run must not keep an old macOS pass alive."""
    module = _load()
    committed = tmp_path / "committed.json"
    records = [
        _mac_record(module, version=version) for version in module.DOCUMENTED_PYTHONS
    ]
    committed.write_text(json.dumps(_evidence(records)), encoding="utf-8")
    monkeypatch.setattr(module.platform, "system", lambda: "Darwin")
    outdir = tmp_path / "out"

    assert (
        module.main(
            [
                "--python-versions",
                "",
                "--outdir",
                str(outdir),
                "--retain-from",
                str(committed),
            ]
        )
        == 1
    )
    payload = json.loads(
        (outdir / "native-wheel-evidence.json").read_text(encoding="utf-8")
    )
    assert payload["records"] == []
    assert payload["verdicts"]["Darwin"].startswith("OPEN")


def test_summary_qualifies_only_a_complete_native_platform(tmp_path: Path) -> None:
    """Four native Windows wheels do not qualify macOS or rewrite the Linux row."""
    module = _load()
    complete = tmp_path / "complete.json"
    complete.write_text(
        json.dumps(_evidence(_windows(module, versions=module.DOCUMENTED_PYTHONS))),
        encoding="utf-8",
    )
    text = module.render_wheel_summary("failure", "success", complete)
    qualified = _summary_row(text, "Native Windows Python matrix")
    assert "QUALIFIED" in qualified and "OPEN" not in qualified
    assert "success" not in qualified.lower()
    assert "failure" not in qualified.lower()
    _open_row(text, "Native macOS Python matrix")
    assert "| Native Linux Python matrix | failure |" in text


def test_summary_job_renders_evidence_instead_of_a_static_pass() -> None:
    """The workflow must ask the harness, which is what keeps missing wheels OPEN."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    report = next(
        step["run"]
        for step in workflow["jobs"]["summary"]["steps"]
        if step["name"] == "Report results"
    )
    assert "--render-summary" in report
    assert "qualify_ai_backend_wheel.py" in report


def test_harness_avoids_python_311_only_datetime_utc_import() -> None:
    """3.10 is one of the versions qualified, so the harness must run under it.

    ``datetime.UTC`` is a 3.11 alias; importing it makes the harness die with
    ImportError on a host whose default interpreter is 3.10 -- exactly the
    platform matrix it is supposed to measure.
    """
    source = SCRIPT.read_text(encoding="utf-8")
    assert "from datetime import UTC" not in source
    assert "UTC = timezone.utc" in source


# --- re-collecting #5684 evidence on a real host: a launcher that reports a lie ---

ENSUREPIP_103 = (
    "Error: Command '['C:/venv/Scripts/python.exe', '-m', 'ensurepip', "
    "'--upgrade', '--default-pip']' returned non-zero exit status 103"
)


def _two_interpreters(tmp_path: Path) -> tuple[str, str]:
    """Paths of two existing CPythons that both report the requested version."""
    paths = []
    for name in ("python3.exe", "python-org.exe"):
        path = tmp_path / name
        path.write_text("", encoding="utf-8")
        paths.append(str(path))
    return paths[0], paths[1]


def test_interpreter_candidates_yields_every_cpython_reporting_the_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A host can hold a working install behind a launcher that cannot serve it.

    Handing back only the first hit is what made the version uncollectable: the
    caller never learned that a second interpreter of the same release existed.
    """
    module = _load()
    shim, cpython = _two_interpreters(tmp_path)
    monkeypatch.setattr(module, "os", _os("nt"))
    monkeypatch.setattr(
        module, "shutil", _shutil({"uv": str(tmp_path / "uv"), "python3.13": shim})
    )
    monkeypatch.setattr(
        module,
        "_run",
        _runner(
            [
                ("version_info", _process(0, "3.13")),
                ("python find 3.13", _process(0, shim)),
                ("-3.13 -c", _process(0, cpython)),
                ("python3.exe -c", _process(0, shim)),
            ]
        ),
    )
    assert list(module.interpreter_candidates("3.13")) == [shim, cpython]


def _two_candidate_setup(
    module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    venv_answers: dict[str, Any],
    *,
    candidates: Callable[[str], Any] | None = None,
) -> tuple[Any, str, str]:
    """Drive the 3.13 flow over two candidate interpreters of the same version.

    ``venv_answers`` maps a candidate to what its ``-m venv`` answers, defaulting
    to success for those left out: building the venv is the only proof the harness
    accepts that a launcher can serve the version it reported.
    """
    broken, working = _two_interpreters(tmp_path)
    answers = {broken: _process(0), working: _process(0)} | venv_answers
    dist = tmp_path / "dist" / "3.13"
    wheel = dist / _win_wheel("3.13")
    venv_exe = tmp_path / "venv" / "3.13" / "Scripts" / "python.exe"

    def emit_wheel() -> None:
        dist.mkdir(parents=True, exist_ok=True)
        wheel.write_bytes(b"")

    def emit_venv() -> None:
        venv_exe.parent.mkdir(parents=True, exist_ok=True)
        venv_exe.write_text("", encoding="utf-8")

    # The stubbed probe answer must name the series the fixture claims: a 3.12
    # interpreter cannot file evidence on the 3.13 row (#5684).
    # The stubbed probe answer must name the series this fixture claims: a 3.12
    # interpreter cannot file evidence on the 3.13 row (#5684).
    facts = _facts(
        module,
        wheel_file=wheel.name,
        python_version="3.13.3",
        wheel_tags=["cp313-cp313-win_amd64"],
        compatible_tags=["cp313-cp313-win_amd64"],
    )
    pairs = [(f"{path} -m venv", answer) for path, answer in answers.items()]
    effects = {"-m maturin": emit_wheel}
    effects |= {needle: emit_venv for needle, answer in pairs if answer.returncode == 0}
    runner = _runner(
        pairs
        + [
            ("-m maturin", _process(0)),
            ("install --no-index", _process(0, "Successfully installed")),
            ("import json, platform, sys", _process(0, json.dumps(facts))),
            ("install -q pytest", _process(0)),
            ("-m pytest", _process(0, "5 passed")),
            (
                "--no-deps --dry-run",
                _process(
                    1, "", f"{wheel.name} is not a supported wheel on this platform."
                ),
            ),
        ],
        effects=effects,
    )
    monkeypatch.setattr(module, "os", _os("nt"))
    monkeypatch.setattr(
        module,
        "interpreter_candidates",
        candidates or (lambda version: [broken, working]),
    )
    monkeypatch.setattr(
        module, "resolve_interpreter", lambda version: f"/opt/cpython-{version}/bin/itp"
    )
    monkeypatch.setattr(module, "_run", runner)
    return runner, broken, working


def _venv_attempts(runner: Any) -> list[str]:
    return [cmd for cmd in runner.cmds if "-m venv" in cmd]


def test_qualify_interpreter_moves_past_a_launcher_that_cannot_build_a_venv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The blocker met while re-collecting the #5684 Windows matrix.

    ``uv python find`` answered with a launcher reporting the right version whose
    base executable is gone, so its venv died in ``ensurepip``. Accepting that
    first answer made a host holding a working CPython claim no native evidence.
    """
    module = _load()
    runner, broken, _ = _two_candidate_setup(
        module,
        monkeypatch,
        tmp_path,
        {str(tmp_path / "python3.exe"): _process(1, "", ENSUREPIP_103)},
    )
    record, gaps = module.qualify_interpreter("3.13", tmp_path, other_version="3.12")
    assert record is not None, gaps
    assert gaps == [] and record["qualified"] is True
    attempts = _venv_attempts(runner)
    assert len(attempts) == 2 and broken in attempts[0]


def test_qualify_interpreter_builds_with_the_interpreter_it_verified(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A wheel credited to an interpreter that never worked is not evidence.

    The clean venv is proven before the compile, and the same interpreter is the
    one handed to ``maturin -i`` and named in the record.
    """
    module = _load()
    runner, broken, working = _two_candidate_setup(
        module,
        monkeypatch,
        tmp_path,
        {str(tmp_path / "python3.exe"): _process(1, "", ENSUREPIP_103)},
    )
    record, gaps = module.qualify_interpreter("3.13", tmp_path, other_version="3.12")
    assert record is not None, gaps
    builds = [index for index, cmd in enumerate(runner.cmds) if "-m maturin" in cmd]
    attempts = [index for index, cmd in enumerate(runner.cmds) if "-m venv" in cmd]
    assert len(builds) == 1 and len(attempts) == 2
    assert max(attempts) < builds[0]
    built = runner.cmds[builds[0]]
    assert working in built and broken not in built
    assert working in record["notes"]


def test_qualify_interpreter_never_reaches_for_a_fallback_it_does_not_need(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Enumeration stays lazy: a runner may delete what it lists next.

    Preferring uv over the ``py`` launcher exists because the launcher enumerates
    interpreters parked in a runner's ``_work/_tool`` directory, so falling
    through only on a proven failure keeps the preferred interpreter preferred.
    """
    module = _load()
    advanced: list[bool] = []

    def candidates(version: str) -> Any:
        yield str(tmp_path / "python3.exe")
        advanced.append(True)
        yield str(tmp_path / "python-org.exe")

    runner, _, _ = _two_candidate_setup(
        module, monkeypatch, tmp_path, {}, candidates=candidates
    )
    record, gaps = module.qualify_interpreter("3.13", tmp_path, other_version="3.12")
    assert record is not None, gaps
    assert advanced == []
    assert len(_venv_attempts(runner)) == 1


def test_qualify_interpreter_gives_up_only_after_every_candidate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No usable interpreter means no record, and the gap names what was tried."""
    module = _load()
    refusal = _process(1, "", ENSUREPIP_103)
    runner, _, _ = _two_candidate_setup(
        module,
        monkeypatch,
        tmp_path,
        {
            str(tmp_path / "python3.exe"): refusal,
            str(tmp_path / "python-org.exe"): refusal,
        },
    )
    record, gaps = module.qualify_interpreter("3.13", tmp_path, other_version="3.12")
    assert record is None
    assert len(gaps) == 1 and "clean virtualenv" in gaps[0]
    assert len(_venv_attempts(runner)) == 2
    assert not [cmd for cmd in runner.cmds if "-m maturin" in cmd]


# --- #5684 slice 3: fields the gate never read (runner_arch, wheel_tags) ---

PROVENANCE_FIELDS = (
    "runner_os",
    "runner_arch",
    "machine",
    "python_executable",
    "python_version",
    "wheel_file",
    "wheel_tags",
    "compatible_tags",
)


@pytest.mark.parametrize("field", PROVENANCE_FIELDS)
def test_trusted_records_reject_a_record_missing_a_provenance_field(
    field: str,
) -> None:
    """#5684 asks the record to *state* the OS/arch/interpreter and its wheel tags.

    The consumer only read the fields it checked, so a hand-written record could
    qualify the matrix while omitting the evidence nobody cross-checks -- an
    unevidenced field is unauditable, so it must not count as evidence.
    """
    module = _load()
    assert set(PROVENANCE_FIELDS) == set(module.CI_COMPATIBLE_EVIDENCE_KEYS)
    record = _native_record(module, "Windows")
    assert len(module._trusted_native_records([record])) == 1, "positive control"
    del record[field]
    assert module._trusted_native_records([record]) == []


@pytest.mark.parametrize(
    "runner_arch",
    ["ARM64", "arm64", "aarch64", "unknown", "", None, 12345, True, float("nan")],
)
def test_trusted_records_reject_a_runner_arch_contradicting_the_machine(
    runner_arch: Any,
) -> None:
    """One record cannot name two CPUs.

    ``machine`` is bound to the wheel's architecture, but ``runner_arch`` -- the
    field the CI evidence step fills from ``runner.arch`` and the issue names in
    "record actual OS/architecture" -- was never compared to anything, so an
    otherwise self-consistent Windows matrix could claim ARM64 runners.
    """
    module = _load()
    record = _native_record(module, "Windows")
    record["runner_arch"] = runner_arch
    assert module._trusted_native_records([record]) == []


@pytest.mark.parametrize("runner_arch", ["AMD64", "X64", "x86_64", "  X64 "])
def test_trusted_records_keep_runner_arch_spellings_of_the_machines_family(
    runner_arch: str,
) -> None:
    """No false positive: CI writes ``X64`` while the OS prints ``AMD64`` (#6506)."""
    module = _load()
    record = _native_record(module, "Windows")
    record["runner_arch"] = runner_arch
    assert len(module._trusted_native_records([record])) == 1, runner_arch


@pytest.mark.parametrize(
    "wheel_tags",
    [
        [],
        "cp312-cp312-win_amd64",
        [None],
        [123],
        [True],
        ["cp312"],
        ["win_amd64"],
        ["cp312-cp312-manylinux_2_28_x86_64"],
        ["cp313-cp313-win_amd64"],
        ["cp312-abi3-win_amd64"],
        ["cp312-cp312-win_amd64", "cp312-cp312-macosx_11_0_arm64"],
    ],
)
def test_trusted_records_reject_wheel_tags_that_are_not_the_wheels_own(
    wheel_tags: Any,
) -> None:
    """The recorded tag set must describe the wheel the record names.

    ``wheel_tags`` was the remaining unread field: every other check derived from
    ``wheel_file``, so a record filing an all-manylinux tag set beside a
    ``win_amd64`` wheel still printed QUALIFIED.
    """
    module = _load()
    record = _native_record(module, "Windows")
    record["wheel_tags"] = wheel_tags
    assert module._trusted_native_records([record]) == []


def test_trusted_records_reject_a_compatible_tag_the_record_never_listed() -> None:
    """Both tag lists come from one probe; a split between them is a hand edit.

    ``win32`` is a tag this wheel really has, so every old check passes -- only
    the recorded ``wheel_tags`` list fails to mention it, which is exactly what
    the probe can never produce (it files every tag of the wheel).
    """
    module = _load()
    record = _native_record(module, "Windows")
    record["wheel_file"] = "ai_backend-2.1.0-cp312-cp312-win_amd64.win32.whl"
    record["wheel_tags"] = ["cp312-cp312-win_amd64"]
    record["compatible_tags"] = ["cp312-cp312-win32"]
    assert module._trusted_native_records([record]) == []


def test_trusted_records_keep_every_tag_of_a_real_multi_platform_wheel() -> None:
    """No false positive: the probe lists all of the wheel's tags."""
    module = _load()
    record = _native_record(module, "Windows")
    record["wheel_file"] = "ai_backend-2.1.0-cp312-cp312-win_amd64.win32.whl"
    record["wheel_tags"] = ["cp312-cp312-win32", "cp312-cp312-win_amd64"]
    record["compatible_tags"] = ["cp312-cp312-win_amd64"]
    assert len(module._trusted_native_records([record])) == 1


def test_evidence_record_refuses_a_runner_arch_contradicting_the_host() -> None:
    """The producer must refuse to file a two-CPU record, not just the consumer."""
    module = _load()
    with pytest.raises(module.NativeMismatchError):
        _record(module, runner_arch="ARM64")
    with pytest.raises(module.NativeMismatchError):
        _mac_record(module, runner_arch="X64")


def test_evidence_record_refuses_tags_that_do_not_describe_the_wheel() -> None:
    """The producer files from one probe; incoherent lists never leave it."""
    module = _load()
    with pytest.raises(module.NativeMismatchError):
        _record(module, wheel_tags=["cp312-cp312-manylinux_2_28_x86_64"])
    with pytest.raises(module.NativeMismatchError):
        _record(module, wheel_tags=["win_amd64"])
    with pytest.raises(module.NativeMismatchError):
        _record(
            module,
            wheel_tags=["cp312-cp312-win_amd64"],
            compatible_tags=["cp312-cp312-win32"],
        )


def test_arch_and_tag_rules_reject_the_forgery_without_strafing_the_committed_matrix(
    tmp_path: Path,
) -> None:
    """The published verdict is what the forgeries must not flip (#5684)."""
    module = _load()
    for forgery in (
        {"runner_arch": "ARM64"},
        {"wheel_tags": ["cp312-cp312-manylinux_2_28_x86_64"]},
    ):
        forged = [
            dict(record, **forgery)
            for record in _windows(module, versions=module.DOCUMENTED_PYTHONS)
        ]
        path = tmp_path / "forged.json"
        path.write_text(json.dumps(_evidence(forged)), encoding="utf-8")
        summary = module.render_wheel_summary("success", "success", path)
        _open_row(summary, "Native Windows Python matrix")

    text = module.render_wheel_summary("success", "success")
    windows = _summary_row(text, "Native Windows Python matrix")
    assert "QUALIFIED" in windows and "OPEN" not in windows


# --- #5684 slice 12231345 follow-up: the interpreter path the gate never read ---

_POSIX_INTERPRETER_PATHS = (
    "/usr/bin/python3.13",
    "/opt/hostedtoolcache/Python/3.12.10/x64/bin/python3.12",
    "/Users/dev/repos/tools/.venv/bin/python",
    "venv/bin/python",
)

_UNUSABLE_INTERPRETER_PATHS = (None, 12345, True, float("nan"), "", "   ")


@pytest.mark.parametrize(
    "executable", [*_POSIX_INTERPRETER_PATHS, *_UNUSABLE_INTERPRETER_PATHS]
)
def test_trusted_records_reject_an_interpreter_windows_cannot_print(
    executable: Any,
) -> None:
    """A Linux launcher path filed as a Windows interpreter is the renamed host.

    ``python_executable`` was the last CI key the consumer never read: editing
    only that field of the committed evidence to ``/usr/bin/python3.13`` left the
    published Windows matrix QUALIFIED, while #5684 asks the record to state the
    interpreter that actually ran -- and no Windows build ever printed a POSIX
    root or a venv ``bin`` directory.
    """
    module = _load()
    record = _native_record(module, "Windows")
    assert len(module._trusted_native_records([record])) == 1, "positive control"
    record["python_executable"] = executable
    assert module._trusted_native_records([record]) == []


@pytest.mark.parametrize(
    ("system", "executable"),
    [
        ("Darwin", "venv/Scripts/python.exe"),
        ("Darwin", "C:/Python312/python.exe"),
        ("Linux", "venv/Scripts/python.exe"),
        ("Linux", "/opt/hostedtoolcache/Python/3.12.10/x64/python.exe"),
    ],
)
def test_trusted_records_reject_a_windows_interpreter_under_a_posix_system(
    system: str, executable: str
) -> None:
    """POSIX venvs print ``bin/python``; an ``.exe`` names the other host."""
    module = _load()
    record = _native_record(module, system)
    assert len(module._trusted_native_records([record])) == 1, "positive control"
    record["python_executable"] = executable
    assert module._trusted_native_records([record]) == []


@pytest.mark.parametrize(
    ("system", "executable"),
    [
        ("Windows", "C:/Python312/python.exe"),
        ("Windows", "D:\\a\\_tool\\Python\\3.12.10\\x64\\python.exe"),
        ("Windows", "venv/Scripts/python.exe"),
        ("Darwin", "venv/bin/python"),
        ("Darwin", "/opt/homebrew/bin/python3.12"),
        ("Linux", "/opt/hostedtoolcache/Python/3.12.10/x64/bin/python3.12"),
        ("Linux", "venv/bin/python"),
    ],
)
def test_trusted_records_keep_interpreter_paths_the_claimed_os_prints(
    system: str, executable: str
) -> None:
    """No false positive: real workstation, CI and redacted venv spellings stay."""
    module = _load()
    record = _native_record(module, system)
    record["python_executable"] = executable
    assert len(module._trusted_native_records([record])) == 1, system


def test_evidence_record_refuses_an_interpreter_path_the_os_cannot_print() -> None:
    """The producer must refuse to file the record, not just the consumer."""
    module = _load()
    with pytest.raises(module.NativeMismatchError):
        _record(module, python_executable="/usr/bin/python3.12")
    with pytest.raises(module.NativeMismatchError):
        _mac_record(module, python_executable="venv/Scripts/python.exe")


def test_interpreter_path_rule_rejects_the_forgery_on_the_committed_matrix(
    tmp_path: Path,
) -> None:
    """The published verdict is what the forgery must not flip (#5684)."""
    module = _load()
    forged = [
        dict(record, python_executable="/usr/bin/python3.13")
        for record in _windows(module, versions=module.DOCUMENTED_PYTHONS)
    ]
    path = tmp_path / "forged.json"
    path.write_text(json.dumps(_evidence(forged)), encoding="utf-8")
    summary = module.render_wheel_summary("success", "success", path)
    _open_row(summary, "Native Windows Python matrix")

    text = module.render_wheel_summary("success", "success")
    windows = _summary_row(text, "Native Windows Python matrix")
    assert "QUALIFIED" in windows and "OPEN" not in windows


# --- #5684 follow-up: the path must name a Python of the recorded series ---

# Every entry is forged into the committed Windows *3.10* record.
_FORGED_WINDOWS_310_PATHS = (
    "C:\\Windows\\System32\\cmd.exe",
    ".exe",
    "C:\\Python311\\python3.11.exe",
    "python3.11.exe",
    "/usr/bin/python3.13",
    "C:\\Python310/Scripts\\python.exe",
)


@pytest.mark.parametrize("executable", _FORGED_WINDOWS_310_PATHS)
def test_one_forged_interpreter_path_reopens_the_committed_windows_row(
    executable: str, tmp_path: Path
) -> None:
    """Editing only ``records[0]["python_executable"]`` must reopen the row."""
    module = _load()
    evidence = json.loads(module.NATIVE_WHEEL_EVIDENCE.read_text(encoding="utf-8"))
    path = tmp_path / "evidence.json"
    label = "Native Windows Python matrix"

    path.write_text(json.dumps(evidence), encoding="utf-8")
    control = module.render_wheel_summary("success", "success", path)
    assert "QUALIFIED" in _summary_row(control, label), "positive control"

    assert evidence["records"][0]["python_requested"] == "3.10"
    evidence["records"][0]["python_executable"] = executable
    path.write_text(json.dumps(evidence), encoding="utf-8")
    forged = module.render_wheel_summary("success", "success", path)
    assert "missing 3.10" in _open_row(forged, label)


@pytest.mark.parametrize(
    ("system", "executable"),
    [
        ("Windows", "C:\\Program Files\\nodejs\\node.exe"),
        ("Windows", "C:\\Python312\\pythonw.exe"),
        ("Windows", "C:\\Python312\\python"),
        ("Windows", "C:\\Python312\\.exe"),
        ("Windows", "C:\\Python312\\"),
        ("Linux", "/bin/sh"),
        ("Linux", "/usr/bin/python3-config"),
        ("Linux", "/usr/bin/python3.11"),
        ("Linux", "/usr/bin/python3.1"),
        ("Linux", "/usr/bin/"),
        ("Linux", "C:\\Python312\\python"),
        ("Linux", "C:/Python312/python"),
        ("Linux", "Scripts\\python"),
        ("Linux", "/opt/python\\bin/python3.12"),
        ("Darwin", "/usr/bin/ruby"),
        ("Darwin", "C:/Python312\\python"),
    ],
)
def test_trusted_records_reject_a_path_that_names_no_matching_python(
    system: str, executable: str
) -> None:
    """Consumer and producer both refuse another program, series or OS layout."""
    module = _load()
    record = _native_record(module, system)
    assert len(module._trusted_native_records([record])) == 1, "positive control"
    record["python_executable"] = executable
    assert module._trusted_native_records([record]) == []
    with pytest.raises(module.NativeMismatchError):
        module.evidence_record(record, python_requested="3.12", oracles=_pass(module))


@pytest.mark.parametrize(
    ("system", "version", "executable"),
    [
        ("Windows", "3.10", "venv/Scripts/python.exe"),
        (
            "Windows",
            "3.10",
            "C:\\hostedtoolcache\\windows\\Python\\3.10.13\\x64\\python.exe",
        ),
        ("Windows", "3.11", "C:\\Python311\\python3.11.exe"),
        ("Windows", "3.12", "C:\\Python312\\Python.EXE"),
        ("Linux", "3.10", "venv/bin/python"),
        ("Linux", "3.10", "/opt/hostedtoolcache/Python/3.10.13/x64/bin/python3"),
        ("Linux", "3.10", "/usr/bin/python3.10"),
        ("Linux", "3.12", "/usr/local/bin/python3.12"),
        ("Darwin", "3.10", "venv/bin/python"),
        ("Darwin", "3.12", "/usr/local/bin/python3.12"),
    ],
)
def test_real_interpreter_paths_still_qualify_their_own_row(
    system: str, version: str, executable: str
) -> None:
    """Rejecting a real hosted-runner path would be worse than the forgery."""
    module = _load()
    record = _native_record(module, system, version)
    record["python_executable"] = executable
    assert len(module._trusted_native_records([record])) == 1


@pytest.mark.parametrize("python_version", [None, "", 3.12])
def test_a_versioned_interpreter_needs_a_recorded_version_to_agree_with(
    python_version: Any,
) -> None:
    """Without a usable ``python_version`` a versioned name fails closed."""
    module = _load()
    native = module.interpreter_path_is_native_to
    assert not native("/usr/bin/python3.12", "Linux", python_version)
    assert native("/usr/bin/python3", "Linux", python_version)
    record = _native_record(module, "Linux")
    record["python_version"] = python_version
    assert module._trusted_native_records([record]) == []


# --- #5684 slice: the retained-wheel handle the record names was never read ---

_FORGED_ARTIFACT_HANDLES = (
    "wheel-Linux-AMD64-py3.12",
    "wheel-Darwin-AMD64-py3.12",
    "wheel-Windows-ARM64-py3.12",
    "wheel-Windows-AMD64-py3.13",
    "wheel-Windows-x86_64-py3.1",
    "wheel-windows-AMD64-py3.12",
    "wheel-Windows-AMD64-py3.12-amd64",
    "wheel-Windows-AMD64-py3.12.1",
    "native-wheel-evidence-Windows",
    "ai_backend-2.1.0-cp312-cp312-win_amd64.whl",
    "",
    "   ",
)


@pytest.mark.parametrize("system", ["Windows", "Linux", "Darwin"])
@pytest.mark.parametrize("version", ["3.10", "3.13"])
def test_producer_records_the_canonical_artifact_handle(
    system: str, version: str
) -> None:
    """The handle is derived from the record, so a real run cannot mis-file it."""
    module = _load()
    record = _native_record(module, system, version)
    expected = module.ARTIFACT_NAME_TEMPLATE.format(
        system=system,
        runner_arch=record["runner_arch"],
        python_version=version,
    )
    assert record["artifact_name"] == expected
    assert module.artifact_names_record(record) is True


@pytest.mark.parametrize("handle", _FORGED_ARTIFACT_HANDLES)
def test_trusted_records_reject_an_artifact_handle_from_another_cell(
    handle: str,
) -> None:
    """A handle is a download target, so a near miss is a dead end, not a pass.

    ``artifact_name`` is the only field that says *which retained artifact* the
    wheel in this record lives in, and the consumer never read it: an auditor
    following ``wheel-Linux-AMD64-py3.12`` out of a Windows row downloads another
    cell's wheel, or nothing at all, and still signs the row off (#5684).
    """
    module = _load()
    record = _native_record(module, "Windows")
    assert len(module._trusted_native_records([record])) == 1, "positive control"
    record["artifact_name"] = handle
    assert module._trusted_native_records([record]) == []
    assert module.artifact_names_record(record) is False


@pytest.mark.parametrize("handle", [None, 12345, True, float("nan"), ["wheel"]])
def test_trusted_records_reject_an_artifact_handle_that_is_not_a_name(
    handle: Any,
) -> None:
    """DbC boundary: a non-string handle names no artifact at all."""
    module = _load()
    record = _native_record(module, "Windows")
    record["artifact_name"] = handle
    assert module._trusted_native_records([record]) == []
    assert module.artifact_names_record(record) is False


def test_trusted_records_reject_a_record_without_an_artifact_handle() -> None:
    """The handle is a provenance field: omitting it leaves nothing to audit."""
    module = _load()
    record = _native_record(module, "Windows")
    del record["artifact_name"]
    assert module._trusted_native_records([record]) == []
    assert module.artifact_names_record(record) is False


@pytest.mark.parametrize(
    ("system", "handle"),
    [
        ("Windows", "wheel-Windows-AMD64-py3.12"),
        ("Windows", "wheel-Windows-X64-py3.12"),
        ("Windows", "wheel-Windows-x86_64-py3.12"),
        ("Darwin", "wheel-Darwin-ARM64-py3.12"),
        ("Darwin", "wheel-Darwin-aarch64-py3.12"),
        ("Linux", "wheel-Linux-X64-py3.12"),
        ("Linux", "wheel-Linux-amd64-py3.12"),
    ],
)
def test_trusted_records_keep_every_arch_spelling_of_the_host_family(
    system: str, handle: str
) -> None:
    """No false positive: CI names the artifact from ``runner.arch`` instead.

    ``X64`` and ``AMD64`` are one CPU family, exactly as
    :func:`arch_names_describe_one_family` already treats them, so the handle is
    bound by family rather than spelling.
    """
    module = _load()
    record = _native_record(module, system)
    record["artifact_name"] = handle
    assert len(module._trusted_native_records([record])) == 1, handle


def test_artifact_handle_rule_ignores_the_committed_windows_matrix() -> None:
    """The committed evidence already names its own handles; none may be dropped."""
    module = _load()
    records = json.loads(module.NATIVE_WHEEL_EVIDENCE.read_text(encoding="utf-8"))[
        "records"
    ]
    assert [r["artifact_name"] for r in records] == [
        f"wheel-Windows-AMD64-py{version}" for version in module.DOCUMENTED_PYTHONS
    ]
    assert all(module.artifact_names_record(record) for record in records)
    verdicts = module.platform_verdicts(module._trusted_native_records(records))
    assert verdicts["Windows"] == module.QUALIFIED


@pytest.mark.parametrize(
    "handle",
    ["wheel-Linux-X64-py3.11", "wheel-Windows-ARM64-py3.10"],
)
def test_one_forged_artifact_handle_reopens_the_committed_windows_row(
    handle: str, tmp_path: Path
) -> None:
    """Editing only ``records[0]["artifact_name"]`` must reopen the row."""
    module = _load()
    evidence = json.loads(module.NATIVE_WHEEL_EVIDENCE.read_text(encoding="utf-8"))
    path = tmp_path / "evidence.json"
    label = "Native Windows Python matrix"

    path.write_text(json.dumps(evidence), encoding="utf-8")
    control = module.render_wheel_summary("success", "success", path)
    assert "QUALIFIED" in _summary_row(control, label), "positive control"

    assert evidence["records"][0]["python_requested"] == "3.10"
    evidence["records"][0]["artifact_name"] = handle
    path.write_text(json.dumps(evidence), encoding="utf-8")
    forged = module.render_wheel_summary("success", "success", path)
    assert "missing 3.10" in _open_row(forged, label)


def test_artifact_handle_template_matches_the_workflow_upload_name() -> None:
    """A silent rename in CI would orphan every committed handle."""
    module = _load()
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    upload = next(
        step
        for step in workflow["jobs"]["build-wheels"]["steps"]
        if step.get("name") == "Upload wheel artifact"
    )
    assert upload["with"]["name"] == module.ARTIFACT_NAME_TEMPLATE.format(
        system="${{ runner.os }}",
        runner_arch="${{ runner.arch }}",
        python_version="${{ matrix.python-version }}",
    )
