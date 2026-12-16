"""Failing-first contract tests for the ai_backend native smoke matrix producer.

Refs #5684. No mocks: real cells, the merged verifier as consumer, and a real
``python -O`` subprocess exercise every guard.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from scripts.ai_backend_smoke_matrix import (
    CellSmokeInput,
    SmokeMatrixError,
    build_smoke_matrix_manifest,
    merge_smoke_manifests,
)
from scripts.verify_ai_backend_wheel_manifest import verify_manifest_payload

GIT_SHA, UTC_TS = "a" * 40, "2026-12-16T12:00:00Z"
SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "ai_backend_smoke_matrix.py"
SMOKE = ("tag_congruence", "ai_backend_exports", "rust_adapter_consumption")
WIN = ("Windows", "AMD64", "d-sorg-win-native-01", "win-amd64", "win_amd64")
LINUX = ("Linux", "x86_64", "d-sorg-fleet", "linux-x86_64", "manylinux_2_17_x86_64")
MAC = ("Darwin", "arm64", "d-sorg-mac-01", "macosx-14.0-arm64", "macosx_11_0_arm64")
SPOOF, PARITY = "SPOOFED_PLATFORM_OR_TAG", "SMOKE_PARITY_VIOLATION"
DIFF = "local_embeddings_max_abs_diff"


def _cell(platform: tuple[str, ...] = WIN, **overrides: Any) -> CellSmokeInput:
    os_name, arch, label, sysconfig, plat = platform
    tag = f"cp312-cp312-{plat}"
    base: dict[str, Any] = {
        "git_sha": GIT_SHA,
        **{"expected_os": os_name, "observed_os": os_name, "python_tag": "cp312"},
        **{"expected_arch": arch, "observed_arch": arch, "runner_label": label},
        **{"sysconfig_platform": sysconfig, "python_version": "3.12.8"},
        **{"wheel_filename": f"ai_backend-0.1.0-{tag}.whl", "wheel_tag": tag},
        **{"sha256": "b" * 64, "size_bytes": 4096, "qualified_at_utc": UTC_TS},
        **dict.fromkeys((*SMOKE, "local_embeddings_parity"), True),
        DIFF: 1.0e-5,
    }
    return CellSmokeInput(**{**base, **overrides})


def _build(cells: list[CellSmokeInput]) -> dict[str, Any]:
    return build_smoke_matrix_manifest(
        cells, git_sha=GIT_SHA, crate_version="0.1.0", generated_at_utc=UTC_TS
    )


def _expect(code: str, call: Any, *args: Any, **kwargs: Any) -> None:
    with pytest.raises(SmokeMatrixError) as exc:
        call(*args, **kwargs)
    assert exc.value.code == code


def test_emits_12_cell_schema_v2_with_honest_open_blockers() -> None:
    manifest = _build([_cell(LINUX, **{DIFF: 0.0})])
    assert manifest["schema_version"] == 2
    assert set(manifest["governance"].values()) == {False}
    ids = [t["target_id"] for t in manifest["targets"]]
    assert len(ids) == 12 and ids == sorted(ids)
    by_id = {t["target_id"]: t for t in manifest["targets"]}
    assert by_id["linux-x86_64-cp312"]["status"] == "QUALIFIED"
    for tid in ("windows-win_amd64-cp312", "macos-arm64-cp313"):
        cell = by_id[tid]
        assert (cell["status"], cell["observed"], cell["runner_label"]) == (
            "OPEN",
            None,
            None,
        )
        assert cell["blocker"]["code"] == "MISSING_NATIVE_RUNNER_CAPACITY"
    report = verify_manifest_payload(manifest)
    assert (report.qualified_count, report.open_count) == (1, 11)


@pytest.mark.parametrize(
    ("code", "overrides"),
    [
        (SPOOF, {"observed_os": "Linux"}),
        (SPOOF, {"observed_arch": "x86_64"}),
        (SPOOF, {"wheel_tag": "cp312-cp312-manylinux_2_17_x86_64"}),
        (SPOOF, {"wheel_tag": "cp311-cp311-win_amd64"}),
        (SPOOF, {"wheel_tag": "py3-none-any"}),
        (SPOOF, {"python_version": "3.11.9"}),
        (SPOOF, {"wheel_filename": "ai_backend-9.9-cp312-cp312-win_amd64.whl"}),
        (SPOOF, {"wheel_filename": "evil-0.1.0-cp312-cp312-win_amd64.whl"}),
        *(
            ("FORBIDDEN_RUNNER_LABEL", {"runner_label": label})
            for label in ("matlab-1", "MATLAB_X", "windows-latest", "macos-14")
        ),
        ("FORBIDDEN_RUNNER_LABEL", {"runner_label": "ubuntu-22.04"}),
        *(
            ("INVALID_WHEEL_FILENAME", {"wheel_filename": name})
            for name in ("../evil.whl", "sub/x.whl", "ai_backend.tar.gz")
        ),
        *((PARITY, {DIFF: bad}) for bad in (1.0001e-5, -1e-9, float("nan"), True)),
        (PARITY, {DIFF: float("inf")}),
        (PARITY, {"rust_adapter_consumption": False}),
        (PARITY, {"tag_congruence": 1}),
        (PARITY, {"size_bytes": True}),
        (PARITY, {"size_bytes": 512}),
        (PARITY, {"sha256": "B" * 64}),
        ("GIT_SHA_MISMATCH", {"git_sha": "c" * 40}),
        ("INVALID_CELL_INPUT", {"qualified_at_utc": "2026-12-16T12:00:00+02:00"}),
    ],
)
def test_rejects_spoofed_forbidden_or_drifted_cells(code: str, overrides: dict) -> None:
    _expect(code, _build, [_cell(**overrides)])


def test_rejects_duplicate_cell_results_and_bad_envelope() -> None:
    _expect("DUPLICATE_CELL_RESULT", _build, [_cell(), _cell()])
    bad_sha = {"git_sha": "A" * 40, "crate_version": "0.1.0"}
    _expect("INVALID_ENVELOPE", build_smoke_matrix_manifest, [], **bad_sha)


def test_merge_upgrades_open_preserves_qualified_and_rejects_sha_mismatch() -> None:
    base = _build([_cell()])
    snapshot = json.dumps(base, sort_keys=True)
    merged = merge_smoke_manifests(base, [_cell(MAC)], generated_at_utc=UTC_TS)
    assert json.dumps(base, sort_keys=True) == snapshot
    status = {t["target_id"]: t["status"] for t in merged["targets"]}
    assert status["windows-win_amd64-cp312"] == status["macos-arm64-cp312"]
    assert (status["macos-arm64-cp312"], status["macos-arm64-cp313"]) == (
        "QUALIFIED",
        "OPEN",
    )
    assert verify_manifest_payload(merged).qualified_count == 2
    assert merge_smoke_manifests(merged, [_cell()], generated_at_utc=UTC_TS) == merged
    conflict = [_cell(sha256="c" * 64)]
    _expect("DUPLICATE_CELL_RESULT", merge_smoke_manifests, merged, conflict)
    bad_base = {**base, "git_sha": "c" * 40}
    _expect(
        "GIT_SHA_MISMATCH",
        merge_smoke_manifests,
        bad_base,
        [],
        expected_git_sha=GIT_SHA,
    )


def test_merge_revalidates_prior_qualified_targets_strictly() -> None:
    tampered = json.loads(json.dumps(_build([_cell()])))
    prior = next(t for t in tampered["targets"] if t["status"] == "QUALIFIED")
    prior["observed"]["wheel_tag"] = "cp312-none-any"
    prior["observed"]["wheel_filename"] = "ai_backend-0.1.0-cp312-none-any.whl"
    _expect(SPOOF, merge_smoke_manifests, tampered, [_cell(MAC)])
    prior["observed"]["unexpected"] = 1
    _expect("INVALID_CELL_INPUT", merge_smoke_manifests, tampered, [])


def _run_cli(in_file: Path, out_file: Path) -> subprocess.CompletedProcess[str]:
    args = ["--git-sha", GIT_SHA, "--crate-version", "0.1.0", "--input", str(in_file)]
    return subprocess.run(
        [sys.executable, "-O", str(SCRIPT), *args, "--output", str(out_file)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_python_dash_O_emits_manifest_and_fails_closed(tmp_path: Path) -> None:
    good, bad, out, never = (
        tmp_path / name for name in ("win.json", "bad.json", "out.json", "no.json")
    )
    good.write_text(json.dumps(asdict(_cell())), encoding="utf-8")
    ok = _run_cli(good, out)
    assert ok.returncode == 0, ok.stderr
    written = json.loads(out.read_text(encoding="utf-8"))
    assert verify_manifest_payload(written).qualified_count == 1
    bad_cell = asdict(_cell(runner_label="windows-latest"))
    bad.write_text(json.dumps(bad_cell), encoding="utf-8")
    fail = _run_cli(bad, never)
    assert fail.returncode == 1
    assert json.loads(fail.stderr)["code"] == "FORBIDDEN_RUNNER_LABEL"
    assert not never.exists()
