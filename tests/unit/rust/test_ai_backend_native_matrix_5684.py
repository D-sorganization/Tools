from __future__ import annotations

import ast
from pathlib import Path

import pytest

from scripts.ci.validate_ai_backend_native_matrix import (
    WheelMatrixContractError,
    parse_sha256_manifest,
    validate_native_wheel_matrix,
)

PY_TAGS = {"3.10": "cp310", "3.11": "cp311", "3.12": "cp312", "3.13": "cp313"}
OS_SPECS = {
    "linux": ("Linux", "x86_64", "manylinux_2_28_x86_64", "ELF", "fleet-linux-01"),
    "windows": ("Windows", "AMD64", "win_amd64", "PE", "fleet-win-native-01"),
    "macos": ("Darwin", "arm64", "macosx_14_0_arm64", "Mach-O", "fleet-mac-native-01"),
}


def _make_cell(os_key: str, py_ver: str, idx: int, **over: object) -> dict[str, object]:
    r_os, r_arch, plat, b_fmt, label = OS_SPECS[os_key]
    abi = PY_TAGS[py_ver]
    cell: dict[str, object] = {
        "target_os": os_key,
        "python_version": py_ver,
        "wheel_filename": f"ai_backend-0.4.0-{abi}-{abi}-{plat}.whl",
        "dist_info_tag": f"{abi}-{abi}-{plat}",
        "sha256": f"{idx:064x}",
        "runner_os": r_os,
        "runner_arch": r_arch,
        "runner_label": label,
        "smoke_receipt": {
            "receipt_os": r_os,
            "receipt_arch": r_arch,
            "receipt_abi": abi,
            "binary_format": b_fmt,
            "isolated_site_packages": True,
            "native_extension_loaded": True,
            "fallback_used": False,
            "parity_max_abs_diff": 1.5e-6,
        },
    }
    cell.update(over)
    return cell


def _full_matrix() -> tuple[list[dict[str, object]], dict[str, str]]:
    pairs = [(o, p) for o in ("linux", "windows", "macos") for p in PY_TAGS]
    cells = [_make_cell(o, p, i + 1) for i, (o, p) in enumerate(pairs)]
    manifest = {str(c["wheel_filename"]): str(c["sha256"]) for c in cells}
    return cells, manifest


def test_complete_3x4_matrix_and_arm64_x86_variants_pass() -> None:
    cells, manifest = _full_matrix()
    win_fn = "ai_backend-0.4.0-cp310-cp310-win_arm64.whl"
    cells[4] = _make_cell(
        "windows", "3.10", 5, wheel_filename=win_fn, runner_arch="ARM64"
    )
    cells[4]["dist_info_tag"] = "cp310-cp310-win_arm64"
    cells[4]["smoke_receipt"]["receipt_arch"] = "ARM64"  # type: ignore[index]
    mac_fn = "ai_backend-0.4.0-cp310-cp310-macosx_13_0_x86_64.whl"
    cells[8] = _make_cell(
        "macos", "3.10", 9, wheel_filename=mac_fn, runner_arch="x86_64"
    )
    cells[8]["dist_info_tag"] = "cp310-cp310-macosx_13_0_x86_64"
    cells[8]["smoke_receipt"]["receipt_arch"] = "x86_64"  # type: ignore[index]
    raw = "\n".join(f"{c['sha256']}  {c['wheel_filename']}" for c in cells)
    summary = validate_native_wheel_matrix(cells, parse_sha256_manifest(raw))
    assert summary.complete_3x4 is True
    assert len(summary.qualified_cells) == 12
    assert summary.manifest_digests_verified == 12


@pytest.mark.parametrize("dropped_os", ["windows", "macos"])
def test_missing_windows_or_macos_wheel_rejected(dropped_os: str) -> None:
    cells, manifest = _full_matrix()
    drop = (dropped_os, "3.12")
    filtered = [c for c in cells if (c["target_os"], c["python_version"]) != drop]
    manifest.pop(next(str(c["wheel_filename"]) for c in cells if c not in filtered))
    with pytest.raises(WheelMatrixContractError) as exc:
        validate_native_wheel_matrix(filtered, manifest)
    assert exc.value.code == "MISSING_PLATFORM_WHEEL"


def test_spoofed_linux_runner_on_windows_or_renamed_wheel_rejected() -> None:
    cells, manifest = _full_matrix()
    old_fn = str(cells[5]["wheel_filename"])
    spoof_fn = "ai_backend-0.4.0-cp311-cp311-manylinux_2_28_x86_64.whl"
    spoof_tag = "cp311-cp311-manylinux_2_28_x86_64"
    cells[5].update(runner_os="Linux", runner_arch="x86_64", wheel_filename=spoof_fn)
    cells[5]["dist_info_tag"] = spoof_tag
    manifest[spoof_fn] = manifest.pop(old_fn)
    with pytest.raises(WheelMatrixContractError) as exc:
        validate_native_wheel_matrix(cells, manifest)
    assert exc.value.code in {"SPOOFED_RUNNER_OS_OR_TAG", "MISMATCHED_ABI_OR_OS_TAG"}

    cells2, manifest2 = _full_matrix()
    cells2[9]["dist_info_tag"] = "cp311-cp311-manylinux_2_28_x86_64"
    with pytest.raises(WheelMatrixContractError) as exc2:
        validate_native_wheel_matrix(cells2, manifest2)
    assert exc2.value.code == "SPOOFED_RUNNER_OS_OR_TAG"


def test_mismatched_abi_tag_rejected() -> None:
    cells, manifest = _full_matrix()
    old_fn = str(cells[6]["wheel_filename"])
    bad_fn = "ai_backend-0.4.0-cp311-cp311-win_amd64.whl"
    cells[6].update(
        {"wheel_filename": bad_fn, "dist_info_tag": "cp311-cp311-win_amd64"}
    )
    manifest[bad_fn] = manifest.pop(old_fn)
    with pytest.raises(WheelMatrixContractError) as exc:
        validate_native_wheel_matrix(cells, manifest)
    assert exc.value.code == "MISMATCHED_ABI_OR_OS_TAG"


@pytest.mark.parametrize(
    ("bad_digest", "expected_code"),
    [
        ("f" * 64, "CHECKSUM_MISMATCH"),
        ("ZZZZ" + "0" * 60, "INVALID_SHA256_DIGEST"),
        ("ABCDEF" + "0" * 58, "INVALID_SHA256_DIGEST"),
        ("0" * 63, "INVALID_SHA256_DIGEST"),
    ],
)
def test_sha256_corruption_and_manifest_mismatch_rejected(
    bad_digest: str, expected_code: str
) -> None:
    cells, manifest = _full_matrix()
    fn = str(cells[0]["wheel_filename"])
    manifest[fn] = bad_digest
    with pytest.raises(WheelMatrixContractError) as exc:
        validate_native_wheel_matrix(cells, manifest)
    assert exc.value.code == expected_code


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c.__setitem__("runner_os", ""),
        lambda c: c.__setitem__("runner_label", "  padded  "),
        lambda c: c["smoke_receipt"].__setitem__("parity_max_abs_diff", True),
        lambda c: c["smoke_receipt"].__setitem__("isolated_site_packages", 1),
        lambda c: c["smoke_receipt"].__setitem__("parity_max_abs_diff", float("nan")),
    ],
)
def test_bool_empty_wrong_type_and_zero_assert_ast(mutator: object) -> None:
    cells, manifest = _full_matrix()
    mutator(cells[2])  # type: ignore[operator]
    with pytest.raises(WheelMatrixContractError) as exc:
        validate_native_wheel_matrix(cells, manifest)
    assert exc.value.code in {"INVALID_FIELD_TYPE", "INVALID_SMOKE_RECEIPT"}

    mod_path = Path("scripts/ci/validate_ai_backend_native_matrix.py")
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    assert sum(isinstance(n, ast.Assert) for n in ast.walk(tree)) == 0
