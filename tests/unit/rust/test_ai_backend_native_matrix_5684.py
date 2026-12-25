from __future__ import annotations

import ast
import copy
import hashlib
import hmac
import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from scripts.ci import validate_ai_backend_native_matrix as validator_module
from scripts.ci.validate_ai_backend_native_matrix import (
    CELL_FIELDS,
    MAX_PARITY_DIFF,
    MAX_PARITY_REL_DIFF,
    RECEIPT_DIGEST_FIELD,
    RECEIPT_FIELDS,
    WheelMatrixContractError,
    compute_smoke_receipt_digest,
    parse_sha256_manifest,
    seal_smoke_receipt,
    validate_native_wheel_matrix,
)

PY_TAGS = {"3.10": "cp310", "3.11": "cp311", "3.12": "cp312", "3.13": "cp313"}
OS_SPECS = {
    "linux": ("Linux", "x86_64", "manylinux_2_28_x86_64", "ELF", "fleet-linux-01"),
    "windows": ("Windows", "AMD64", "win_amd64", "PE", "fleet-win-native-01"),
    "macos": ("Darwin", "arm64", "macosx_14_0_arm64", "Mach-O", "fleet-mac-native-01"),
}
# Pool labels that must never qualify a native cell, whichever target OS is used.
FOREIGN_POOL_LABELS = (
    "d-sorg-fleet",
    "matlab-runner",
    "ubuntu-latest",
    "windows-latest",
    "macos-14",
    "macos-13-arm64",
    "self-hosted-ubuntu-linux",
    "linux-x86-01",
    "fleet-docker-01",
)
CELL_INDICES = {"linux": 0, "windows": 4, "macos": 8}
# Verifier-held HMAC key: producers that do not hold it cannot seal a receipt
# the validator accepts, however they edit the evidence fields.
TEST_KEY = b"test-verifier-key-forged-record-01"
NON_MATRIX_CELLS: list[object] = [
    {},
    None,
    "not-a-sequence",
    [[]],
    [{"target_os": "linux"}],
]


def _make_cell(os_key: str, py_ver: str, idx: int, **over: object) -> dict[str, Any]:
    r_os, r_arch, plat, b_fmt, label = OS_SPECS[os_key]
    abi = PY_TAGS[py_ver]
    digest = f"{idx:064x}"
    receipt: dict[str, Any] = {
        "wheel_sha256": digest,
        "receipt_os": r_os,
        "receipt_arch": r_arch,
        "receipt_abi": abi,
        "binary_format": b_fmt,
        "isolated_site_packages": True,
        "native_extension_loaded": True,
        "fallback_used": False,
        "parity_max_abs_diff": 1.5e-6,
        "parity_max_rel_diff": 2.0e-13,
    }
    cell: dict[str, Any] = {
        "target_os": os_key,
        "python_version": py_ver,
        "wheel_filename": f"ai_backend-0.4.0-{abi}-{abi}-{plat}.whl",
        "dist_info_tag": f"{abi}-{abi}-{plat}",
        "sha256": digest,
        "runner_os": r_os,
        "runner_arch": r_arch,
        "runner_label": label,
        "smoke_receipt": seal_smoke_receipt(receipt, TEST_KEY),
    }
    cell.update(over)
    return cell


def _reseal(cell: dict[str, Any], key: bytes = TEST_KEY) -> dict[str, Any]:
    """Reseal after the caller edited evidence, reusing the verifier key.

    Semantic tests reseal with the real key so rejection can only come from
    the semantic check; forged-record tests reseal without it.
    """
    cell["smoke_receipt"] = seal_smoke_receipt(cell["smoke_receipt"], key)
    return cell


def _full_matrix() -> tuple[list[dict[str, Any]], dict[str, str]]:
    pairs = [(o, p) for o in ("linux", "windows", "macos") for p in PY_TAGS]
    cells = [_make_cell(o, p, i + 1) for i, (o, p) in enumerate(pairs)]
    manifest = {str(c["wheel_filename"]): str(c["sha256"]) for c in cells}
    return cells, manifest


def _code(cells: object, manifest: object) -> str:
    with pytest.raises(WheelMatrixContractError) as exc:
        validate_native_wheel_matrix(cells, manifest, TEST_KEY)  # type: ignore[arg-type]
    return str(exc.value.code)


def test_complete_3x4_matrix_and_arm64_x86_variants_pass() -> None:
    cells, _ = _full_matrix()
    cells[4] = _make_cell(
        "windows",
        "3.10",
        5,
        wheel_filename="ai_backend-0.4.0-cp310-cp310-win_arm64.whl",
        dist_info_tag="cp310-cp310-win_arm64",
        runner_arch="ARM64",
    )
    cells[4]["smoke_receipt"]["receipt_arch"] = "ARM64"
    cells[8] = _make_cell(
        "macos",
        "3.10",
        9,
        wheel_filename="ai_backend-0.4.0-cp310-cp310-macosx_13_0_x86_64.whl",
        dist_info_tag="cp310-cp310-macosx_13_0_x86_64",
        runner_arch="x86_64",
    )
    cells[8]["smoke_receipt"]["receipt_arch"] = "x86_64"
    for index in (4, 8):
        _reseal(cells[index])
    raw = "\n".join(f"{c['sha256']}  {c['wheel_filename']}" for c in cells)
    summary = validate_native_wheel_matrix(cells, parse_sha256_manifest(raw), TEST_KEY)
    assert summary.complete_3x4 is True
    assert len(summary.qualified_cells) == 12
    assert summary.manifest_digests_verified == 12


@pytest.mark.parametrize("dropped_os", ["windows", "macos"])
def test_missing_windows_or_macos_wheel_rejected(dropped_os: str) -> None:
    cells, manifest = _full_matrix()
    drop = (dropped_os, "3.12")
    filtered = [c for c in cells if (c["target_os"], c["python_version"]) != drop]
    manifest.pop(next(str(c["wheel_filename"]) for c in cells if c not in filtered))
    assert _code(filtered, manifest) == "MISSING_PLATFORM_WHEEL"


@pytest.mark.parametrize("manifest", [{}, {"a.whl": "0" * 64}])
def test_empty_matrix_rejected(manifest: dict[str, str]) -> None:
    assert _code([], manifest) == "MISSING_PLATFORM_WHEEL"


@pytest.mark.parametrize("cells", NON_MATRIX_CELLS)
def test_non_sequence_or_non_mapping_inputs_rejected(cells: object) -> None:
    assert _code(cells, {}) == "INVALID_FIELD_TYPE"


def test_duplicate_matrix_cell_with_shared_nested_receipt_reports_duplicate() -> None:
    cells, manifest = _full_matrix()
    cells.append(dict(cells[0]))
    assert _code(cells, manifest) == "DUPLICATE_MATRIX_CELL"


def test_deep_copy_duplicate_cell_reports_duplicate() -> None:
    cells, manifest = _full_matrix()
    cells.append(copy.deepcopy(cells[3]))
    assert _code(cells, manifest) == "DUPLICATE_MATRIX_CELL"


def test_true_cycle_reported_as_cyclic_container() -> None:
    cells, manifest = _full_matrix()
    cells[1]["smoke_receipt"]["loop"] = cells[1]["smoke_receipt"]
    assert _code(cells, manifest) == "INVALID_FIELD_TYPE"


def test_container_deeper_than_the_documented_limit_rejected() -> None:
    cells, manifest = _full_matrix()
    nested: dict[str, Any] = {"leaf": 1}
    for _ in range(20):
        nested = {"next": nested}
    cells[2]["smoke_receipt"]["nested"] = nested
    assert _code(cells, manifest) == "INVALID_FIELD_TYPE"


def test_spoofed_linux_runner_on_windows_cell_rejected() -> None:
    cells, manifest = _full_matrix()
    cells[5].update(runner_os="Linux", runner_arch="x86_64")
    assert _code(cells, manifest) == "SPOOFED_RUNNER_OS_OR_TAG"


def test_renamed_linux_wheel_on_windows_cell_rejected() -> None:
    cells, manifest = _full_matrix()
    old_fn = str(cells[5]["wheel_filename"])
    spoof_fn = "ai_backend-0.4.0-cp311-cp311-manylinux_2_28_x86_64.whl"
    cells[5].update(
        wheel_filename=spoof_fn, dist_info_tag="cp311-cp311-manylinux_2_28_x86_64"
    )
    manifest[spoof_fn] = manifest.pop(old_fn)
    assert _code(cells, manifest) == "SPOOFED_RUNNER_OS_OR_TAG"


def test_spoofed_dist_info_tag_rejected() -> None:
    cells, manifest = _full_matrix()
    cells[9]["dist_info_tag"] = "cp311-cp311-manylinux_2_28_x86_64"
    assert _code(cells, manifest) == "SPOOFED_RUNNER_OS_OR_TAG"


def test_mismatched_abi_tag_rejected() -> None:
    cells, manifest = _full_matrix()
    old_fn = str(cells[6]["wheel_filename"])
    bad_fn = "ai_backend-0.4.0-cp311-cp311-win_amd64.whl"
    cells[6].update(
        {"wheel_filename": bad_fn, "dist_info_tag": "cp311-cp311-win_amd64"}
    )
    manifest[bad_fn] = manifest.pop(old_fn)
    assert _code(cells, manifest) == "MISMATCHED_ABI_OR_OS_TAG"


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
    manifest[str(cells[0]["wheel_filename"])] = bad_digest
    assert _code(cells, manifest) == expected_code


def test_manifest_key_set_must_equal_the_twelve_wheels() -> None:
    cells, manifest = _full_matrix()
    manifest.pop(str(cells[0]["wheel_filename"]))
    assert _code(cells, manifest) == "CHECKSUM_MISMATCH"

    cells2, manifest2 = _full_matrix()
    manifest2["ai_backend-0.4.0-cp313-cp313-manylinux_2_28_aarch64.whl"] = "a" * 64
    assert _code(cells2, manifest2) == "CHECKSUM_MISMATCH"


def test_reused_digest_across_cells_rejected() -> None:
    cells, manifest = _full_matrix()
    cells[7]["sha256"] = str(cells[6]["sha256"])
    cells[7]["smoke_receipt"]["wheel_sha256"] = str(cells[7]["sha256"])
    _reseal(cells[7])
    manifest[str(cells[7]["wheel_filename"])] = str(cells[7]["sha256"])
    assert _code(cells, manifest) == "REUSED_WHEEL_DIGEST"


@pytest.mark.parametrize("label", FOREIGN_POOL_LABELS)
def test_generic_or_hosted_runner_label_rejected_on_every_os(label: str) -> None:
    for index in CELL_INDICES.values():
        cells, manifest = _full_matrix()
        cells[index]["runner_label"] = label
        assert _code(cells, manifest) == "SPOOFED_RUNNER_OS_OR_TAG"


@pytest.mark.parametrize(
    ("os_key", "label"),
    [
        ("windows", "fleet-linux-01"),
        ("macos", "fleet-linux-01"),
        ("linux", "fleet-win-native-01"),
        ("macos", "fleet-win-native-01"),
        ("linux", "fleet-mac-native-01"),
        ("windows", "fleet-darwin-native-01"),
    ],
)
def test_runner_label_must_be_bound_to_the_target_os(os_key: str, label: str) -> None:
    cells, manifest = _full_matrix()
    index = CELL_INDICES[os_key]
    assert cells[index]["target_os"] == os_key
    cells[index]["runner_label"] = label
    assert _code(cells, manifest) == "SPOOFED_RUNNER_OS_OR_TAG"


def test_smoke_receipt_must_be_a_mapping() -> None:
    cells, manifest = _full_matrix()
    cells[1]["smoke_receipt"] = "passed"
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


def test_receipt_edited_without_reseal_rejected() -> None:
    cells, manifest = _full_matrix()
    cells[2]["smoke_receipt"]["parity_max_abs_diff"] = 0.0
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


def test_forged_record_resealed_without_the_verifier_key_rejected() -> None:
    """A resealed forgery that lacks the verifier key must not pass."""
    cells, manifest = _full_matrix()
    cells[2]["smoke_receipt"]["parity_max_abs_diff"] = 0.0
    receipt = dict(cells[2]["smoke_receipt"])
    # Unkeyed reseal, as a forger who can import the module would compute it.
    from scripts.ci.validate_ai_backend_native_matrix import canonical_receipt_payload

    receipt[RECEIPT_DIGEST_FIELD] = hashlib.sha256(
        canonical_receipt_payload(receipt)
    ).hexdigest()
    cells[2]["smoke_receipt"] = receipt
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


def test_forged_record_resealed_with_wrong_key_rejected() -> None:
    cells, manifest = _full_matrix()
    cells[2]["smoke_receipt"]["parity_max_abs_diff"] = 0.0
    _reseal(cells[2], b"wrong-forger-key-wrong-forger-key-9")
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


def test_forged_record_replayed_onto_rebuilt_wheel_and_resealed_rejected() -> None:
    cells, manifest = _full_matrix()
    rebuilt = "e" * 64
    cells[0]["sha256"] = rebuilt
    cells[0]["smoke_receipt"]["wheel_sha256"] = rebuilt
    _reseal(cells[0], b"wrong-forger-key-wrong-forger-key-9")
    manifest[str(cells[0]["wheel_filename"])] = rebuilt
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


def test_resealed_with_verifier_key_still_bounded_by_parity() -> None:
    """Holding the key reseals honestly; the mandatory parity bounds still apply."""
    cells, manifest = _full_matrix()
    cells[2]["smoke_receipt"]["parity_max_abs_diff"] = 1.0
    _reseal(cells[2])
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


@pytest.mark.parametrize(
    "bad_key",
    [
        None,
        "",
        b"",
        b"short",
        "a-very-long-string-key-value-012345",
        123,
        True,
        bytearray(b"x" * 32),
    ],
)
def test_invalid_verifier_key_rejected(bad_key: object) -> None:
    cells, manifest = _full_matrix()
    with pytest.raises(WheelMatrixContractError) as exc:
        validate_native_wheel_matrix(cells, manifest, bad_key)  # type: ignore[arg-type]
    assert exc.value.code == "INVALID_SMOKE_RECEIPT"
    with pytest.raises(WheelMatrixContractError) as exc2:
        seal_smoke_receipt(cells[0]["smoke_receipt"], bad_key)  # type: ignore[arg-type]
    assert exc2.value.code == "INVALID_SMOKE_RECEIPT"


def test_hmac_digest_matches_stdlib_hmac() -> None:
    receipt = _make_cell("linux", "3.10", 1)["smoke_receipt"]
    from scripts.ci.validate_ai_backend_native_matrix import canonical_receipt_payload

    expected = hmac.new(
        TEST_KEY, canonical_receipt_payload(receipt), hashlib.sha256
    ).hexdigest()
    assert compute_smoke_receipt_digest(receipt, TEST_KEY) == expected
    assert (
        compute_smoke_receipt_digest(receipt, TEST_KEY)
        != hashlib.sha256(canonical_receipt_payload(receipt)).hexdigest()
    )


def test_module_docstring_describes_keyed_hmac_and_its_limit() -> None:
    doc = (validator_module.__doc__ or "").lower()
    assert "hmac" in doc
    assert "verifier" in doc
    for overclaim in (
        "unkeyed sha-256 integrity checksum",
        "provides no authenticity",
        "cannot be replayed",
    ):
        assert overclaim not in doc


def test_receipt_without_a_seal_rejected() -> None:
    cells, manifest = _full_matrix()
    unsigned = dict(cells[6]["smoke_receipt"])
    del unsigned[RECEIPT_DIGEST_FIELD]
    unsigned["parity_max_abs_diff"] = 0.0
    cells[6]["smoke_receipt"] = unsigned
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


def test_replayed_receipt_rejected_by_wheel_sha256_binding() -> None:
    cells, manifest = _full_matrix()
    rebuilt = "e" * 64
    cells[0]["sha256"] = rebuilt
    manifest[str(cells[0]["wheel_filename"])] = rebuilt
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


def test_receipt_missing_the_digest_seal_rejected() -> None:
    cells, manifest = _full_matrix()
    del cells[0]["smoke_receipt"][RECEIPT_DIGEST_FIELD]
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


def test_receipt_digest_is_key_order_independent_and_payload_bound() -> None:
    receipt = _make_cell("linux", "3.10", 1)["smoke_receipt"]
    sealed = compute_smoke_receipt_digest(receipt, TEST_KEY)
    reordered = {k: receipt[k] for k in sorted(receipt, reverse=True)}
    assert compute_smoke_receipt_digest(reordered, TEST_KEY) == sealed
    for tamper in (
        {"parity_max_abs_diff": 0.0},
        {"parity_max_abs_diff": "0.0"},
        {"isolated_site_packages": 1},
        {"fallback_used": True},
    ):
        tampered = dict(reordered)
        tampered.update(tamper)
        assert compute_smoke_receipt_digest(tampered, TEST_KEY) != sealed


@pytest.mark.parametrize("field", sorted(RECEIPT_FIELDS))
def test_every_receipt_field_is_bound_into_the_digest(field: str) -> None:
    receipt = _make_cell("linux", "3.10", 1)["smoke_receipt"]
    sealed = compute_smoke_receipt_digest(receipt, TEST_KEY)
    tampered = dict(receipt)
    value = tampered[field]
    if isinstance(value, bool):
        tampered[field] = not value
    elif isinstance(value, (int, float)):
        tampered[field] = value / 2.0
    else:
        tampered[field] = f"{value}-tampered"
    assert compute_smoke_receipt_digest(tampered, TEST_KEY) != sealed


def test_unknown_receipt_field_is_bound_into_the_digest() -> None:
    receipt = _make_cell("linux", "3.10", 1)["smoke_receipt"]
    extra = dict(receipt)
    extra["cached"] = True
    assert compute_smoke_receipt_digest(
        extra, TEST_KEY
    ) != compute_smoke_receipt_digest(receipt, TEST_KEY)


def test_unknown_cell_and_receipt_fields_rejected() -> None:
    cells, manifest = _full_matrix()
    cells[0]["cross_compiled"] = True
    assert _code(cells, manifest) == "INVALID_FIELD_TYPE"

    cells2, manifest2 = _full_matrix()
    cells2[0]["smoke_receipt"]["cross_compiled"] = True
    assert _code(cells2, manifest2) == "INVALID_SMOKE_RECEIPT"


@pytest.mark.parametrize("field", sorted(CELL_FIELDS - {"smoke_receipt"}))
def test_missing_cell_field_rejected(field: str) -> None:
    cells, manifest = _full_matrix()
    del cells[1][field]
    assert _code(cells, manifest) == "INVALID_FIELD_TYPE"


@pytest.mark.parametrize(
    "field",
    ["receipt_arch", "binary_format", "parity_max_rel_diff", "wheel_sha256"],
)
def test_missing_receipt_field_rejected(field: str) -> None:
    cells, manifest = _full_matrix()
    del cells[2]["smoke_receipt"][field]
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


@pytest.mark.parametrize(
    ("index", "field", "value"),
    [
        (1, "fallback_used", True),
        (1, "native_extension_loaded", False),
        (1, "isolated_site_packages", False),
        (1, "parity_max_abs_diff", -1.0),
        (1, "parity_max_abs_diff", float("inf")),
        (1, "parity_max_abs_diff", float("nan")),
        (1, "parity_max_abs_diff", True),
        (1, "parity_max_abs_diff", "0.0"),
        (1, "parity_max_rel_diff", float("inf")),
        (1, "parity_max_rel_diff", -0.5),
        (1, "parity_max_rel_diff", None),
        (1, "receipt_os", "Ubuntu"),
        (1, "receipt_arch", "AMD64"),
        (6, "binary_format", "ELF"),
    ],
)
def test_smoke_receipt_semantics_rejected(index: int, field: str, value: Any) -> None:
    cells, manifest = _full_matrix()
    cells[index]["smoke_receipt"][field] = value
    # Sealed again so the rejection can only come from the semantic check.
    _reseal(cells[index])
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


@pytest.mark.parametrize(
    ("abs_diff", "rel_diff", "accepted"),
    [
        (1.5e-6, 2.0e-13, True),
        (MAX_PARITY_DIFF, 0.0, True),
        (MAX_PARITY_DIFF, MAX_PARITY_REL_DIFF, True),
        (0.0, MAX_PARITY_REL_DIFF + 1.0, False),
        (1.5e-6, 4.0e-6, False),
        (4.0e-5, 0.0, False),
        (4.0e-5, 2.0e-13, False),
        (1.0e6, 0.0, False),
    ],
)
def test_parity_requires_both_absolute_and_relative_bounds(
    abs_diff: float, rel_diff: float, accepted: bool
) -> None:
    cells, manifest = _full_matrix()
    cells[3]["smoke_receipt"]["parity_max_abs_diff"] = abs_diff
    cells[3]["smoke_receipt"]["parity_max_rel_diff"] = rel_diff
    _reseal(cells[3])
    if accepted:
        assert (
            validate_native_wheel_matrix(cells, manifest, TEST_KEY).complete_3x4 is True
        )
    else:
        assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


@pytest.mark.parametrize("field", ["parity_max_abs_diff", "parity_max_rel_diff"])
def test_huge_int_parity_rejected_without_overflow_escape(field: str) -> None:
    """An int beyond float range is a contract violation, not a crash (#5684)."""
    cells, manifest = _full_matrix()
    cells[3]["smoke_receipt"][field] = 10**400
    _reseal(cells[3])
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


def test_cli_huge_int_parity_is_contract_error_not_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(KEY_ENV, TEST_KEY.decode("ascii"))
    cells, manifest = _full_matrix()
    cells[3]["smoke_receipt"]["parity_max_abs_diff"] = 10**400
    _reseal(cells[3])
    assert validator_module.main(_cli_args(tmp_path, cells, manifest)) == 1
    captured = capsys.readouterr()
    assert "INVALID_SMOKE_RECEIPT" in captured.err
    assert "OverflowError" not in captured.out + captured.err


@pytest.mark.parametrize(
    ("manifest_text", "expected_code"),
    [
        ("", "INVALID_SHA256_DIGEST"),
        ("   \n  \n", "INVALID_SHA256_DIGEST"),
        ("no-digest-line\n", "INVALID_SHA256_DIGEST"),
        ("0" * 64 + "\n", "INVALID_SHA256_DIGEST"),
        ("0" * 64 + "  a.whl  extra\n", "INVALID_SHA256_DIGEST"),
        ("Z" * 64 + "  a.whl\n", "INVALID_SHA256_DIGEST"),
        ("0" * 64 + "  ../evil/a.whl\n", "INVALID_SHA256_DIGEST"),
        ("0" * 64 + "  dir\\a.whl\n", "INVALID_SHA256_DIGEST"),
        ("0" * 64 + "  a.whl\n" + "1" * 64 + "  a.whl\n", "CHECKSUM_MISMATCH"),
        (123, "INVALID_SHA256_DIGEST"),
    ],
)
def test_parse_sha256_manifest_error_paths(
    manifest_text: object, expected_code: str
) -> None:
    with pytest.raises(WheelMatrixContractError) as exc:
        parse_sha256_manifest(manifest_text)  # type: ignore[arg-type]
    assert exc.value.code == expected_code


def test_parse_sha256_manifest_accepts_crlf_and_blank_lines() -> None:
    cells, _ = _full_matrix()
    raw = "\r\n\r\n".join(f"{c['sha256']}  {c['wheel_filename']}" for c in cells)
    parsed = parse_sha256_manifest(raw)
    assert len(parsed) == 12
    assert parsed[str(cells[0]["wheel_filename"])] == str(cells[0]["sha256"])


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c.__setitem__("runner_os", ""),
        lambda c: c.__setitem__("runner_label", "  padded  "),
        lambda c: c.__setitem__("runner_label", "fleet-win-native-01"),
        lambda c: c["smoke_receipt"].__setitem__("parity_max_abs_diff", True),
        lambda c: c["smoke_receipt"].__setitem__("isolated_site_packages", 1),
        lambda c: c["smoke_receipt"].__setitem__("parity_max_abs_diff", float("nan")),
    ],
)
def test_bool_empty_wrong_type_and_zero_assert_ast(
    mutator: Callable[[dict[str, Any]], None],
) -> None:
    cells, manifest = _full_matrix()
    mutator(cells[2])
    code = _code(cells, manifest)
    assert code in {
        "INVALID_FIELD_TYPE",
        "INVALID_SMOKE_RECEIPT",
        "SPOOFED_RUNNER_OS_OR_TAG",
    }

    mod_path = Path("scripts/ci/validate_ai_backend_native_matrix.py")
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    assert sum(isinstance(n, ast.Assert) for n in ast.walk(tree)) == 0


@pytest.mark.parametrize(
    ("os_key", "label"),
    [
        ("windows", "fleet-windows-wsl-01"),
        ("windows", "fleet-windows-qemu-01"),
        ("windows", "fleet-wine-win-01"),
        ("windows", "fleet-ubuntu2-win-01"),
        ("windows", "fleet-selfhosted-win-01"),
        ("windows", "fleet-ghactions-win-01"),
        ("windows", "d-sorg-windows"),
        ("windows", "FLEET-WIN-01"),
        ("macos", "fleet-macos-vm-01"),
        ("macos", "fleet-mac-utm-01"),
        ("macos", "x-darwin-y"),
        ("linux", "fleet-linux-wsl2-01"),
        ("linux", "fleet-centos-linux-01"),
        ("windows", "fleet-virtualized-win-01"),
        ("windows", "fleet-dockerized-win-01"),
        ("windows", "fleet-win-hyperv-01"),
        ("windows", "fleet-win-hypervisor-01"),
        ("windows", "fleet-win-hyper-v-01"),
        ("windows", "fleet-win-esxi-01"),
        ("windows", "fleet-win-openstack-01"),
        ("linux", "fleet-linux-lxc-01"),
        ("linux", "fleet-linux-incus-01"),
        ("linux", "fleet-linux-xen-01"),
        ("macos", "fleet-mac-rosetta-01"),
    ],
)
def test_runner_label_evasion_and_case_and_host_rejected(
    os_key: str, label: str
) -> None:
    cells, manifest = _full_matrix()
    cells[CELL_INDICES[os_key]]["runner_label"] = label
    assert _code(cells, manifest) == "SPOOFED_RUNNER_OS_OR_TAG"


def test_runner_label_allowlist_enforced() -> None:
    cells, manifest = _full_matrix()
    allowlist = {
        "linux": frozenset({"fleet-linux-01"}),
        "windows": frozenset({"fleet-win-native-01"}),
        "macos": frozenset({"fleet-mac-native-01"}),
    }
    summary = validate_native_wheel_matrix(
        cells, manifest, TEST_KEY, allowed_runner_labels=allowlist
    )
    assert summary.complete_3x4 is True
    cells[0]["runner_label"] = "fleet-linux-99"
    with pytest.raises(WheelMatrixContractError) as exc:
        validate_native_wheel_matrix(
            cells, manifest, TEST_KEY, allowed_runner_labels=allowlist
        )
    assert exc.value.code == "SPOOFED_RUNNER_OS_OR_TAG"


def test_runner_label_allowlist_membership_bypasses_heuristics() -> None:
    cells, manifest = _full_matrix()
    allowlist = {
        "linux": frozenset({"fleet-linux-01"}),
        "windows": frozenset({"fleet-win-dockerized-01"}),
        "macos": frozenset({"fleet-mac-native-01"}),
    }
    for cell in cells:
        if cell["target_os"] == "windows":
            cell["runner_label"] = "fleet-win-dockerized-01"
    summary = validate_native_wheel_matrix(
        cells, manifest, TEST_KEY, allowed_runner_labels=allowlist
    )
    assert summary.complete_3x4 is True


@pytest.mark.parametrize(
    "allowlist",
    [
        ["not-a-mapping"],
        {"linux": "fleet-linux-01", "windows": {"w"}, "macos": {"m"}},
        {"linux": set(), "windows": {"w"}, "macos": {"m"}},
        {"linux": {"fleet-linux-01"}, "windows": {"w"}},
        {
            "linux": {"fleet-linux-01"},
            "windows": {"w"},
            "macos": {"m"},
            "darwin": {"d"},
        },
        {"linux": {True}, "windows": {"w"}, "macos": {"m"}},
    ],
)
def test_normalize_allowlist_rejects_bad_shapes(allowlist: object) -> None:
    with pytest.raises(WheelMatrixContractError) as exc:
        validator_module._normalize_allowlist(allowlist)  # type: ignore[arg-type]
    assert exc.value.code == "SPOOFED_RUNNER_OS_OR_TAG"


@pytest.mark.parametrize(
    "bad_line",
    [
        "0" * 64 + "  ..\n",
        "0" * 64 + "  .\n",
        "0" * 64 + "  *a.whl\n",
        "0" * 64 + "\ta.whl\n",
        "0" * 64 + "\t\ta.whl\n",
        "0" * 64 + " a.whl\n",
        " " + "0" * 64 + "  a.whl\n",
    ],
)
def test_parse_sha256_manifest_rejects_traversal_binary_and_tabs(
    bad_line: str,
) -> None:
    with pytest.raises(WheelMatrixContractError) as exc:
        parse_sha256_manifest(bad_line)
    assert exc.value.code == "INVALID_SHA256_DIGEST"


class _CountingMapping(Mapping[str, object]):
    def __init__(self, data: dict[str, object]) -> None:
        self._data = data
        self.gets: dict[str, int] = {}

    def __getitem__(self, key: str) -> object:
        self.gets[key] = self.gets.get(key, 0) + 1
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def test_check_containers_memoizes_wide_dag_and_checks_depth() -> None:
    leaf = _CountingMapping({"leaf": 1})
    level: object = leaf
    for _ in range(4):
        level = {f"k{i}": level for i in range(4)}
    validator_module._check_containers(level)
    assert leaf.gets["leaf"] == 1

    deep_shared: dict[str, object] = {"a": {"b": 1}}
    deep_chain: object = deep_shared
    for _ in range(14):
        deep_chain = {"next": deep_chain}
    with pytest.raises(WheelMatrixContractError) as exc:
        validator_module._check_containers([deep_chain, deep_shared])
    assert exc.value.code == "INVALID_FIELD_TYPE"


class _FlippingMapping(_CountingMapping):
    """Return the sealed value for the first reads of a key, then a decoy."""

    def __init__(self, data: dict[str, object], key: str, honest_reads: int) -> None:
        super().__init__(data)
        self._key = key
        self._honest_reads = honest_reads

    def __getitem__(self, key: str) -> object:
        value = super().__getitem__(key)
        if key == self._key and self.gets[key] > self._honest_reads:
            return False
        return value


def test_receipt_cannot_change_between_digest_and_semantic_checks() -> None:
    cells, manifest = _full_matrix()
    cells[2]["smoke_receipt"]["fallback_used"] = True
    _reseal(cells[2])
    # Container scan and digest see the sealed value; any later read would not.
    cells[2]["smoke_receipt"] = _FlippingMapping(
        cells[2]["smoke_receipt"], "fallback_used", honest_reads=2
    )
    assert _code(cells, manifest) == "INVALID_SMOKE_RECEIPT"


def test_seal_reads_each_receipt_field_once() -> None:
    receipt = _make_cell("linux", "3.10", 1)["smoke_receipt"]
    source = _CountingMapping(receipt)
    assert seal_smoke_receipt(source, TEST_KEY) == receipt
    assert set(source.gets.values()) == {1}


def _retag(
    cells: list[dict[str, Any]], manifest: dict[str, str], index: int, new: str
) -> None:
    manifest[new] = manifest.pop(str(cells[index]["wheel_filename"]))
    cells[index]["wheel_filename"] = new
    cells[index]["dist_info_tag"] = new.removesuffix(".whl").split("-", 2)[2]


def test_mixed_wheel_versions_rejected() -> None:
    cells, manifest = _full_matrix()
    _retag(cells, manifest, 5, "ai_backend-0.4.1-cp311-cp311-win_amd64.whl")
    assert _code(cells, manifest) == "MIXED_WHEEL_VERSIONS"


@pytest.mark.parametrize(
    ("minor", "accepted"),
    [
        ("16", False),
        ("17", True),
        ("39", True),
        ("40", False),
        ("999", False),
        ("028", False),
    ],
)
def test_manylinux_glibc_minor_is_bounded(minor: str, accepted: bool) -> None:
    cells, manifest = _full_matrix()
    name = f"ai_backend-0.4.0-cp310-cp310-manylinux_2_{minor}_x86_64.whl"
    _retag(cells, manifest, 0, name)
    if accepted:
        assert validate_native_wheel_matrix(cells, manifest, TEST_KEY).complete_3x4
    else:
        assert _code(cells, manifest) == "MISMATCHED_ABI_OR_OS_TAG"


KEY_ENV = "AI_BACKEND_RECEIPT_HMAC_KEY"


def _cli_args(tmp_path: Path, cells: object, manifest: dict[str, str]) -> list[str]:
    cells_path, manifest_path = tmp_path / "cells.json", tmp_path / "SHA256SUMS"
    cells_path.write_text(json.dumps(cells), encoding="utf-8")
    lines = "".join(f"{digest}  {name}\n" for name, digest in manifest.items())
    manifest_path.write_text(lines, encoding="utf-8")
    return ["--cells", str(cells_path), "--manifest", str(manifest_path)]


def test_cli_accepts_complete_matrix_and_enforces_allowlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(KEY_ENV, TEST_KEY.decode("ascii"))
    args = _cli_args(tmp_path, *_full_matrix())
    assert validator_module.main(args) == 0
    assert "12" in capsys.readouterr().out

    allowlist = tmp_path / "labels.json"
    # A JSON null must not silently switch the requested allowlist off.
    for labels in ({"linux": ["other"], "windows": ["w"], "macos": ["m"]}, None):
        allowlist.write_text(json.dumps(labels), encoding="utf-8")
        assert validator_module.main([*args, "--runner-labels", str(allowlist)]) == 1
        assert "SPOOFED_RUNNER_OS_OR_TAG" in capsys.readouterr().err


@pytest.mark.parametrize("key", [None, "short", "wrong-forger-key-wrong-forger-key-9"])
def test_cli_fails_closed_on_missing_or_wrong_key_without_leaking_it(
    key: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if key is None:
        monkeypatch.delenv(KEY_ENV, raising=False)
    else:
        monkeypatch.setenv(KEY_ENV, key)
    assert validator_module.main(_cli_args(tmp_path, *_full_matrix())) == 1
    captured = capsys.readouterr()
    assert "INVALID_SMOKE_RECEIPT" in captured.err
    assert key is None or key not in captured.out + captured.err


@pytest.mark.parametrize(
    "cells_text",
    [None, "{not json", '[{"a": 1, "a": 2}]', "[" * 200_000],
    # Explicit ids: the 200k-char case otherwise becomes the node id, and
    # pytest copies that into PYTEST_CURRENT_TEST, which Windows caps at
    # 32767 characters (ValueError at setup, pre-push pytest gate red).
    ids=["missing-file", "not-json", "duplicate-key", "truncated-array"],
)
def test_cli_reports_unreadable_input_as_usage_error(
    cells_text: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(KEY_ENV, TEST_KEY.decode("ascii"))
    args = _cli_args(tmp_path, *_full_matrix())
    cells_path = Path(args[1])
    if cells_text is None:
        cells_path.unlink()
    else:
        cells_path.write_text(cells_text, encoding="utf-8")
    assert validator_module.main(args) == 2
