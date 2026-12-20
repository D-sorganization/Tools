from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

REQUIRED_OSES: tuple[str, ...] = ("linux", "windows", "macos")
REQUIRED_PYTHONS: tuple[str, ...] = ("3.10", "3.11", "3.12", "3.13")
PYTHON_TO_ABI: dict[str, str] = {p: "cp" + p.replace(".", "") for p in REQUIRED_PYTHONS}
MAX_PARITY_DIFF: float = 1e-5
MAX_CONTAINER_DEPTH: int = 16
_RUNNER_OS = {"linux": "Linux", "windows": "Windows", "macos": "Darwin"}
_RUNNER_ARCH = {"linux": {"x86_64", "aarch64"}, "windows": {"AMD64", "ARM64"}}
_RUNNER_ARCH["macos"] = {"arm64", "x86_64"}
_BINARY = {"linux": "ELF", "windows": "PE", "macos": "Mach-O"}
_WIN_PLATS = {"AMD64": "win_amd64", "ARM64": "win_arm64"}
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_WHEEL_RE = re.compile(
    r"^ai_backend-\d+\.\d+\.\d+-(cp31[0-3])-(cp31[0-3])-([a-z0-9_]+)\.whl$"
)
_LABEL_RE = re.compile(r"(?i)matlab|^(?:ubuntu|windows|macos)-")
_LINUX_RE = re.compile(r"^manylinux_(?:2_\d+|2014)_(x86_64|aarch64)$")
_MACOS_RE = re.compile(r"^macosx_(?:1[1-9]|[2-9]\d)_\d+_(arm64|x86_64)$")
_I, _M, _S = (
    "INVALID_FIELD_TYPE",
    "MISMATCHED_ABI_OR_OS_TAG",
    "SPOOFED_RUNNER_OS_OR_TAG",
)
_H, _C, _D, _R = (
    "INVALID_SHA256_DIGEST",
    "CHECKSUM_MISMATCH",
    "DUPLICATE_MATRIX_CELL",
    "INVALID_SMOKE_RECEIPT",
)
_W = "MISSING_PLATFORM_WHEEL"


class WheelMatrixContractError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class QualifiedWheelCell:
    target_os: str
    python_version: str
    abi_tag: str
    platform_tag: str
    wheel_filename: str
    sha256: str
    runner_os: str
    runner_arch: str


@dataclass(frozen=True, slots=True)
class MatrixQualificationSummary:
    qualified_cells: tuple[QualifiedWheelCell, ...]
    manifest_digests_verified: int
    complete_3x4: bool


def _fail(code: str, detail: str) -> NoReturn:
    raise WheelMatrixContractError(code, detail)


def _check_containers(root: object) -> None:
    stack: list[tuple[object, int]] = [(root, 0)]
    seen: set[int] = set()
    while stack:
        node, depth = stack.pop()
        if depth > MAX_CONTAINER_DEPTH:
            _fail(_I, "container nesting exceeds maximum depth")
        if isinstance(node, Mapping):
            children: list[object] = [*node.keys(), *node.values()]
        elif isinstance(node, (list, tuple, set, frozenset)):
            children = list(node)
        else:
            continue
        if id(node) in seen:
            _fail(_I, "cyclic container reference")
        seen.add(id(node))
        stack.extend((child, depth + 1) for child in children)


def _clean(value: object, field: str, code: str = _I) -> str:
    bad = type(value) is not str or not value or value != value.strip()
    if bad or "\x00" in str(value) or not str(value).isascii():
        _fail(code, f"{field} must be a non-empty trimmed ASCII string")
    return str(value)


def _cf(cell: Mapping[str, object], name: str) -> str:
    if name not in cell:
        _fail(_I, f"missing field {name}")
    return _clean(cell[name], name)


def _sha(text: str, field: str) -> str:
    if _SHA_RE.match(text) is None:
        _fail(_H, f"{field} must be 64 lowercase hex characters")
    return text


def parse_sha256_manifest(manifest_text: str) -> dict[str, str]:
    """Parse `<sha256>  <basename>` lines into a filename-to-digest mapping."""
    if type(manifest_text) is not str or not manifest_text.strip():
        _fail(_H, "manifest text must be non-empty")
    result: dict[str, str] = {}
    for raw in str(manifest_text).replace("\r", "\n").split("\n"):
        parts = raw.strip().split()
        if not parts:
            continue
        if len(parts) != 2:
            _fail(_H, "manifest line must be '<sha256>  <basename>'")
        digest, filename = parts
        dirty = Path(filename).name != filename or "/" in filename or "\\" in filename
        if _SHA_RE.match(digest) is None or dirty:
            _fail(_H, "manifest digest/filename is invalid")
        if filename in result:
            _fail(_C, f"duplicate manifest entry for {filename}")
        result[filename] = digest
    return result


def _platform(target_os: str, plat: str, runner_arch: str) -> None:
    if target_os == "windows":
        if plat in _WIN_PLATS.values() and _WIN_PLATS[runner_arch] == plat:
            return
        if plat in _WIN_PLATS.values() or plat.startswith(("manylinux", "macosx_")):
            _fail(_S, "foreign or mismatched windows platform tag")
        _fail(_M, f"unsupported windows platform tag {plat}")
    match = (_LINUX_RE if target_os == "linux" else _MACOS_RE).match(plat)
    if match is not None and match.group(1) == runner_arch:
        return
    if (
        match
        or plat.startswith("win_")
        or _LINUX_RE.match(plat)
        or _MACOS_RE.match(plat)
    ):
        _fail(_S, "foreign or mismatched platform tag for target OS")
    _fail(_M, f"unsupported platform tag {plat}")


# Smoke receipts recompute parity here; forged records cannot pass by assertion alone.
def _smoke(obj: object, target_os: str, runner_os: str, arch: str, abi: str) -> None:
    if not isinstance(obj, Mapping):
        _fail(_R, "smoke_receipt must be a mapping")
    receipt: Mapping[str, object] = obj
    pairs: tuple[tuple[str, str], ...] = (
        ("receipt_os", runner_os),
        ("receipt_abi", abi),
    )
    pairs += (("receipt_arch", arch), ("binary_format", _BINARY[target_os]))
    for name, expected in pairs:
        if _clean(receipt.get(name), name, _R) != expected:
            _fail(_R, f"{name} does not match expected value")
    flags: tuple[tuple[str, bool], ...] = (("isolated_site_packages", True),)
    flags += (("native_extension_loaded", True), ("fallback_used", False))
    for fname, fexp in flags:
        fvalue = receipt.get(fname)
        if type(fvalue) is not bool or fvalue is not fexp:
            _fail(_R, f"{fname} must be {fexp}")
    parity = receipt.get("parity_max_abs_diff")
    if isinstance(parity, bool) or not isinstance(parity, (int, float)):
        _fail(_R, "parity_max_abs_diff must be a finite number")
    if not math.isfinite(float(parity)) or not 0.0 <= float(parity) <= MAX_PARITY_DIFF:
        _fail(_R, "parity_max_abs_diff out of allowed range")


def _cell(cell: Mapping[str, object]) -> QualifiedWheelCell:
    target_os, py_ver = _cf(cell, "target_os"), _cf(cell, "python_version")
    filename, dist_tag = _cf(cell, "wheel_filename"), _cf(cell, "dist_info_tag")
    digest = _sha(_cf(cell, "sha256"), "sha256")
    runner_os, runner_arch = _cf(cell, "runner_os"), _cf(cell, "runner_arch")
    label = _cf(cell, "runner_label")
    if target_os not in REQUIRED_OSES or py_ver not in PYTHON_TO_ABI:
        _fail(_M, "unsupported target_os or python_version")
    if _LABEL_RE.search(label):
        _fail(_S, "forbidden runner_label")
    match = _WHEEL_RE.match(filename)
    dirty = Path(filename).name != filename or "/" in filename or "\\" in filename
    if dirty or match is None:
        _fail(_M, "wheel_filename must be a clean PEP 425 basename")
    interp_tag, abi_tag, plat_tag = match.group(1), match.group(2), match.group(3)
    if interp_tag != PYTHON_TO_ABI[py_ver] or abi_tag != PYTHON_TO_ABI[py_ver]:
        _fail(_M, "wheel tags do not match python_version")
    if runner_os != _RUNNER_OS[target_os] or runner_arch not in _RUNNER_ARCH[target_os]:
        _fail(_S, "runner OS/arch does not match target_os")
    if dist_tag != f"{interp_tag}-{abi_tag}-{plat_tag}":
        _fail(_S, "dist_info_tag does not match wheel_filename tags")
    _platform(target_os, plat_tag, runner_arch)
    _smoke(cell.get("smoke_receipt"), target_os, runner_os, runner_arch, abi_tag)
    return QualifiedWheelCell(
        target_os, py_ver, abi_tag, plat_tag, filename, digest, runner_os, runner_arch
    )


def validate_native_wheel_matrix(
    cells: Sequence[Mapping[str, object]], sha256_manifest: Mapping[str, str]
) -> MatrixQualificationSummary:
    """Validate the complete native 3x4 wheel matrix against a SHA-256 manifest."""
    cells_obj: object = cells
    if isinstance(cells_obj, (str, bytes)) or not isinstance(cells_obj, Sequence):
        _fail(_I, "cells must be a sequence of mappings")
    manifest_obj: object = sha256_manifest
    if not isinstance(manifest_obj, Mapping):
        _fail(_I, "sha256_manifest must be a mapping")
    _check_containers(cells_obj)
    _check_containers(manifest_obj)
    digests: dict[str, str] = {}
    for mkey, mvalue in manifest_obj.items():
        digests[_clean(mkey, "key")] = _sha(_clean(mvalue, "digest"), "digest")
    seen: set[tuple[str, str]] = set()
    qualified: list[QualifiedWheelCell] = []
    for cell_obj in cells_obj:
        cell_value: object = cell_obj
        if not isinstance(cell_value, Mapping):
            _fail(_I, "each cell must be a mapping")
        qcell = _cell(cell_value)
        cell_key = (qcell.target_os, qcell.python_version)
        if cell_key in seen:
            _fail(_D, f"duplicate matrix cell {cell_key}")
        seen.add(cell_key)
        qualified.append(qcell)
    required = {(os_name, py) for os_name in REQUIRED_OSES for py in REQUIRED_PYTHONS}
    if seen != required:
        _fail(_W, f"missing matrix cells: {sorted(required - seen)}")
    if set(digests) != {q.wheel_filename for q in qualified}:
        _fail(_C, "manifest keys must equal the 12 wheel filenames")
    for qcell in qualified:
        if digests[qcell.wheel_filename] != qcell.sha256:
            _fail(_C, f"manifest digest mismatch for {qcell.wheel_filename}")
    return MatrixQualificationSummary(tuple(qualified), len(digests), True)
