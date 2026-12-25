"""Sole acceptance gate for the native ``ai_backend`` 3x4 wheel matrix (#5684).

This module is the only CLI and closure authority for #5684 (#6542): import
:func:`validate_native_wheel_matrix` or run ``python -m
scripts.ci.validate_ai_backend_native_matrix --cells <path> --manifest <path>``
(exit 0: qualified, 1: contract violation, 2: unreadable input). Producers seal
receipts with :func:`seal_smoke_receipt`. Optional ``--evidence-doc <path>``
runs the non-authoritative :mod:`scripts.ci.ai_backend_native_matrix_schema`
pre-check (``"is_closure": false``; exit 1 on malformed evidence) and never
closes #5684 without verified keyed receipts and manifest.

Smoke receipts carry an HMAC-SHA256 digest over their canonical payload,
keyed by a verifier-held secret (:func:`validate_native_wheel_matrix` takes
``receipt_hmac_key``; producers need the same key to seal). The validator
recomputes the HMAC from the receipt it was given and compares it in constant
time, so a record edited in any field -- including a forged record resealed
by recomputing a plain unkeyed SHA-256, or replayed onto a rebuilt wheel --
is rejected unless the editor held the verifier key. The key must stay with
the verifier/broker: anyone who holds it can seal a receipt the validator
accepts, so key custody, not this module, bounds that trust.

The validator cross-checks evidence that must agree with itself: the wheel
filename, the dist-info tag, the runner reported OS/architecture, the wheel
digest named by each receipt and the SHA-256 manifest. It does not open the
wheel bytes themselves -- artifact integrity stays with the manifest digest and
the runner's transport checks -- and it does not attest that a runner really
exists; it only refuses evidence that is internally inconsistent or that does
not claim a native operating system.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from scripts.ci.ai_backend_native_matrix_schema import (
    CapacityBlocker,  # noqa: F401
    MatrixEvaluation,
    MatrixPolicy,
    MatrixValidationError,
    extract_complete_evidence_digests,
    format_evidence_precheck,
    load_evidence_document,
    validate_evidence_document,
)

REQUIRED_OSES: tuple[str, ...] = ("linux", "windows", "macos")
REQUIRED_PYTHONS: tuple[str, ...] = ("3.10", "3.11", "3.12", "3.13")
PYTHON_TO_ABI: dict[str, str] = {p: "cp" + p.replace(".", "") for p in REQUIRED_PYTHONS}
MAX_PARITY_DIFF: float = 1e-5
# Mandatory in addition to the absolute bound: it catches a large relative error
# while the absolute value still looks small. Neither bound is optional, so a
# self-reported relative difference can never waive the absolute one.
MAX_PARITY_REL_DIFF: float = 1e-9
MAX_CONTAINER_DEPTH: int = 16
# HMAC-SHA256 verifier keys shorter than this are brute-forceable offline.
_MIN_HMAC_KEY_BYTES: int = 32
# The CLI takes the key from the environment so it never appears in argv.
HMAC_KEY_ENV: str = "AI_BACKEND_RECEIPT_HMAC_KEY"
# glibc 2.17 is the manylinux2014 baseline; 2.39 is Ubuntu 24.04's glibc. Raise
# the ceiling deliberately when a newer build host is qualified.
MIN_GLIBC_MINOR: int = 17
MAX_GLIBC_MINOR: int = 39
_RUNNER_OS = {"linux": "Linux", "windows": "Windows", "macos": "Darwin"}
_RUNNER_ARCH = {"linux": {"x86_64", "aarch64"}, "windows": {"AMD64", "ARM64"}}
_RUNNER_ARCH["macos"] = {"arm64", "x86_64"}
_BINARY = {"linux": "ELF", "windows": "PE", "macos": "Mach-O"}
_WIN_PLATS = {"AMD64": "win_amd64", "ARM64": "win_arm64"}
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_WHEEL_RE = re.compile(
    r"^ai_backend-(\d+\.\d+\.\d+)-(cp31[0-3])-(cp31[0-3])-([a-z0-9_]+)\.whl$"
)
_LABEL_SHAPE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")
_LABEL_SPLIT_RE = re.compile(r"[._-]+")
_HOST_ID_RE = re.compile(r"^[a-z]*\d+$")
_TRAILING_DIGITS_RE = re.compile(r"\d+$")
_MANIFEST_LINE_RE = re.compile(r"^([0-9a-f]{64})  (\S+)$")
_MIN_LABEL_TOKENS: int = 3
_CONTAINER_TYPES = (list, tuple, set, frozenset)
# Pool tokens that can never attest a native build: the Linux-only fleet,
# MATLAB runners, virtualized/emulated hosts and hosted images (#5684).
_NON_NATIVE_LABEL_TOKENS = frozenset(
    {
        "matlab",
        "ubuntu",
        "debian",
        "centos",
        "fedora",
        "alpine",
        "rhel",
        "rocky",
        "alma",
        "suse",
        "hosted",
        "github",
        "actions",
        "ghactions",
        "docker",
        "container",
        "podman",
        "self",
        "selfhosted",
        "generic",
        "shared",
        "latest",
        "wsl",
        "qemu",
        "vm",
        "kvm",
        "utm",
        "wine",
        "vmware",
        "vbox",
        "virtual",
        "parallels",
        "lima",
        "colima",
        "orbstack",
        "tart",
        "cross",
        "emul",
        "hyper",
        "hyperv",
        "hypervisor",
        "esxi",
        "openstack",
        "lxc",
        "incus",
        "xen",
        "rosetta",
    }
)
_NON_NATIVE_LABEL_SUBSTRINGS: tuple[str, ...] = tuple(
    sorted(token for token in _NON_NATIVE_LABEL_TOKENS if len(token) >= 3)
)
_OS_LABEL_TOKENS: dict[str, frozenset[str]] = {
    "linux": frozenset({"linux"}),
    "windows": frozenset({"windows", "win", "mswin"}),
    "macos": frozenset({"macos", "darwin", "mac", "osx"}),
}
_ALL_OS_TOKENS: frozenset[str] = frozenset().union(*_OS_LABEL_TOKENS.values())
_GLIBC_MINORS = "|".join(map(str, range(MIN_GLIBC_MINOR, MAX_GLIBC_MINOR + 1)))
_LINUX_RE = re.compile(rf"^manylinux_(?:2_(?:{_GLIBC_MINORS})|2014)_(x86_64|aarch64)$")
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
_E = "REUSED_WHEEL_DIGEST"
_W = "MISSING_PLATFORM_WHEEL"
_V = "MIXED_WHEEL_VERSIONS"
_ENTER, _EXIT = 0, 1

CELL_FIELDS: frozenset[str] = frozenset(
    {
        "target_os",
        "python_version",
        "wheel_filename",
        "dist_info_tag",
        "sha256",
        "runner_os",
        "runner_arch",
        "runner_label",
        "smoke_receipt",
    }
)
RECEIPT_FIELDS: frozenset[str] = frozenset(
    {
        "wheel_sha256",
        "receipt_os",
        "receipt_arch",
        "receipt_abi",
        "binary_format",
        "isolated_site_packages",
        "native_extension_loaded",
        "fallback_used",
        "parity_max_abs_diff",
        "parity_max_rel_diff",
    }
)
RECEIPT_DIGEST_FIELD: str = "receipt_digest"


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


@dataclass(frozen=True, slots=True)
class _ReceiptExpectations:
    wheel_sha256: str
    runner_os: str
    runner_arch: str
    abi_tag: str
    binary_format: str


def _fail(code: str, detail: str) -> NoReturn:
    raise WheelMatrixContractError(code, detail)


def _require_key(key: object) -> bytes:
    """DbC boundary: the verifier key is exact ``bytes`` of at least 32 bytes."""
    if type(key) is not bytes or len(key) < _MIN_HMAC_KEY_BYTES:
        _fail(_R, "receipt_hmac_key must be bytes of at least 32 bytes")
    return key


def _record_height(pending: dict[int, int], parent_id: int | None, height: int) -> None:
    if parent_id is not None and height > pending.get(parent_id, 0):
        pending[parent_id] = height


def _check_containers(root: object) -> None:
    """Reject cycles and over-deep nesting while memoizing shared references.

    Each container is expanded at most once; its subtree height is reused on
    later DAG edges so depth limits remain exact without exponential blow-up.
    """
    stack: list[tuple[int, object, int, int | None]] = [(_ENTER, root, 0, None)]
    active: set[int] = set()
    heights: dict[int, tuple[object, int]] = {}
    pending: dict[int, int] = {}
    while stack:
        kind, node, depth, parent_id = stack.pop()
        node_id = id(node)
        if kind == _EXIT:
            active.discard(node_id)
            height = pending.pop(node_id, 0)
            heights[node_id] = (node, height)
            _record_height(pending, parent_id, height + 1)
            continue
        if depth > MAX_CONTAINER_DEPTH:
            _fail(_I, "container nesting exceeds maximum depth")
        if not isinstance(node, (Mapping, *_CONTAINER_TYPES)):
            _record_height(pending, parent_id, 1)
            continue
        if node_id in active:
            _fail(_I, "cyclic container reference")
        cached = heights.get(node_id)
        if cached is not None and cached[0] is node:
            if depth + cached[1] > MAX_CONTAINER_DEPTH:
                _fail(_I, "container nesting exceeds maximum depth")
            _record_height(pending, parent_id, cached[1] + 1)
            continue
        if isinstance(node, Mapping):
            children: list[object] = [*node.keys(), *node.values()]
        else:
            children = list(node)
        active.add(node_id)
        pending[node_id] = 0
        stack.append((_EXIT, node, depth, parent_id))
        stack.extend((_ENTER, child, depth + 1, node_id) for child in children)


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


def _canonical_token(value: object) -> str:
    """Encode one receipt value with its type so aliases cannot collide."""
    if value is None:
        return "n"
    if value is True:
        return "b:1"
    if value is False:
        return "b:0"
    if type(value) is int:
        return f"i:{value}"
    if type(value) is float:
        return f"f:{value!r}"
    if type(value) is str:
        return f"s:{json.dumps(value, ensure_ascii=True)}"
    _fail(_R, "receipt field has an unsupported value type")


def _snapshot_receipt(receipt: object) -> dict[str, object]:
    """Copy a receipt once so every later check sees the same values."""
    if not isinstance(receipt, Mapping):
        _fail(_R, "smoke_receipt must be a mapping")
    return dict(receipt)


def canonical_receipt_payload(receipt: Mapping[str, object]) -> bytes:
    """Return the deterministic payload that a receipt digest seals."""
    if not isinstance(receipt, Mapping):
        _fail(_R, "smoke_receipt must be a mapping")
    names = [_clean(name, "receipt field name", _R) for name in receipt]
    parts = [
        f"{name}={_canonical_token(receipt[name])}"
        for name in sorted(names)
        if name != RECEIPT_DIGEST_FIELD
    ]
    return "&".join(parts).encode("ascii")


def compute_smoke_receipt_digest(receipt: Mapping[str, object], key: bytes) -> str:
    """Return the HMAC-SHA256 digest of ``receipt``'s canonical payload.

    Recomputed by the validator from the supplied receipt and compared
    against the stored digest, so any edited field breaks it unless the
    editor held ``key``.
    """
    verifier_key = _require_key(key)
    return hmac.new(
        verifier_key, canonical_receipt_payload(receipt), hashlib.sha256
    ).hexdigest()


def seal_smoke_receipt(receipt: Mapping[str, object], key: bytes) -> dict[str, object]:
    """Return ``receipt`` without its old digest, plus a keyed HMAC digest.

    Producers call this once, after the smoke run has recorded every field,
    holding the verifier key. Editing any field afterwards without the key
    is detected by recomputation in :func:`validate_native_wheel_matrix`.
    """
    verifier_key = _require_key(key)
    sealed = _snapshot_receipt(receipt)
    sealed.pop(RECEIPT_DIGEST_FIELD, None)
    sealed[RECEIPT_DIGEST_FIELD] = compute_smoke_receipt_digest(sealed, verifier_key)
    return sealed


def _is_clean_basename(filename: str) -> bool:
    return (
        bool(filename)
        and filename.isascii()
        and "\x00" not in filename
        and filename not in {".", ".."}
        and not filename.startswith("*")
        and "/" not in filename
        and "\\" not in filename
        and Path(filename).name == filename
    )


def parse_sha256_manifest(manifest_text: str) -> dict[str, str]:
    """Parse exact `<sha256>  <basename>` lines into a filename-to-digest mapping."""
    if type(manifest_text) is not str or not manifest_text.strip():
        _fail(_H, "manifest text must be non-empty")
    result: dict[str, str] = {}
    for raw in manifest_text.replace("\r", "\n").split("\n"):
        if not raw.strip():
            continue
        match = _MANIFEST_LINE_RE.match(raw)
        if match is None:
            _fail(_H, "manifest line must be '<sha256>  <basename>'")
        digest, filename = match.group(1), match.group(2)
        if not _is_clean_basename(filename):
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


def _normalize_allowlist(
    allowlist: Mapping[str, Collection[str]],
) -> dict[str, frozenset[str]]:
    if not isinstance(allowlist, Mapping):
        _fail(_S, "allowed_runner_labels must be a mapping of OS to label sets")
    if any(key not in REQUIRED_OSES for key in allowlist):
        _fail(_S, "allowed_runner_labels has unknown OS key(s)")
    normalized: dict[str, frozenset[str]] = {}
    for os_name in REQUIRED_OSES:
        entries = allowlist.get(os_name)
        if isinstance(entries, (str, bytes)) or not isinstance(entries, Collection):
            _fail(_S, f"allowed_runner_labels[{os_name!r}] must be a collection")
        labels = frozenset(_clean(item, "allowlist label", _S) for item in entries)
        if not labels:
            _fail(_S, f"allowed_runner_labels[{os_name!r}] must be non-empty")
        normalized[os_name] = labels
    return normalized


def _runner_label(
    target_os: str, label: str, allowed: frozenset[str] | None = None
) -> None:
    """Require a native runner label naming pool, OS and host (or allowlist).

    Mixed case is rejected instead of lowered. When ``allowed`` is supplied,
    exact membership in the fleet-registered allowlist is required and
    sufficient (the structural heuristics are skipped); otherwise the
    hardened pool/OS/host and non-native token checks apply.
    """
    if _LABEL_SHAPE_RE.match(label) is None:
        _fail(_S, "runner_label must be a lowercase slug of 3-64 characters")
    if allowed is not None:
        if label not in allowed:
            _fail(_S, "runner_label is not in the fleet-registered allowlist")
        return
    tokens = [token for token in _LABEL_SPLIT_RE.split(label) if token]
    if len(tokens) < _MIN_LABEL_TOKENS:
        _fail(_S, "runner_label must name a pool, an operating system and a host")
    if _HOST_ID_RE.match(tokens[-1]) is None:
        _fail(_S, "runner_label must end with a host identifier")
    for token in tokens:
        stem = _TRAILING_DIGITS_RE.sub("", token)
        bad_token = (
            token in _NON_NATIVE_LABEL_TOKENS or stem in _NON_NATIVE_LABEL_TOKENS
        )
        bad_sub = any(sub in token for sub in _NON_NATIVE_LABEL_SUBSTRINGS)
        if bad_token or bad_sub:
            _fail(_S, "runner_label names a hosted, virtual or Linux-only pool")
    home = _OS_LABEL_TOKENS[target_os]
    if any(token in _ALL_OS_TOKENS - home for token in tokens):
        _fail(_S, "runner_label names a foreign operating system")
    positions = [pos for pos, token in enumerate(tokens) if token in home]
    if not positions or positions[0] == 0:
        _fail(_S, "runner_label is not bound to the target operating system")


def platform_tag_is_supported(
    target_os: str, plat_tag: object, runner_arch: object
) -> bool:
    """Return whether ``plat_tag`` is a supported native tag for the target.

    Public predicate for evidence validators that must apply this gate's
    platform-tag policy instead of re-implementing the glibc range, macOS
    floor or architecture congruence.
    """
    if (
        target_os not in REQUIRED_OSES
        or not isinstance(plat_tag, str)
        or not isinstance(runner_arch, str)
        or runner_arch not in _RUNNER_ARCH[target_os]
    ):
        return False
    try:
        _platform(target_os, plat_tag, runner_arch)
    except WheelMatrixContractError:
        return False
    return True


def runner_label_is_native(
    target_os: str, label: object, allowed: frozenset[str] | None = None
) -> bool:
    """Return whether ``label`` names a native runner for ``target_os``.

    Public predicate mirroring :func:`_runner_label`: exact allowlist
    membership when ``allowed`` is supplied, otherwise the hardened
    pool/OS/host and non-native token checks.
    """
    if target_os not in REQUIRED_OSES or not isinstance(label, str):
        return False
    try:
        _runner_label(target_os, label, allowed)
    except WheelMatrixContractError:
        return False
    return True


CANONICAL_MATRIX_POLICY = MatrixPolicy(
    required_oses=REQUIRED_OSES,
    required_pythons=REQUIRED_PYTHONS,
    max_parity_abs_diff=MAX_PARITY_DIFF,
    max_parity_rel_diff=MAX_PARITY_REL_DIFF,
    platform_tag_is_supported=platform_tag_is_supported,
    runner_label_is_native=runner_label_is_native,
)


def validate_native_matrix_evidence(payload: Mapping[str, object]) -> MatrixEvaluation:
    """Validate an evidence document against the canonical gate policy (non-closure)."""
    return validate_evidence_document(payload, policy=CANONICAL_MATRIX_POLICY)


def _parity(receipt: Mapping[str, object], name: str) -> float:
    value = receipt.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(_R, f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError:
        _fail(_R, f"{name} must be a finite non-negative number")
    if not math.isfinite(number) or number < 0.0:
        _fail(_R, f"{name} must be a finite non-negative number")
    return number


def _smoke(obj: object, expected: _ReceiptExpectations, key: bytes) -> None:
    """Verify a sealed smoke receipt against the evidence the cell claims."""
    receipt = _snapshot_receipt(obj)
    names = {_clean(name, "receipt field name", _R) for name in receipt}
    unknown = sorted(names - RECEIPT_FIELDS - {RECEIPT_DIGEST_FIELD})
    if unknown:
        _fail(_R, f"unknown smoke_receipt field(s) {unknown}")
    missing = sorted(RECEIPT_FIELDS - names)
    if missing:
        _fail(_R, f"missing smoke_receipt field(s) {missing}")
    # Recompute the keyed HMAC before trusting any asserted field, so a forged
    # or edited record is caught unless its editor held the verifier key.
    recomputed = compute_smoke_receipt_digest(receipt, key)
    supplied = _clean(receipt.get(RECEIPT_DIGEST_FIELD), RECEIPT_DIGEST_FIELD, _R)
    if not hmac.compare_digest(recomputed, supplied):
        _fail(_R, "smoke_receipt HMAC does not match its canonical payload")
    if _clean(receipt.get("wheel_sha256"), "wheel_sha256", _R) != expected.wheel_sha256:
        _fail(_R, "smoke_receipt is not bound to the declared wheel digest")
    pairs: tuple[tuple[str, str], ...] = (
        ("receipt_os", expected.runner_os),
        ("receipt_arch", expected.runner_arch),
        ("receipt_abi", expected.abi_tag),
        ("binary_format", expected.binary_format),
    )
    for name, expected_value in pairs:
        if _clean(receipt.get(name), name, _R) != expected_value:
            _fail(_R, f"{name} does not match expected value")
    flags: tuple[tuple[str, bool], ...] = (
        ("isolated_site_packages", True),
        ("native_extension_loaded", True),
        ("fallback_used", False),
    )
    for fname, fexp in flags:
        if receipt.get(fname) is not fexp:
            _fail(_R, f"{fname} must be {fexp}")
    abs_diff = _parity(receipt, "parity_max_abs_diff")
    rel_diff = _parity(receipt, "parity_max_rel_diff")
    # Both bounds are mandatory: a self-reported relative difference must never
    # waive the absolute tolerance (a resealing producer controls both anyway).
    if abs_diff > MAX_PARITY_DIFF:
        _fail(_R, "parity absolute difference exceeds its mandatory bound")
    if rel_diff > MAX_PARITY_REL_DIFF:
        _fail(_R, "parity relative difference exceeds its bound")


def _wheel_version(filename: str) -> str:
    match = _WHEEL_RE.match(filename)
    if match is None:
        _fail(_M, "wheel_filename must be a clean PEP 425 basename")
    return match.group(1)


def _cell(
    cell: Mapping[str, object],
    key: bytes,
    allowlist: dict[str, frozenset[str]] | None,
) -> QualifiedWheelCell:
    names = {_clean(name, "cell field name") for name in cell}
    unknown = sorted(names - CELL_FIELDS)
    if unknown:
        _fail(_I, f"unknown cell field(s) {unknown}")
    target_os, py_ver = _cf(cell, "target_os"), _cf(cell, "python_version")
    filename, dist_tag = _cf(cell, "wheel_filename"), _cf(cell, "dist_info_tag")
    digest = _sha(_cf(cell, "sha256"), "sha256")
    runner_os, runner_arch = _cf(cell, "runner_os"), _cf(cell, "runner_arch")
    label = _cf(cell, "runner_label")
    if target_os not in REQUIRED_OSES or py_ver not in PYTHON_TO_ABI:
        _fail(_M, "unsupported target_os or python_version")
    _runner_label(
        target_os, label, allowlist[target_os] if allowlist is not None else None
    )
    match = _WHEEL_RE.match(filename)
    if not _is_clean_basename(filename) or match is None:
        _fail(_M, "wheel_filename must be a clean PEP 425 basename")
    interp_tag, abi_tag, plat_tag = match.group(2, 3, 4)
    if interp_tag != PYTHON_TO_ABI[py_ver] or abi_tag != PYTHON_TO_ABI[py_ver]:
        _fail(_M, "wheel tags do not match python_version")
    if runner_os != _RUNNER_OS[target_os] or runner_arch not in _RUNNER_ARCH[target_os]:
        _fail(_S, "runner OS/arch does not match target_os")
    if dist_tag != f"{interp_tag}-{abi_tag}-{plat_tag}":
        _fail(_S, "dist_info_tag does not match wheel_filename tags")
    _platform(target_os, plat_tag, runner_arch)
    expectations = _ReceiptExpectations(
        wheel_sha256=digest,
        runner_os=runner_os,
        runner_arch=runner_arch,
        abi_tag=abi_tag,
        binary_format=_BINARY[target_os],
    )
    _smoke(cell.get("smoke_receipt"), expectations, key)
    return QualifiedWheelCell(
        target_os, py_ver, abi_tag, plat_tag, filename, digest, runner_os, runner_arch
    )


def validate_native_wheel_matrix(
    cells: Sequence[Mapping[str, object]],
    sha256_manifest: Mapping[str, str],
    receipt_hmac_key: bytes,
    allowed_runner_labels: Mapping[str, Collection[str]] | None = None,
) -> MatrixQualificationSummary:
    """Validate the complete native 3x4 wheel matrix against a SHA-256 manifest.

    Every cell must carry a smoke receipt whose HMAC, recomputed here with
    the verifier-held ``receipt_hmac_key``, matches and is bound to that
    cell's wheel digest, all twelve digests must be distinct, all wheels must
    share one version, and the
    manifest must contain exactly the twelve wheel filenames with matching
    digests. When ``allowed_runner_labels`` is passed, every label must belong
    to its OS allowlist. Raises :class:`WheelMatrixContractError` with the
    offending code otherwise.
    """
    verifier_key = _require_key(receipt_hmac_key)
    allowlist = (
        _normalize_allowlist(allowed_runner_labels)
        if allowed_runner_labels is not None
        else None
    )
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
        qcell = _cell(cell_value, verifier_key, allowlist)
        cell_key = (qcell.target_os, qcell.python_version)
        if cell_key in seen:
            _fail(_D, f"duplicate matrix cell {cell_key}")
        seen.add(cell_key)
        qualified.append(qcell)
    required = {(os_name, py) for os_name in REQUIRED_OSES for py in REQUIRED_PYTHONS}
    if seen != required:
        _fail(_W, f"missing matrix cells: {sorted(required - seen)}")
    versions = {_wheel_version(q.wheel_filename) for q in qualified}
    if len(versions) != 1:
        _fail(_V, f"matrix mixes wheel versions {sorted(versions)}")
    if set(digests) != {q.wheel_filename for q in qualified}:
        _fail(_C, "manifest keys must equal the 12 wheel filenames")
    for qcell in qualified:
        if digests[qcell.wheel_filename] != qcell.sha256:
            _fail(_C, f"manifest digest mismatch for {qcell.wheel_filename}")
    if len({q.sha256 for q in qualified}) != len(qualified):
        _fail(_E, "each wheel in the matrix must carry a distinct sha256 digest")
    return MatrixQualificationSummary(tuple(qualified), len(digests), True)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key in JSON object")
    return result


def _load_json(path: Path) -> Any:
    """Load untyped JSON; the validator checks its shape."""
    text = path.read_text(encoding="utf-8")
    return json.loads(text, object_pairs_hook=_unique_object)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate the native ai_backend 3x4 wheel matrix.",
        epilog=f"The receipt HMAC key is read from the {HMAC_KEY_ENV} variable.",
    )
    parser.add_argument("--cells", type=Path, help="JSON cell array (closure mode)")
    parser.add_argument("--manifest", type=Path, help="SHA-256 list (closure mode)")
    parser.add_argument("--runner-labels", type=Path, help="OS-to-labels JSON")
    parser.add_argument("--evidence-doc", type=Path, help="3x4 evidence JSON")
    return parser


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args(argv)
    has_cells, has_manifest = args.cells is not None, args.manifest is not None
    if has_cells != has_manifest:
        parser.error("--cells and --manifest must be supplied together")
    if not has_cells and args.evidence_doc is None:
        parser.error("provide --cells and --manifest, or --evidence-doc")
    if args.runner_labels is not None and not has_cells:
        parser.error("--runner-labels requires --cells and --manifest")
    return args


def _cross_check_evidence(summary: MatrixQualificationSummary, doc_path: Path) -> None:
    ev, digests = extract_complete_evidence_digests(
        load_evidence_document(doc_path), policy=CANONICAL_MATRIX_POLICY
    )
    if not ev.all_cells_qualified:
        _fail(_W, f"evidence document still has {ev.blocked_count} blocked cells")
    for q in summary.qualified_cells:
        if digests.get((q.target_os, q.python_version)) != q.sha256:
            _fail(_C, f"evidence digest mismatch for {q.target_os}/{q.python_version}")


def _validate_files(args: argparse.Namespace) -> MatrixQualificationSummary:
    labels = args.runner_labels
    allowlist = _normalize_allowlist(_load_json(labels)) if labels is not None else None
    summary = validate_native_wheel_matrix(
        _load_json(args.cells),
        parse_sha256_manifest(args.manifest.read_text(encoding="utf-8")),
        os.environ.get(HMAC_KEY_ENV, "").encode("utf-8", "surrogateescape"),
        allowed_runner_labels=allowlist,
    )
    if args.evidence_doc is not None:
        _cross_check_evidence(summary, args.evidence_doc)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Validate matrix evidence files and return the process exit code."""
    args = _parse_args(argv)
    if args.cells is None:
        rc, out, err = format_evidence_precheck(
            args.evidence_doc, policy=CANONICAL_MATRIX_POLICY
        )
        if out:
            sys.stdout.write(out)
        if err:
            sys.stderr.write(err)
        return rc
    try:
        summary = _validate_files(args)
    except (WheelMatrixContractError, MatrixValidationError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    except (OSError, ValueError, RecursionError) as exc:
        sys.stderr.write(f"cannot read matrix evidence: {exc}\n")
        return 2
    sys.stdout.write(f"qualified {len(summary.qualified_cells)} native wheels\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
