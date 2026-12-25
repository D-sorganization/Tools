"""TDD contract tests for single #5684 native wheel gate authority (#6542).

Covers all eight checklist invariants from the #6542 single-authority spec:
1. Exactly one CLI/verdict-writing entry point exists (retired second script).
2. Canonical gate rejects malformed evidence documents.
3. Canonical gate accepts valid evidence + keyed HMAC receipts + manifest, and
   rejects forged receipts, blocked cells, or digest mismatches in closure mode.
4. No workflow invokes a non-authoritative command as a closer.
5. Shared policy constants are bound from the canonical gate, never duplicated.
6. Evidence-document pre-check cannot emit or forge a closure verdict.
7. Pre-check failure semantics (exit 0/1/2) match the recorded contract.
8. Documentation names exactly one authority and matches workflow reality.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.ci import validate_ai_backend_native_matrix as canonical_gate
from scripts.ci.validate_ai_backend_native_matrix import (
    MAX_PARITY_DIFF,
    MAX_PARITY_REL_DIFF,
    REQUIRED_OSES,
    REQUIRED_PYTHONS,
    seal_smoke_receipt,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CI_SCRIPTS_DIR = REPO_ROOT / "scripts" / "ci"
CANONICAL_PATH = CI_SCRIPTS_DIR / "validate_ai_backend_native_matrix.py"
RETIRED_PATH = CI_SCRIPTS_DIR / "verify_ai_backend_native_wheel_matrix.py"
SCHEMA_PATH = CI_SCRIPTS_DIR / "ai_backend_native_matrix_schema.py"
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
RUST_DIST_DOC = REPO_ROOT / "docs" / "development" / "rust_distribution.md"

KEY_ENV = "AI_BACKEND_RECEIPT_HMAC_KEY"
TEST_KEY = b"test-verifier-key-single-auth-6542"
PY_TAGS = {"3.10": "cp310", "3.11": "cp311", "3.12": "cp312", "3.13": "cp313"}
OS_SPECS = {
    "linux": (
        "linux",
        "Linux",
        "x86_64",
        "fleet-linux-01",
        "manylinux_2_28_x86_64",
        "ELF",
    ),
    "windows": (
        "win32",
        "Windows",
        "AMD64",
        "fleet-win-native-01",
        "win_amd64",
        "PE",
    ),
    "macos": (
        "darwin",
        "Darwin",
        "arm64",
        "fleet-mac-native-01",
        "macosx_14_0_arm64",
        "Mach-O",
    ),
}


def _digest(os_name: str, py_ver: str) -> str:
    return hashlib.sha256(f"6542-{os_name}-{py_ver}".encode()).hexdigest()


def _evidence_doc(
    *, blocked_oses: set[str] | frozenset[str] = frozenset()
) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for os_name in REQUIRED_OSES:
        sys_plat, _r_os, r_arch, label, plat, _bfmt = OS_SPECS[os_name]
        for py_ver in REQUIRED_PYTHONS:
            if os_name in blocked_oses:
                cells.append(
                    {
                        "os": os_name,
                        "python_version": py_ver,
                        "status": "BLOCKED",
                        "sys_platform": None,
                        "wheel_tag": None,
                        "runner_label": None,
                        "runner_arch": None,
                        "sha256": None,
                        "size_bytes": None,
                        "parity_max_abs_diff": None,
                        "parity_max_rel_diff": None,
                        "blocker": {
                            "code": "MISSING_NATIVE_RUNNER_CAPACITY",
                            "reason": f"No {os_name} runner",
                        },
                    }
                )
            else:
                cp = PY_TAGS[py_ver]
                cells.append(
                    {
                        "os": os_name,
                        "python_version": py_ver,
                        "status": "QUALIFIED",
                        "sys_platform": sys_plat,
                        "wheel_tag": f"{cp}-{cp}-{plat}",
                        "runner_label": label,
                        "runner_arch": r_arch,
                        "sha256": _digest(os_name, py_ver),
                        "size_bytes": 4096,
                        "parity_max_abs_diff": 1e-6,
                        "parity_max_rel_diff": 1e-12,
                        "blocker": None,
                    }
                )
    return {
        "schema_version": 1,
        "governance": {
            "matlab_runner_repurposed": False,
            "hosted_runners_enabled": False,
        },
        "cells": cells,
    }


def _receipt_matrix(
    key: bytes = TEST_KEY,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    cells: list[dict[str, Any]] = []
    manifest: dict[str, str] = {}
    for os_name in REQUIRED_OSES:
        _sys_plat, r_os, r_arch, label, plat, bfmt = OS_SPECS[os_name]
        for py_ver in REQUIRED_PYTHONS:
            abi = PY_TAGS[py_ver]
            digest = _digest(os_name, py_ver)
            filename = f"ai_backend-0.4.0-{abi}-{abi}-{plat}.whl"
            receipt = {
                "wheel_sha256": digest,
                "receipt_os": r_os,
                "receipt_arch": r_arch,
                "receipt_abi": abi,
                "binary_format": bfmt,
                "isolated_site_packages": True,
                "native_extension_loaded": True,
                "fallback_used": False,
                "parity_max_abs_diff": 1e-6,
                "parity_max_rel_diff": 1e-12,
            }
            cells.append(
                {
                    "target_os": os_name,
                    "python_version": py_ver,
                    "wheel_filename": filename,
                    "dist_info_tag": f"{abi}-{abi}-{plat}",
                    "sha256": digest,
                    "runner_os": r_os,
                    "runner_arch": r_arch,
                    "runner_label": label,
                    "smoke_receipt": seal_smoke_receipt(receipt, key),
                }
            )
            manifest[filename] = digest
    return cells, manifest


def _write_closure_inputs(
    tmp_path: Path,
    cells: list[dict[str, Any]],
    manifest: dict[str, str],
    evidence: dict[str, Any] | None = None,
) -> list[str]:
    cells_path = tmp_path / "cells.json"
    manifest_path = tmp_path / "SHA256SUMS"
    cells_path.write_text(json.dumps(cells), encoding="utf-8")
    manifest_path.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in manifest.items()),
        encoding="utf-8",
    )
    args = ["--cells", str(cells_path), "--manifest", str(manifest_path)]
    if evidence is not None:
        doc_path = tmp_path / "evidence.json"
        doc_path.write_text(json.dumps(evidence), encoding="utf-8")
        args.extend(["--evidence-doc", str(doc_path)])
    return args


def _has_cli_entrypoint(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            return True
        if isinstance(node, ast.Import) and any(
            a.name == "argparse" for a in node.names
        ):
            return True
        if isinstance(node, ast.If):
            test = node.test
            if (
                isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Name)
                and test.left.id == "__name__"
            ):
                return True
    return False


def test_checklist_1_single_verdict_writer_and_retired_second_cli() -> None:
    """Exactly one #5684 native matrix gate CLI exists; second script is retired."""
    assert not RETIRED_PATH.exists(), (
        "verify_ai_backend_native_wheel_matrix.py must be retired"
    )
    assert CANONICAL_PATH.is_file()
    assert SCHEMA_PATH.is_file()
    assert not _has_cli_entrypoint(SCHEMA_PATH), (
        "shared schema module must never expose a CLI entrypoint"
    )
    schema_tree = ast.parse(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(schema_tree))

    matrix_clis = {
        p.name
        for p in CI_SCRIPTS_DIR.glob("*.py")
        if "native" in p.name and "matrix" in p.name and _has_cli_entrypoint(p)
    }
    assert matrix_clis == {"validate_ai_backend_native_matrix.py"}


def test_checklist_2_canonical_gate_rejects_malformed_evidence_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Canonical gate alone rejects malformed evidence documents."""
    bad = _evidence_doc(blocked_oses={"macos"})
    bad["cells"][0]["wheel_tag"] = "py3-none-any"
    with pytest.raises(canonical_gate.MatrixValidationError) as exc:
        canonical_gate.validate_native_matrix_evidence(bad)
    assert exc.value.code == "SPOOFED_NATIVE_PROVENANCE"

    bad_path = tmp_path / "bad_evidence.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    assert canonical_gate.main(["--evidence-doc", str(bad_path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err)["code"] == "SPOOFED_NATIVE_PROVENANCE"

    # Also rejected in combined closure mode even if receipts and manifest are valid.
    monkeypatch.setenv(KEY_ENV, TEST_KEY.decode("ascii"))
    cells, manifest = _receipt_matrix()
    args = _write_closure_inputs(tmp_path, cells, manifest, bad)
    assert canonical_gate.main(args) == 1
    assert "SPOOFED_NATIVE_PROVENANCE" in capsys.readouterr().err


def test_checklist_3_canonical_gate_closure_verifies_receipts_and_rejects_forgery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Canonical gate closes only with valid keyed receipts + manifest + evidence."""
    monkeypatch.setenv(KEY_ENV, TEST_KEY.decode("ascii"))
    cells, manifest = _receipt_matrix()
    evidence = _evidence_doc(blocked_oses=set())
    args = _write_closure_inputs(tmp_path, cells, manifest, evidence)
    assert canonical_gate.main(args) == 0
    assert "qualified 12 native wheels" in capsys.readouterr().out

    # Forged receipt (wrong key) is rejected even when evidence document is valid.
    forged_cells, forged_manifest = _receipt_matrix(
        key=b"forger-wrong-key-forger-wrong-key!"
    )
    forged_args = _write_closure_inputs(
        tmp_path, forged_cells, forged_manifest, evidence
    )
    assert canonical_gate.main(forged_args) == 1
    assert "INVALID_SMOKE_RECEIPT" in capsys.readouterr().err

    # Blocked evidence document cannot pass closure mode even with valid receipts.
    blocked_args = _write_closure_inputs(
        tmp_path, cells, manifest, _evidence_doc(blocked_oses={"macos"})
    )
    assert canonical_gate.main(blocked_args) == 1
    assert "MISSING_PLATFORM_WHEEL" in capsys.readouterr().err

    # Digest mismatch between evidence document and verified receipts is rejected.
    tampered_doc = copy.deepcopy(evidence)
    tampered_doc["cells"][0]["sha256"] = "f" * 64
    mismatch_args = _write_closure_inputs(tmp_path, cells, manifest, tampered_doc)
    assert canonical_gate.main(mismatch_args) == 1
    assert "CHECKSUM_MISMATCH" in capsys.readouterr().err


def test_checklist_4_no_workflow_invokes_non_authoritative_command() -> None:
    """No GitHub workflow invokes the retired script or uses pre-check as closer."""
    for workflow in sorted(WORKFLOWS_DIR.glob("*.yml")):
        text = workflow.read_text(encoding="utf-8")
        assert "verify_ai_backend_native_wheel_matrix" not in text, (
            f"{workflow.name} still references retired validator"
        )
        assert "--evidence-doc" not in text, (
            f"{workflow.name} must not wire non-authoritative --evidence-doc as closer"
        )


def test_checklist_5_shared_policy_constants_not_duplicated() -> None:
    """Shared schema binds canonical gate policy without duplicating constants."""
    policy = canonical_gate.CANONICAL_MATRIX_POLICY
    assert policy.required_oses == REQUIRED_OSES
    assert policy.required_pythons == REQUIRED_PYTHONS
    assert policy.max_parity_abs_diff == MAX_PARITY_DIFF
    assert policy.max_parity_rel_diff == MAX_PARITY_REL_DIFF

    schema_tree = ast.parse(SCHEMA_PATH.read_text(encoding="utf-8"))
    numeric_literals = {
        node.value
        for node in ast.walk(schema_tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    }
    assert MAX_PARITY_DIFF not in numeric_literals
    assert MAX_PARITY_REL_DIFF not in numeric_literals
    string_literals = {
        node.value
        for node in ast.walk(schema_tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    for forbidden in ("3.10", "3.11", "3.12", "3.13", "manylinux", "macosx_"):
        assert forbidden not in string_literals


def test_checklist_6_precheck_cannot_emit_or_forge_closure(
    tmp_path: Path,
) -> None:
    """Pre-check never produces a closure verdict, even on 12 qualified cells."""
    complete = _evidence_doc(blocked_oses=set())
    result = canonical_gate.validate_native_matrix_evidence(complete)
    assert result.is_closure is False
    assert result.all_cells_qualified is True
    payload_dict = result.to_dict()
    assert payload_dict["is_closure"] is False
    assert "ready_to_close" not in payload_dict

    # Forged top-level closure fields on a blocked document are ignored.
    forged = _evidence_doc(blocked_oses={"macos"})
    forged.update(
        {
            "is_closure": True,
            "ready_to_close": True,
            "qualified_count": 12,
            "blocked_count": 0,
            "blockers": [],
        }
    )
    recomputed = canonical_gate.validate_native_matrix_evidence(forged)
    assert recomputed.is_closure is False
    assert recomputed.all_cells_qualified is False
    assert (recomputed.qualified_count, recomputed.blocked_count) == (8, 4)

    # Direct MatrixEvaluation construction refuses is_closure=True.
    with pytest.raises(canonical_gate.MatrixValidationError) as exc:
        canonical_gate.MatrixEvaluation(
            qualified_count=12,
            blocked_count=0,
            all_cells_qualified=True,
            blockers=(),
            is_closure=True,
        )
    assert exc.value.code == "NON_AUTHORITATIVE_CLOSURE"

    # CLI pre-check mode runs under python -O and never emits closure wording.
    doc_path = tmp_path / "complete.json"
    doc_path.write_text(json.dumps(complete), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            "-m",
            "scripts.ci.validate_ai_backend_native_matrix",
            "--evidence-doc",
            str(doc_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 0
    assert "qualified 12 native wheels" not in proc.stdout
    assert json.loads(proc.stdout)["is_closure"] is False


def test_checklist_7_precheck_failure_semantics_and_cli_usage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Pre-check exits 0 on valid shape, 1 on malformed doc, 2 on bad CLI usage."""
    blocked_path = tmp_path / "blocked.json"
    blocked_path.write_text(
        json.dumps(_evidence_doc(blocked_oses={"macos"})), encoding="utf-8"
    )
    assert canonical_gate.main(["--evidence-doc", str(blocked_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["is_closure"] is False
    assert out["all_cells_qualified"] is False
    assert out["blocked_count"] == 4

    dup_key_path = tmp_path / "dup.json"
    dup_key_path.write_text(
        '{"schema_version": 1, "schema_version": 1}', encoding="utf-8"
    )
    assert canonical_gate.main(["--evidence-doc", str(dup_key_path)]) == 1
    err = json.loads(capsys.readouterr().err)
    assert err["code"] == "INVALID_INPUT"

    # Partial or empty CLI flags exit with usage error (2).
    with pytest.raises(SystemExit) as exc1:
        canonical_gate.main([])
    assert exc1.value.code == 2

    with pytest.raises(SystemExit) as exc2:
        canonical_gate.main(["--cells", str(blocked_path)])
    assert exc2.value.code == 2

    with pytest.raises(SystemExit) as exc3:
        canonical_gate.main(
            ["--evidence-doc", str(blocked_path), "--runner-labels", str(blocked_path)]
        )
    assert exc3.value.code == 2


def test_checklist_8_documentation_names_single_authority() -> None:
    """Docs and canonical module docstring name one authority matching workflows."""
    doc_text = RUST_DIST_DOC.read_text(encoding="utf-8")
    assert "scripts/ci/validate_ai_backend_native_matrix.py" in doc_text
    assert "verify_ai_backend_native_wheel_matrix.py" not in doc_text

    mod_doc = canonical_gate.__doc__ or ""
    assert "sole" in mod_doc.lower() or "only" in mod_doc.lower()
    assert "--evidence-doc" in mod_doc
    assert "verify_ai_backend_native_wheel_matrix" not in mod_doc
