"""Failing-first (RED) zero-mock pytest suite for Tools#6415 Slice 4:
WSCG Physics-Test Determinism & KKT/ZTCF Assertion Gate.

Refs #6415
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci.verify_wscg_physics_gate_6415 import (
    WscgPhysicsGateError,
    main,
    verify_kkt_ztcf_physics_assertions,
    verify_no_stale_vitest_artifacts,
    verify_physics_test_determinism,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci" / "verify_wscg_physics_gate_6415.py"

pytestmark = pytest.mark.unit

VALID_PHYSICS_TS = """\
import { describe, it, expect } from "vitest";

describe("A2 KKT and ZTCF physics", () => {
  it("enforces KKT constraint residual and ZTCF closure bound", () => {
    const kktResidual = 1.1e-13;
    const ztcfDelta = 1.2e-13;
    const rmsVelocity = 0.39;
    expect(kktResidual).toBeLessThanOrEqual(1.3e-13);
    expect(ztcfDelta).toBeLessThanOrEqual(1.3e-13);
    expect(rmsVelocity).toBeCloseTo(0.39, 2);
  });
});
"""


def _seed_clean_workspace(root: Path, content: str = VALID_PHYSICS_TS) -> Path:
    tdir = root / "tests" / "web" / "wscg_explorer"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "wscg_a2_kkt_ztcf.test.ts").write_text(content, encoding="utf-8")
    return tdir


def test_valid_kkt_ztcf_physics_suite_passes_all_gates(tmp_path: Path) -> None:
    tdir = _seed_clean_workspace(tmp_path)
    report = verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)
    assert report.physics_test_files == ("wscg_a2_kkt_ztcf.test.ts",)
    assert report.numeric_assertion_count >= 3
    assert report.has_kkt_tokens is True
    assert report.has_ztcf_tokens is True
    verify_physics_test_determinism(tdir)
    verify_no_stale_vitest_artifacts(tmp_path, tdir)


def test_rejects_trivial_smoke_stubs_without_kkt_ztcf_assertions(
    tmp_path: Path,
) -> None:
    stub = 'import { it, expect } from "vitest";\nit("s", () => expect(1).toBe(1));\n'
    tdir = _seed_clean_workspace(tmp_path, content=stub)
    with pytest.raises(WscgPhysicsGateError, match="MISSING_PHYSICS_ASSERTIONS"):
        verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)


def test_smoke_test_files_do_not_count_as_physics_evidence(tmp_path: Path) -> None:
    tdir = _seed_clean_workspace(tmp_path)
    (tdir / "wscg_a2_kkt_ztcf.test.ts").unlink()
    (tdir / "wscg_ci_smoke_6415.test.ts").write_text(VALID_PHYSICS_TS, encoding="utf-8")
    with pytest.raises(WscgPhysicsGateError, match="MISSING_PHYSICS_ASSERTIONS"):
        verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)


def test_comments_do_not_supply_kkt_or_ztcf_tokens(tmp_path: Path) -> None:
    content = (
        'import { it, expect } from "vitest";\n'
        "// kkt lagrange constraint residual a2 ztcf zvcf torque closure 141\n"
        'it("plain", () => {\n'
        "  expect(1 + 1).toBeLessThan(3);\n"
        "  expect(2 + 2).toBeGreaterThan(3);\n"
        "  expect(3).toBeCloseTo(3, 1);\n"
        "});\n"
    )
    tdir = _seed_clean_workspace(tmp_path, content=content)
    with pytest.raises(WscgPhysicsGateError, match="MISSING_PHYSICS_ASSERTIONS"):
        verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)


@pytest.mark.parametrize(
    "nondet_expr",
    [
        "const noise = Math.random();",
        "const ts = Date.now();",
        "const now = new Date();",
        "const t0 = performance.now();",
    ],
)
def test_rejects_nondeterministic_rng_and_clock_calls(
    tmp_path: Path, nondet_expr: str
) -> None:
    tdir = _seed_clean_workspace(
        tmp_path, content=f"{VALID_PHYSICS_TS}\n{nondet_expr}\n"
    )
    with pytest.raises(WscgPhysicsGateError, match="NONDETERMINISTIC_PHYSICS_TEST"):
        verify_physics_test_determinism(tdir)


def test_trivial_numeric_matcher_stubs_are_not_substantive(tmp_path: Path) -> None:
    content = (
        'import { describe, it, expect } from "vitest";\n'
        'describe("A2 KKT ZTCF physics", () => {\n'
        '  it("kkt ztcf", () => {\n'
        "    expect(1).toEqual(1);\n"
        "    expect(0).toBeLessThan(1);\n"
        "    expect(2).toBeGreaterThan(1);\n"
        "  });\n"
        "});\n"
    )
    tdir = _seed_clean_workspace(tmp_path, content=content)
    with pytest.raises(WscgPhysicsGateError, match="MISSING_PHYSICS_ASSERTIONS"):
        verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)


def test_valid_suite_with_extra_to_be_smoke_stubs_still_passes(tmp_path: Path) -> None:
    content = VALID_PHYSICS_TS.replace(
        'import { describe, it, expect } from "vitest";',
        'import { describe, it, expect } from "vitest";\n'
        'it("s", () => expect(1).toBe(1));\n'
        'it("t", () => expect(true).toBe(true));',
    )
    tdir = _seed_clean_workspace(tmp_path, content=content)
    report = verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)
    assert report.numeric_assertion_count == 3
    assert report.has_kkt_tokens is True
    assert report.has_ztcf_tokens is True


@pytest.mark.parametrize(
    "nondet_expr",
    [
        'const url = "http://x"; const r = Math.random();',
        'const a = "/*"; const r = Date.now(); const b = "*/";',
        "const tpl = `http://x`; const r = performance.now();",
    ],
)
def test_comment_markers_inside_string_literals_cannot_hide_nondeterminism(
    tmp_path: Path, nondet_expr: str
) -> None:
    tdir = _seed_clean_workspace(
        tmp_path, content=f"{VALID_PHYSICS_TS}\n{nondet_expr}\n"
    )
    with pytest.raises(WscgPhysicsGateError, match="NONDETERMINISTIC_PHYSICS_TEST"):
        verify_physics_test_determinism(tdir)


@pytest.mark.parametrize(
    "nondet_expr",
    [
        'const re = /\\/*$/; const x = s.replace(re, "");\nconst r = Math.random();',
        "const ok = /^https:\\/\\//.test(u); const r = Date.now();",
        "const sep = /[/*]/; const r = performance.now();",
        "if (/\\/\\//.test(u)) { const r = new Date(); }",
        "const m = s.match(/a\\/*/g); return Math.random();",
    ],
)
def test_comment_markers_inside_regex_literals_cannot_hide_nondeterminism(
    tmp_path: Path, nondet_expr: str
) -> None:
    tdir = _seed_clean_workspace(
        tmp_path, content=f"{VALID_PHYSICS_TS}\n{nondet_expr}\n"
    )
    with pytest.raises(WscgPhysicsGateError, match="NONDETERMINISTIC_PHYSICS_TEST"):
        verify_physics_test_determinism(tdir)


@pytest.mark.parametrize(
    "nondet_expr",
    [
        "const t = `a${ `//` }b`; const r = Math.random();",
        "const t = `a${ `/*` }b`; const r = Date.now();",
        "const t = `a${ {k: `//`}.k }b`; const r = performance.now();",
    ],
)
def test_comment_markers_inside_nested_template_literals_cannot_hide_nondeterminism(
    tmp_path: Path, nondet_expr: str
) -> None:
    tdir = _seed_clean_workspace(
        tmp_path, content=f"{VALID_PHYSICS_TS}\n{nondet_expr}\n"
    )
    with pytest.raises(WscgPhysicsGateError, match="NONDETERMINISTIC_PHYSICS_TEST"):
        verify_physics_test_determinism(tdir)


@pytest.mark.parametrize(
    "clean_expr",
    [
        'const t = `a${ "//" }b`;',
        'const t = `a${ {x: "}"} }b`;',
        "const t = `a${ `b${1}c` }d`;",
    ],
)
def test_template_interpolation_does_not_trip_the_determinism_ban(
    tmp_path: Path, clean_expr: str
) -> None:
    tdir = _seed_clean_workspace(
        tmp_path, content=f"{VALID_PHYSICS_TS}\n{clean_expr}\n"
    )
    verify_physics_test_determinism(tdir)


def test_nested_template_does_not_erase_physics_assertions(tmp_path: Path) -> None:
    tdir = _seed_clean_workspace(
        tmp_path, content="const t = `a${ `/*` }b`;\n" + VALID_PHYSICS_TS
    )
    report = verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)
    if report.numeric_assertion_count != 3:
        pytest.fail(f"expected 3 numeric assertions, got {report}")


@pytest.mark.parametrize(
    "clean_expr",
    [
        "const q = a / b; // Math.random() is banned here",
        "const q = (a) / 2 / (b); /* Date.now() */ const z = q;",
        "const q = arr[0] / 4; // performance.now()",
    ],
)
def test_division_is_not_mistaken_for_a_regex_literal(
    tmp_path: Path, clean_expr: str
) -> None:
    tdir = _seed_clean_workspace(
        tmp_path, content=f"{VALID_PHYSICS_TS}\n{clean_expr}\n"
    )
    verify_physics_test_determinism(tdir)


def test_regex_literal_does_not_erase_physics_assertions(tmp_path: Path) -> None:
    tdir = _seed_clean_workspace(
        tmp_path, content="const re = /\\/*$/;\n" + VALID_PHYSICS_TS
    )
    report = verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)
    if report.numeric_assertion_count != 3:
        pytest.fail(f"expected 3 numeric assertions, got {report}")


@pytest.mark.parametrize(
    "stubs",
    [
        (
            "expect(1).not.toEqual(2);",
            "expect(0).not.toBeGreaterThan(1);",
            "expect(2).not.toBeLessThan(1);",
        ),
        ("expect([1]).toEqual([1]);",) * 3,
        (
            'expect(1, "m").toEqual(1);',
            'expect(0, "m").toBeLessThan(1);',
            'expect(2, "m").toBeGreaterThan(1);',
        ),
        ("expect([]).toEqual([]);", "expect({}).toEqual({});", "expect().toEqual();"),
        (
            "expect({ a: 1 }).toEqual({ a: 1 });",
            "expect(`x`).toEqual(`x`);",
            "expect.soft(!0).toEqual(true);",
        ),
        (
            "await expect(1).resolves.toEqual(1);",
            "expect(1)\n      .not\n      .toEqual(2);",
            "expect([1, [2, -3e-2]]).toEqual([1, [2, -0.03]]);",
        ),
    ],
)
def test_constant_stub_forms_are_not_substantive(
    tmp_path: Path, stubs: tuple[str, ...]
) -> None:
    body = "".join(f"    {line}\n" for line in stubs)
    content = (
        'import { describe, it, expect } from "vitest";\n'
        'describe("A2 KKT ZTCF physics", () => {\n'
        f'  it("kkt ztcf", () => {{\n{body}  }});\n'
        "});\n"
    )
    tdir = _seed_clean_workspace(tmp_path, content=content)
    with pytest.raises(WscgPhysicsGateError, match="substantive_assertions=0 < 3"):
        verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)


def test_negated_and_messaged_assertions_on_values_still_count(
    tmp_path: Path,
) -> None:
    content = VALID_PHYSICS_TS.replace(
        "expect(kktResidual).toBeLessThanOrEqual(1.3e-13);",
        "expect(kktResidual).not.toBeGreaterThan(1.3e-13);",
    ).replace(
        "expect(ztcfDelta).toBeLessThanOrEqual(1.3e-13);",
        'expect(ztcfDelta, "ztcf closure").toBeLessThanOrEqual(1.3e-13);',
    )
    tdir = _seed_clean_workspace(tmp_path, content=content)
    report = verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)
    if report.numeric_assertion_count != 3:
        pytest.fail(f"expected 3 numeric assertions, got {report}")


def test_literal_subject_with_computed_matcher_is_substantive(tmp_path: Path) -> None:
    content = (
        'import { describe, it, expect } from "vitest";\n'
        'describe("A2 KKT ZTCF physics", () => {\n'
        '  it("kkt ztcf", () => {\n'
        "    expect(0).toBeLessThan(residual);\n"
        "    expect(0).toBeLessThan(margin);\n"
        "    expect(0).toBeLessThan(tolerance);\n"
        "  });\n"
        "});\n"
    )
    tdir = _seed_clean_workspace(tmp_path, content=content)
    report = verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)
    assert report.numeric_assertion_count == 3


def test_constant_stub_discount_applies_only_when_both_sides_are_literal(
    tmp_path: Path,
) -> None:
    content = (
        'import { describe, it, expect } from "vitest";\n'
        'describe("A2 KKT ZTCF physics", () => {\n'
        '  it("kkt ztcf", () => {\n'
        "    expect(1).toEqual(1);\n"
        "    expect(0).toBeLessThan(residual);\n"
        "    expect(2).toBeGreaterThan(limit);\n"
        "  });\n"
        "});\n"
    )
    tdir = _seed_clean_workspace(tmp_path, content=content)
    report = verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=2)
    assert report.numeric_assertion_count == 3
    with pytest.raises(WscgPhysicsGateError, match="substantive_assertions=2 < 3"):
        verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)


def test_unreadable_test_file_raises_coded_error_and_cli_exits_two(
    tmp_path: Path,
) -> None:
    tdir = _seed_clean_workspace(tmp_path)
    (tdir / "wscg_broken.test.ts").write_bytes(b"\xff\xfe\x00expect(")
    with pytest.raises(WscgPhysicsGateError, match="UNREADABLE_TEST_FILE"):
        verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=3)
    with pytest.raises(WscgPhysicsGateError, match="UNREADABLE_TEST_FILE"):
        verify_physics_test_determinism(tdir)
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            str(SCRIPT_PATH),
            "--repo-root",
            str(tmp_path),
            "--test-dir",
            str(tdir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "UNREADABLE_TEST_FILE" in proc.stderr


def test_failure_message_names_only_the_missing_evidence(tmp_path: Path) -> None:
    content = (
        'import { describe, it, expect } from "vitest";\n'
        'it("ztcf closure", () => {\n'
        "  const delta = 1.2e-13;\n"
        "  expect(delta).toBeLessThanOrEqual(1.3e-13);\n"
        "});\n"
    )
    tdir = _seed_clean_workspace(tmp_path, content=content)
    with pytest.raises(WscgPhysicsGateError) as caught:
        verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=1)
    message = str(caught.value)
    assert "kkt_tokens=False" in message
    assert "ztcf_tokens=False" not in message
    assert "substantive_assertions" not in message


@pytest.mark.parametrize(
    "artifact_rel",
    [
        "coverage",
        ".vitest-cache",
        "tests/web/wscg_explorer/coverage",
        "tests/web/wscg_explorer/.vitest-cache",
        "node_modules/.vitest",
    ],
)
def test_rejects_stale_coverage_and_vitest_cache_artifacts(
    tmp_path: Path, artifact_rel: str
) -> None:
    tdir = _seed_clean_workspace(tmp_path)
    (tmp_path / artifact_rel).mkdir(parents=True, exist_ok=True)
    with pytest.raises(WscgPhysicsGateError, match="STALE_VITEST_ARTIFACT"):
        verify_no_stale_vitest_artifacts(tmp_path, tdir)


def test_invalid_preconditions_raise_coded_errors(tmp_path: Path) -> None:
    tdir = _seed_clean_workspace(tmp_path)
    with pytest.raises(WscgPhysicsGateError, match="INVALID_PATH"):
        verify_kkt_ztcf_physics_assertions(tmp_path / "absent")
    with pytest.raises(WscgPhysicsGateError, match="INVALID_THRESHOLD"):
        verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=True)
    with pytest.raises(WscgPhysicsGateError, match="INVALID_THRESHOLD"):
        verify_kkt_ztcf_physics_assertions(tdir, min_physics_assertions=0)


def test_production_module_has_zero_bare_asserts_and_cli_exit_codes(
    tmp_path: Path,
) -> None:
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []

    tdir = _seed_clean_workspace(tmp_path)
    assert main(["--repo-root", str(tmp_path), "--test-dir", str(tdir)]) == 0

    (tmp_path / ".vitest-cache").mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            str(SCRIPT_PATH),
            "--repo-root",
            str(tmp_path),
            "--test-dir",
            str(tdir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "STALE_VITEST_ARTIFACT" in proc.stderr
