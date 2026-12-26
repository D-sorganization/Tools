"""Behavioral tests for the cross-repo candidate Tools import proof (#6557)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.ci.inject_downstream_module import (
    SHADOW_CONTENT_MISMATCH as MIS,
)
from scripts.ci.inject_downstream_module import (
    ImportProbeSpec,
    InjectionError,
    prove_candidate_import,
    verify_recorded_proof,
)

INJECTOR = Path(__file__).parents[2] / "scripts/ci/inject_downstream_module.py"
CAND = "class StateError(RuntimeError):\n    pass\nTAG = 'candidate'\n"
STALE = "class StateError(RuntimeError):\n    pass\nTAG = 'stale-pin'\n"
UD = "class StateError(RuntimeError):\n    pass\nUD_OWN = True\n"
VEN, VEN_PY = "vendor/ud-tools/src", "vendor/ud-tools/src/shared/python"
MOD_SH, MOD_SRC = "shared.python.contracts", "src.shared.python.contracts"


def _ws(
    tmp: Path, src_t: str | None, ven_t: str | None, link: bool = False
) -> tuple[Path, Path]:
    tools, ds = tmp / "Tools", tmp / "_downstream"

    def build(root: Path, text: str | None, src: Path | None = None) -> Path:
        pkg = root / "shared/python"
        pkg.mkdir(parents=True, exist_ok=True)
        for rel in ("__init__.py", "shared/__init__.py", "shared/python/__init__.py"):
            (root / rel).write_text("", encoding="utf-8")
        dest = pkg / "contracts.py"
        if src is not None:
            try:
                os.symlink(src, dest)
            except OSError:
                dest.write_bytes(src.read_bytes())
        elif text is not None:
            dest.write_text(text, encoding="utf-8")
        return dest

    cand = build(tools / "src", CAND)
    build(ds / "src", src_t, cand if link and src_t == CAND else None)
    build(ds / VEN, ven_t, cand if link and ven_t == CAND else None)
    return tools, ds


def _run(tools: Path, cwd: Path, flags: str) -> tuple[int, dict[str, Any]]:
    env = dict(os.environ, TOOLS_REPO_ROOT=str(tools))
    pp = (tools, tools / "src/shared/python", tools / "src", tools / "src/python/src")
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in pp)
    cand = str(tools / "src/shared/python/contracts.py")
    cmd = [sys.executable, "-O", str(INJECTOR), "prove-import", "--source", cand]
    full = [*cmd, "--requires", "StateError", *flags.split()]
    proc = subprocess.run(full, cwd=cwd, env=env, capture_output=True, text=True)
    return proc.returncode, json.loads(proc.stdout)


def test_stale_pin_fallthrough_valid_layouts_and_forged_records(tmp_path: Path) -> None:
    """Stale copies/fallthroughs/forged records fail closed; valid layouts pass."""
    p_src = f"--module {MOD_SH} --path-entry src --path-entry . --expected-root src"
    p_prf = f"--module {MOD_SRC} --path-entry . --path-entry src --expected-root src"
    p_vpk = f"--module {MOD_SH} --path-entry {VEN} --expected-root {VEN}"
    p_vtp = f"--module contracts --path-entry {VEN_PY} --path-entry . --path-entry src"
    u_pk, u_tp = f"{p_vpk} --no-inherit-pythonpath", f"{p_vtp} --expected-root {VEN}"
    u_ms = f"--module contracts --path-entry {VEN_PY} --expected-root {VEN}"
    cases = [
        ("gm_src", STALE, STALE, p_src, MIS),
        ("gm_pref", STALE, CAND, p_prf, MIS),
        ("ud_pkg", UD, STALE, u_pk, MIS),
        ("ud_top", UD, STALE, u_tp, MIS),
        ("ud_miss", UD, None, u_ms, "ORIGIN_OUTSIDE_ROOT"),
    ]
    for name, src_t, ven_t, flags, code in cases:
        rc, body = _run(*_ws(tmp_path / name, src_t, ven_t), flags)
        assert rc == 1 and body["code"] == code
    rc, body = _run(
        *_ws(tmp_path / "gm_ok", CAND, CAND, link=True), f"{p_src} --module {MOD_SRC}"
    )
    assert rc == 0 and all(rec["matches_candidate"] for rec in body["records"])
    t_ud, ud = _ws(tmp_path / "ud_ok", UD, CAND, link=True)
    rc, body = _run(t_ud, ud, f"{p_src} --allow-downstream-override")
    assert rc == 0 and not body["records"][0]["matches_candidate"]
    rc, body = _run(t_ud, ud, u_tp)
    assert rc == 0 and body["records"][0]["matches_candidate"]
    cand = tmp_path / "gm_src/Tools/src/shared/python/contracts.py"
    stale_src = tmp_path / "gm_src/_downstream/src"
    spec = ImportProbeSpec(cand, MOD_SH, (stale_src,), stale_src, ("StateError",))
    sha = hashlib.sha256(CAND.encode()).hexdigest()
    rec: dict[str, Any] = {"module": MOD_SH, "origin_sha256": sha}
    rec.update(candidate_sha256=sha, matches_candidate=True)
    with pytest.raises(InjectionError, match=rf"\[{MIS}\]"):
        verify_recorded_proof(spec, rec)
    ok_spec = ImportProbeSpec(
        t_ud / "src/shared/python/contracts.py", MOD_SH, (ud / VEN,), ud / VEN
    )
    with pytest.raises(InjectionError, match=r"\[FORGED_RECORD\]"):
        verify_recorded_proof(ok_spec, {**rec, "origin_sha256": "0" * 64})
    for bad in ("", "a..b", "1bad", True, float("nan"), float("inf")):
        with pytest.raises(InjectionError, match=r"\[INVALID_ARGUMENT\]"):
            prove_candidate_import(ImportProbeSpec(cand, bad, (stale_src,)))  # type: ignore[arg-type]
