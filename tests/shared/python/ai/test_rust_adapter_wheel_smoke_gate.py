"""The wheel-present gate must reject a stub ``ai_backend`` module.

``test_rust_adapter_wheel_smoke.py`` is the CI consumption gate for the
compiled PyO3 extension. Other test modules install a fake ``ai_backend`` in
``sys.modules``; ``importorskip`` used to accept that stub, so the gate ran
(and failed) in suites that never built the wheel.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SMOKE_TEST = "tests/shared/python/ai/test_rust_adapter_wheel_smoke.py"
_STUB_SOURCE = "AIConfig = AIEngine = MemoryManager = RagPipeline = object\n"
_MODULE_LEVEL_SKIP_EXIT_CODE = 5


def test_wheel_smoke_gate_skips_a_stub_ai_backend(tmp_path: Path) -> None:
    """A stub ``ai_backend`` must not satisfy the compiled-wheel gate."""
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    (stub_dir / "ai_backend.py").write_text(_STUB_SOURCE, encoding="utf-8")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(stub_dir), str(_REPO_ROOT)]),
        "AI_BACKEND_WHEEL_REQUIRED": "",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            _SMOKE_TEST,
            "--import-mode=importlib",
            "-q",
            "--no-header",
            "-rs",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
        ],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == _MODULE_LEVEL_SKIP_EXIT_CODE, output
    assert "not the compiled Rust extension" in output, output


def test_wheel_smoke_gate_accepts_package_with_compiled_binary(tmp_path: Path) -> None:
    """A maturin package layout containing an EXTENSION_SUFFIXES file is accepted."""
    from importlib.machinery import EXTENSION_SUFFIXES

    pkg_dir = tmp_path / "ai_backend"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text(_STUB_SOURCE, encoding="utf-8")

    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(tmp_path), str(_REPO_ROOT), str(_REPO_ROOT / "src")]
        ),
        "AI_BACKEND_WHEEL_REQUIRED": "1",
    }
    probe = [
        sys.executable,
        "-c",
        (
            "import importlib; "
            "m = importlib.import_module("
            "'tests.shared.python.ai.test_rust_adapter_wheel_smoke'); "
            "assert m._is_compiled_extension(importlib.import_module('ai_backend'))"
        ),
    ]

    without_so = subprocess.run(
        probe, cwd=_REPO_ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert without_so.returncode != 0
    assert "not the compiled Rust extension" in (without_so.stdout + without_so.stderr)

    (pkg_dir / f"ai_backend{EXTENSION_SUFFIXES[0]}").write_bytes(b"")
    with_so = subprocess.run(
        probe, cwd=_REPO_ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert with_so.returncode == 0, with_so.stdout + with_so.stderr
