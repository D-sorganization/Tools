"""Wheel-installed smoke test for the RustAgentAdapter Rust path (issue #3521).

Unlike ``test_rust_adapter_fallback.py`` (which proves graceful degradation
when ``ai_backend`` is *absent*), this module hard-fails when the wheel is
missing. It is the CI consumption gate: the ``maturin-ai-backend.yml``
workflow builds the ``ai_backend`` wheel (``--features python``), installs it,
and runs this test so the Rust path is *actually exercised* rather than only
uploaded as an artifact.

Run conditions:
- In normal local/CI suites where the wheel may be absent, the module is
  skipped at collection time (``importorskip``), so it never produces false
  failures.
- In the dedicated maturin gate (wheel installed) it runs and asserts the
  adapter builds and reports availability via the real extension.
"""

from __future__ import annotations

import os
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import pytest

_WHEEL_REQUIRED = os.environ.get("AI_BACKEND_WHEEL_REQUIRED") == "1"


def _is_compiled_extension(module: object) -> bool:
    """Return True when ``module`` is the compiled PyO3 extension, not a stub.

    Other test modules install a fake ``ai_backend`` into ``sys.modules`` to
    exercise the pure-Python fallback. ``importorskip`` alone accepts such a
    stub, which used to let this wheel-present gate run (and fail) in suites
    that never built the wheel; checking ``EXTENSION_SUFFIXES`` on the module
    file (or inside its package directory for maturin package layouts)
    distinguishes the real extension from any Python stub.
    """
    suffixes = tuple(EXTENSION_SUFFIXES)
    module_file = str(getattr(module, "__file__", "") or "")
    if module_file.endswith(suffixes):
        return True
    module_path = getattr(module, "__path__", None)
    if module_path:
        for entry in module_path:
            pkg_dir = Path(entry)
            if pkg_dir.is_dir() and any(
                child.is_file() and child.name.endswith(suffixes)
                for child in pkg_dir.iterdir()
            ):
                return True
    return False


# Hard requirement: this whole module is the wheel-present gate. When the
# extension is not installed the module is skipped (so it is inert in suites
# that lack a compiled wheel), but the maturin CI job installs the wheel first
# so the skip never triggers there. With AI_BACKEND_WHEEL_REQUIRED=1, a missing
# wheel is a hard failure (Linux qualification oracle 5).
if _WHEEL_REQUIRED:
    import importlib

    ai_backend = importlib.import_module("ai_backend")
    if not _is_compiled_extension(ai_backend):
        raise RuntimeError(
            "AI_BACKEND_WHEEL_REQUIRED=1 but ai_backend is not the compiled "
            "Rust extension"
        )
else:
    ai_backend = pytest.importorskip(
        "ai_backend",
        reason="ai_backend Rust wheel not installed; built+installed by maturin CI",
    )
    if not _is_compiled_extension(ai_backend):
        pytest.skip(
            "ai_backend resolves to a test stub, not the compiled Rust extension",
            allow_module_level=True,
        )

from src.shared.python.ai.adapters.rust_adapter import (  # noqa: E402
    RustAgentAdapter,
    ai_backend_available,
)

pytestmark = pytest.mark.parity

_ADAPTER_KWARGS = {
    "api_key": "smoke-key",  # pragma: allowlist secret
    "base_url": "https://api.example.com/v1",
    "model": "gpt-4",
}


def test_extension_exports_present() -> None:
    """The installed wheel exposes the core PyO3 classes the adapter uses."""
    required = {"AIConfig", "AIEngine", "MemoryManager", "RagPipeline"}
    missing = required - set(dir(ai_backend))
    assert not missing, f"ai_backend missing exports: {missing}"


def test_availability_reports_true_with_wheel() -> None:
    """With the wheel installed, the availability probe reports True."""
    assert ai_backend_available() is True
    assert RustAgentAdapter.is_available() is True


def test_adapter_builds_via_rust_path() -> None:
    """The adapter constructs against the real extension (Rust path exercised)."""
    adapter = RustAgentAdapter.try_create(**_ADAPTER_KWARGS)
    assert isinstance(adapter, RustAgentAdapter)
    ok, message = adapter.validate_connection()
    assert ok is True
    assert "Rust backend" in message
