"""Unit tests for AI_BACKEND_WHEEL_REQUIRED strict import mode (#5684 slice 3)."""

from __future__ import annotations

import importlib
import sys

import pytest


def test_wheel_required_mode_fails_without_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oracle 5: missing wheel must fail, not skip, when the gate env is set."""
    monkeypatch.setenv("AI_BACKEND_WHEEL_REQUIRED", "1")
    # monkeypatch.delitem restores both entries afterwards: a bare pop used to
    # leave the already-collected wheel-smoke module without its ai_backend
    # stub, failing its later tests in the same session.
    for name in ("ai_backend", "tests.shared.python.ai.test_rust_adapter_wheel_smoke"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("tests.shared.python.ai.test_rust_adapter_wheel_smoke")
