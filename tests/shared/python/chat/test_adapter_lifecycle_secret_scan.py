"""The Ollama placeholder must not need a secret allowlist pragma.

``_build_ollama`` passes the literal ``"ollama"`` as a placeholder API key
because a local Ollama server ignores credentials. Marking that line with an
allowlist pragma makes it a reportable finding for allowlist audits
(``detect-secrets --only-allowlisted``), which fails the whole-tree
merge-queue secret scan in downstream consumers (UpstreamDrift#16409).
The placeholder is not a credential, so it must be named as a placeholder
instead of being allowlisted as a secret.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
MODULE = ROOT / "src" / "shared" / "python" / "ai" / "gui" / "_adapter_lifecycle.py"


def test_adapter_lifecycle_reports_no_allowlisted_secrets() -> None:
    """An allowlist audit of the module must report zero findings."""
    pytest.importorskip("detect_secrets")
    from detect_secrets.core.scan import scan_for_allowlisted_secrets_in_file
    from detect_secrets.settings import default_settings

    with default_settings():
        findings = list(scan_for_allowlisted_secrets_in_file(str(MODULE)))
    assert findings == [], (
        "allowlisted secrets remain in _adapter_lifecycle.py; name the "
        "Ollama placeholder instead of allowlisting it as a secret"
    )


def test_ollama_placeholder_stays_a_plain_literal() -> None:
    """The placeholder value stays visible as the ``"ollama"`` literal.

    Renaming the variable must not hide the value behind indirection that a
    reviewer cannot see, and the adapter must still receive an ``api_key``.
    """
    source = MODULE.read_text(encoding="utf-8")
    assert 'placeholder_token = "ollama"' in source
    assert "api_key=placeholder_token" in source
