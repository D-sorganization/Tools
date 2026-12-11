# ruff: noqa: E501
"""Tools #6323: retired claude-3-* defaults/lists must be gone.

Production defaults and static model catalogues must offer only current
supported Claude models (the 4.5 family already used by the Claude Code
adapter). Arbitrary user-supplied model strings remain the caller's choice.
"""

from __future__ import annotations

import pytest

from src.shared.python.ai.config import DEFAULT_ANTHROPIC_MODEL, get_anthropic_model
from src.shared.python.ai.gui._provider_registry_data import (
    AIProvider,
    provider_default_model,
    provider_model_names,
)

RETIRED_PREFIX = "claude-3"


def test_default_anthropic_model_is_current_supported() -> None:
    assert DEFAULT_ANTHROPIC_MODEL == "claude-sonnet-4-5"
    assert not DEFAULT_ANTHROPIC_MODEL.startswith(RETIRED_PREFIX)


@pytest.mark.parametrize(
    "provider", [AIProvider.ANTHROPIC, AIProvider.CLAUDE_CLI, AIProvider.CLINE_CLI]
)
def test_provider_defaults_are_current_supported(provider: AIProvider) -> None:
    default = provider_default_model(provider)
    assert default == "claude-sonnet-4-5"
    assert not default.startswith(RETIRED_PREFIX)


def test_provider_model_lists_have_no_retired_models() -> None:
    for provider in (AIProvider.ANTHROPIC, AIProvider.CLAUDE_CLI, AIProvider.CLINE_CLI):
        models = provider_model_names(provider)
        assert models, provider
        assert not any(name.startswith(RETIRED_PREFIX) for name in models), provider
        assert provider_default_model(provider) in models, provider


def test_anthropic_adapter_static_catalogue_has_no_retired_models() -> None:
    from src.shared.python.ai.adapters.anthropic_adapter import AnthropicAdapter

    models = AnthropicAdapter._STATIC_MODELS
    assert models
    assert not any(name.startswith(RETIRED_PREFIX) for name in models)
    assert DEFAULT_ANTHROPIC_MODEL in models


def test_get_anthropic_model_default_is_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    assert get_anthropic_model() == "claude-sonnet-4-5"
