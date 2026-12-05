"""``tools_version`` only masks a missing distribution (#6019).

A blind ``except Exception`` also turned a broken metadata lookup into the
placeholder version ``0.0.0``, which then went out in every provenance block.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Iterator

import pytest

from shared.python.calc_backend import agent_api


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    agent_api.tools_version.cache_clear()
    yield
    agent_api.tools_version.cache_clear()


def _raise(exc: Exception):  # type: ignore[no-untyped-def]
    def version(_name: str) -> str:
        raise exc

    return version


@pytest.mark.unit
def test_missing_distribution_reports_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        _raise(importlib.metadata.PackageNotFoundError("ud-tools")),
    )
    assert agent_api.tools_version() == "0.0.0"


@pytest.mark.unit
def test_unexpected_metadata_failure_is_not_masked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(importlib.metadata, "version", _raise(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        agent_api.tools_version()
