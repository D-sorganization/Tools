"""Pin contract: opentelemetry-api must stay compatible with FastAPI telemetry.

FastAPI's native telemetry (``fastapi.telemetry._asgi``) calls
``opentelemetry._logs.get_logger(name, version, provider, schema_url=...)``
with positional arguments. opentelemetry-api 1.46 made ``version`` keyword-only,
so every request through a FastAPI app raised
``TypeError: get_logger() takes 1 positional argument``. Until FastAPI ships a
compatible call, the resolver must not select opentelemetry-api >= 1.46.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]
BROKEN_VERSION = "1.46.0"
KNOWN_GOOD_VERSION = "1.45.0"


def _requirement_lines_txt(path: Path) -> list[str]:
    return [
        line.split("#", maxsplit=1)[0].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def _fastapi_pyproject_groups() -> list[tuple[str, list[str]]]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    groups: list[tuple[str, list[str]]] = []
    for name, deps in data["project"].get("optional-dependencies", {}).items():
        if any(Requirement(d).name == "fastapi" for d in deps):
            groups.append((name, deps))
    return groups


def _assert_excludes_broken(declarations: list[str], where: str) -> None:
    otel = [
        Requirement(d)
        for d in declarations
        if d and Requirement(d).name == "opentelemetry-api"
    ]
    assert otel, f"{where}: no opentelemetry-api pin alongside fastapi"
    for req in otel:
        assert req.specifier.contains(KNOWN_GOOD_VERSION), where
        assert not req.specifier.contains(BROKEN_VERSION), where


def test_requirements_txt_excludes_broken_opentelemetry_api() -> None:
    _assert_excludes_broken(
        _requirement_lines_txt(ROOT / "requirements.txt"), "requirements.txt"
    )


@pytest.mark.parametrize(
    ("group", "deps"),
    _fastapi_pyproject_groups(),
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_pyproject_fastapi_groups_exclude_broken_opentelemetry_api(
    group: str, deps: list[str]
) -> None:
    _assert_excludes_broken(deps, f"pyproject extra {group}")
