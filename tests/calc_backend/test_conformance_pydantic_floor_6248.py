"""Conformance install must not accept the pydantic release that downgrades core.

Job 144604870687 on Tools #6248 installed pydantic 2.12.5 beside
pydantic-core 2.50.5, then ``pip install -e ".[calc-mcp,test]"`` treated
``pydantic>=2.0.0`` as already satisfied and replaced core with 2.41.5.
pydantic 2.12.5 requires that older core. The imported pydantic still
required 2.50.5, which is the core pin of pydantic 2.14.4, and raised
SystemError before the conformance script ran.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]
_PYDANTIC_2125 = "2.12.5"
_PYDANTIC_2144 = "2.14.4"


def _pydantic_requirement(text: str) -> Requirement:
    """Return the pydantic requirement on one declared dependency line.

    Precondition: ``text`` starts with ``pydantic`` and is one specifier line.
    Postcondition: the result is named ``pydantic``, not ``pydantic-settings``
    or ``pydantic-core``.
    """
    requirement = Requirement(text.split("#", 1)[0].strip().strip("'\""))
    if requirement.name != "pydantic":
        raise AssertionError(f"{text!r} is not the pydantic requirement")
    return requirement


def _assert_rejects_core_downgrade(requirement: Requirement) -> None:
    """2.12.5 must not satisfy the install; 2.14.4 must."""
    assert not requirement.specifier.contains(_PYDANTIC_2125)
    assert requirement.specifier.contains(_PYDANTIC_2144)


def test_requirements_txt_rejects_pydantic_that_downgrades_core() -> None:
    match: Requirement | None = None
    for raw in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if stripped.startswith("pydantic>=") or stripped.startswith("pydantic=="):
            match = _pydantic_requirement(stripped)
            break
    assert match is not None, "requirements.txt has no pydantic pin"
    _assert_rejects_core_downgrade(match)


def test_calc_mcp_extra_rejects_pydantic_that_downgrades_core() -> None:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)
    declared = [
        item
        for item in project["project"]["optional-dependencies"]["calc-mcp"]
        if item.startswith("pydantic>=") or item.startswith("pydantic==")
    ]
    assert len(declared) == 1
    _assert_rejects_core_downgrade(_pydantic_requirement(declared[0]))
