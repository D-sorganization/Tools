"""The screw input helpers moved to ``_screw_inputs`` without changing behaviour.

``screw_analysis`` and ``screw_verification`` still import these names from
``screw_analysis``, so the re-exports must be the very same objects and must
fail closed exactly as before (#6391, file-size-budget split).
"""

from __future__ import annotations

import numpy as np
import pytest

import rate_of_closure.simulation._screw_inputs as _screw_inputs
import rate_of_closure.simulation.screw_analysis as screw_analysis
from rate_of_closure._contracts import PostconditionError, PreconditionError

_MOVED = ("require", "ensure", "_as_float_array", "_finite_real", "_vector3")


@pytest.mark.parametrize("name", _MOVED)
def test_screw_analysis_reexports_the_moved_helper(name: str) -> None:
    assert getattr(screw_analysis, name) is getattr(_screw_inputs, name)


def test_require_and_ensure_raise_their_contract_errors() -> None:
    with pytest.raises(PreconditionError):
        screw_analysis.require(False, "precondition")
    with pytest.raises(PostconditionError):
        screw_analysis.ensure(False, "postcondition")
    screw_analysis.require(True, "ok")
    screw_analysis.ensure(True, "ok")


@pytest.mark.parametrize(
    "bad",
    [
        [True, 0.0, 0.0],
        [1 + 2j, 0.0, 0.0],
        "1.0",
        bytearray(b"abc"),
        [10**400, 0.0, 0.0],
        np.array([True, False, True]),
    ],
)
def test_vector3_rejects_coerced_inputs(bad: object) -> None:
    with pytest.raises(PreconditionError):
        _screw_inputs._vector3(bad, "v")  # type: ignore[arg-type]


def test_as_float_array_rejects_cyclic_container() -> None:
    cyclic: list[object] = [1.0]
    cyclic.append(cyclic)
    with pytest.raises(PreconditionError, match="cyclic"):
        _screw_inputs._as_float_array(cyclic, "v")


def test_finite_real_accepts_reals_and_rejects_others() -> None:
    assert _screw_inputs._finite_real(np.float64(2.5), "x") == 2.5
    assert _screw_inputs._finite_real(3, "x") == 3.0
    for bad in (True, np.bool_(True), float("nan"), 10**400, "1"):
        with pytest.raises(PreconditionError):
            _screw_inputs._finite_real(bad, "x")


def test_vector3_returns_finite_float_vector() -> None:
    vector = _screw_inputs._vector3(np.array([1, 2, 3]), "v")
    assert vector.dtype == float
    np.testing.assert_array_equal(vector, [1.0, 2.0, 3.0])
