"""Wave-2 (#6206) fail-closed guards for rotation-converter overflow.

Finite extreme inputs can overflow inside the rotation/twist engines
and produce non-finite outputs. The endpoints must not report such
results as HTTP 200 success (JSON renders inf/nan as ``null``); they
fail closed with HTTP 422, mirroring the other calc-backend routers.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from shared.python.calc_backend.app import app

client = TestClient(app, raise_server_exceptions=False)

_EXTREME = 1e308


def test_reference_frame_twist_overflow_fails_closed_6206() -> None:
    """Twist adjoint overflow (inf linear part) must fail closed, not 200/null."""
    response = client.post(
        "/api/calc/rotation-converter/reference-frame",
        json={
            "operation": "twist_frame_conversion",
            "transform": [
                [1.0, 0.0, 0.0, _EXTREME],
                [0.0, 1.0, 0.0, _EXTREME],
                [0.0, 0.0, 1.0, _EXTREME],
                [0.0, 0.0, 0.0, 1.0],
            ],
            "twist": [_EXTREME] * 6,
        },
    )
    assert response.status_code == 422, response.text
    assert "non-finite" in response.text


def test_rotation_nonfinite_outputs_fail_closed_6206(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engine outputs containing inf/nan must fail closed with 422."""

    class _FakeRotation:
        def as_quaternion(self) -> object:
            import numpy as np

            return np.array([float("inf"), 0.0, 0.0, 0.0])

        def as_euler(self, _convention: str) -> object:
            return [0.0, 0.0, 0.0]

        def as_axis_angle(self) -> object:
            import numpy as np

            return (np.array([1.0, 0.0, 0.0]), 0.0)

        def as_rodrigues(self) -> object:
            import numpy as np

            return np.array([0.0, 0.0, 0.0])

        def as_rotation_matrix(self) -> object:
            import numpy as np

            return np.eye(3)

    monkeypatch.setattr(
        "shared.python.calc_backend.routers.rotation_converter."
        "Rotation.from_quaternion",
        staticmethod(lambda _value: _FakeRotation()),
    )

    response = client.post(
        "/api/calc/rotation-converter",
        json={
            "type": "quaternion",
            "value": [1.0, 0.0, 0.0, 0.0],
            "euler_convention": "xyz",
        },
    )
    assert response.status_code == 422, response.text
    assert "non-finite" in response.text


def test_reference_frame_finite_twist_still_succeeds_6206() -> None:
    """Ordinary finite twist conversion is unchanged by the guard."""
    response = client.post(
        "/api/calc/rotation-converter/reference-frame",
        json={
            "operation": "twist_frame_conversion",
            "transform": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            "twist": [0.1, 0.2, 0.3, 1.0, 2.0, 3.0],
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["results"]["output_twist"] == [
        0.1,
        0.2,
        0.3,
        1.0,
        2.0,
        3.0,
    ]
