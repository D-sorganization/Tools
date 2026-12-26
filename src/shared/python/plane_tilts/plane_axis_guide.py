"""Plane axis guide oracle for the Plane Tilts Lab (#6383).

The web lab (``planeTiltsLab.ts``, ``buildPlaneAxisGuide``) draws the orthonormal
plane frame that the three tilts define. This module is the independent pure-Python
statement of that frame, built from the elementary rotation matrices rather than the
web code's Rodrigues helper, so the two can be compared.

App frame: x = target, y = up, z = right (right-handed, so ``target x up = right``).
The frame is yaw about up, then side tilt about target, then forward tilt about right::

    R = Ry(yaw) @ Rx(side) @ Rz(forward)

The right-hand factor acts first, and the axes are the columns of ``R``. Every guard is
an explicit ``if ...: raise`` so ``python -O`` keeps them. The module is pure: no I/O,
RNG or clocks, and it never mutates its inputs.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "AXIS_NAMES",
    "PlaneAxis",
    "PlaneAxisError",
    "PlaneAxisGuide",
    "plane_axis_guide",
    "plane_rotation",
    "verify_plane_axis_guide",
]

#: names of the frame columns, in column order (app frame x, y, z)
AXIS_NAMES: tuple[str, str, str] = ("target", "up", "right")


class PlaneAxisError(ValueError):
    """A precondition failed; ``code`` names the violated contract."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class PlaneAxis:
    """One frame axis: unit direction and tip ``origin + length * direction``."""

    name: str
    direction: NDArray[np.float64]
    tip: NDArray[np.float64]


@dataclass(frozen=True)
class PlaneAxisGuide:
    """The three plane axes drawn from ``origin`` with a common ``length_m``."""

    origin: NDArray[np.float64]
    length_m: float
    axes: tuple[PlaneAxis, PlaneAxis, PlaneAxis]


def _finite_real(value: Any, name: str) -> float:
    """Return ``value`` as a finite float; reject bools, non-numbers, NaN and inf."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise PlaneAxisError(
            "type", f"{name} must be a real number, got {type(value).__name__}"
        )
    try:
        number = float(value)
    except OverflowError as exc:
        raise PlaneAxisError(
            "not_finite", f"{name} must be finite, got {value!r}"
        ) from exc
    if not math.isfinite(number):
        raise PlaneAxisError("not_finite", f"{name} must be finite, got {value!r}")
    return number


def _point(value: Any, name: str) -> NDArray[np.float64]:
    """Return a read-only float64 copy of a 3-vector of finite reals."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
        raise PlaneAxisError("type", f"{name} must be a sequence of three numbers")
    if isinstance(value, np.ndarray) and value.ndim != 1:
        raise PlaneAxisError(
            "shape", f"{name} must be a 1-D vector of three components"
        )
    if len(value) != 3:
        raise PlaneAxisError(
            "shape", f"{name} must have three components, got {len(value)}"
        )
    out = np.array([_finite_real(v, f"{name}[{i}]") for i, v in enumerate(value)])
    out.setflags(write=False)
    return out


def _compose(
    left: NDArray[np.float64], right: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Multiply 3-D frames with separately rounded products for exact cancellation."""
    # A fused multiply-add can leave a residual when only one of two equal
    # products was rounded. Scaling that residual moves an otherwise fixed tip.
    products = left[:, :, None] * right[None, :, :]
    return np.asarray(np.sum(products, axis=1), dtype=np.float64)


def plane_rotation(
    yaw_deg: float, side_tilt_deg: float, forward_tilt_deg: float
) -> NDArray[np.float64]:
    """Return ``R = Ry(yaw) Rx(side) Rz(forward)``; the plane axes are its columns."""
    yaw = math.radians(_finite_real(yaw_deg, "yaw_deg"))
    side = math.radians(_finite_real(side_tilt_deg, "side_tilt_deg"))
    forward = math.radians(_finite_real(forward_tilt_deg, "forward_tilt_deg"))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cx, sx = math.cos(side), math.sin(side)
    cz, sz = math.cos(forward), math.sin(forward)
    about_up = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    about_target = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    about_right = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return _compose(about_up, _compose(about_target, about_right))


def plane_axis_guide(
    yaw_deg: float,
    side_tilt_deg: float,
    forward_tilt_deg: float,
    origin: Sequence[float] | NDArray[np.float64],
    length_m: float,
) -> PlaneAxisGuide:
    """Return the three plane axes drawn from ``origin``, each ``length_m`` long.

    ``length_m`` must be finite and positive and has no default: the lab's drawing
    scale is a display choice, not part of the geometry.
    """
    rotation = plane_rotation(yaw_deg, side_tilt_deg, forward_tilt_deg)
    length = _finite_real(length_m, "length_m")
    if length <= 0.0:
        raise PlaneAxisError("range", f"length_m must be positive, got {length_m!r}")
    start = _point(origin, "origin")
    axes = []
    for index, name in enumerate(AXIS_NAMES):
        direction = np.array(rotation[:, index], dtype=np.float64)
        # Let the finite check below classify overflow under any caller policy.
        with np.errstate(over="ignore"):
            tip = start + length * direction
        if not np.all(np.isfinite(tip)):
            raise PlaneAxisError(
                "not_finite", f"{name}.tip overflowed to a non-finite value"
            )
        direction.setflags(write=False)
        tip.setflags(write=False)
        axes.append(PlaneAxis(name, direction, tip))
    return PlaneAxisGuide(start, length, (axes[0], axes[1], axes[2]))


def _checked_rel_tol(value: Any) -> float:
    """Return a relative tolerance in ``(0, 1]``; reject bool/non-finite/other."""
    tol = _finite_real(value, "rel_tol")
    if not 0.0 < tol <= 1.0:
        raise PlaneAxisError("range", f"rel_tol must be in (0, 1], got {value!r}")
    return tol


def _close(got: Any, want: NDArray[np.float64], name: str, tol: float) -> None:
    """Raise ``mismatch`` unless ``got`` is a finite 3-vector close to ``want``."""
    vec = _point(got, name)
    if not np.all(np.isfinite(want)):
        raise PlaneAxisError("not_finite", f"{name} reference is not finite")
    limit = tol * np.maximum(1.0, np.abs(want))
    # An unrepresentable gap between finite points exceeds every finite limit.
    with np.errstate(over="ignore"):
        gap = np.abs(vec - want)
    if np.any(gap > limit):
        raise PlaneAxisError("mismatch", f"{name} disagrees with the recomputed frame")


def verify_plane_axis_guide(
    candidate: PlaneAxisGuide,
    yaw_deg: float,
    side_tilt_deg: float,
    forward_tilt_deg: float,
    origin: Sequence[float] | NDArray[np.float64],
    length_m: float,
    *,
    rel_tol: float = 1e-9,
) -> None:
    """Fail closed unless ``candidate`` matches the recomputed frame.

    Raises:
        PlaneAxisError: ``type``/``range``/``not_finite`` on bad inputs, or
            ``mismatch`` when any axis, tip, origin or length was forged.
    """
    tol = _checked_rel_tol(rel_tol)
    if not isinstance(candidate, PlaneAxisGuide):
        raise PlaneAxisError("type", "candidate must be a PlaneAxisGuide")
    want = plane_axis_guide(yaw_deg, side_tilt_deg, forward_tilt_deg, origin, length_m)
    cand_length = _finite_real(candidate.length_m, "candidate.length_m")
    if cand_length <= 0.0 or abs(cand_length - want.length_m) > tol * max(
        1.0, abs(want.length_m)
    ):
        raise PlaneAxisError("mismatch", "length_m disagrees with the recomputed frame")
    _close(candidate.origin, want.origin, "candidate.origin", tol)
    axes = candidate.axes
    if not isinstance(axes, tuple) or len(axes) != 3:
        raise PlaneAxisError("shape", "candidate.axes must hold three axes")
    for got, ref in zip(axes, want.axes, strict=True):
        if not isinstance(got, PlaneAxis) or got.name != ref.name:
            raise PlaneAxisError("mismatch", f"axis name/order forged at {ref.name!r}")
        _close(got.direction, ref.direction, f"{ref.name}.direction", tol)
        _close(got.tip, ref.tip, f"{ref.name}.tip", tol)
