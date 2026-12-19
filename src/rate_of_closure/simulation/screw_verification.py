"""Recomputed-verdict verifier for claimed screw-motion records (#6391).

Kept separate from ``screw_analysis`` so the reference module stays within
the 500-line file-size budget; it reuses that module's validation helpers.
"""

from __future__ import annotations

import numpy as np

from rate_of_closure.simulation.screw_analysis import (
    ScrewMotion,
    _as_float_array,
    _finite_real,
    analyze_twist,
    require,
)

__all__ = ["VERIFY_ABS_TOL", "VERIFY_REL_TOL", "verify_screw_motion"]

#: Default relative tolerance when recomputing a claimed motion.
VERIFY_REL_TOL = 1e-9
#: Default absolute tolerance when recomputing a claimed motion.
VERIFY_ABS_TOL = 1e-12


def verify_screw_motion(
    twist: np.ndarray,
    reference_point_m: np.ndarray,
    claimed: ScrewMotion,
    *,
    rel_tol: float = VERIFY_REL_TOL,
    abs_tol: float = VERIFY_ABS_TOL,
) -> ScrewMotion:
    """Recompute a claimed screw record from its raw twist and compare.

    Returns the recomputed motion when every field of ``claimed`` matches
    within the relative/absolute tolerances; raises
    :class:`PreconditionError` on any mismatch, so a forged or stale record
    (tampered pitch, wrong kind, NaN field) cannot pass as genuine.
    """
    relative = _finite_real(rel_tol, "rel_tol")
    require(relative >= 0.0, "rel_tol must be >= 0", rel_tol)
    absolute = _finite_real(abs_tol, "abs_tol")
    require(absolute >= 0.0, "abs_tol must be >= 0", abs_tol)
    require(isinstance(claimed, ScrewMotion), "claimed must be a ScrewMotion")
    expected = analyze_twist(twist, reference_point_m)
    require(
        claimed.kind is expected.kind,
        "claimed kind does not match recomputed kind",
        (claimed.kind, expected.kind),
    )

    def close_vector(name: str, actual: object, want: np.ndarray) -> None:
        got = _as_float_array(actual, name)
        require(got.shape == (3,), f"claimed {name} must have shape (3,)", got.shape)
        require(
            bool(np.allclose(got, want, rtol=relative, atol=absolute, equal_nan=False)),
            f"claimed {name} does not match recomputed value",
            got,
        )

    def close_scalar(name: str, actual: object, want: float) -> None:
        got = _finite_real(actual, f"claimed {name}")
        # Match close_vector's np.allclose semantics (tolerance scaled by
        # |want|, not max(|got|, |want|)) so a forged nonzero scalar cannot
        # satisfy the check against a zero recomputed value at rel_tol >= 1.
        require(
            abs(got - want) <= absolute + relative * abs(want),
            f"claimed {name} does not match recomputed value",
            got,
        )

    def close_optional_vector(
        name: str, actual: object, want: np.ndarray | None
    ) -> None:
        if want is None:
            require(actual is None, f"claimed {name} must be None", actual)
        else:
            require(actual is not None, f"claimed {name} must not be None")
            close_vector(name, actual, want)

    def close_optional_scalar(name: str, actual: object, want: float | None) -> None:
        if want is None:
            require(actual is None, f"claimed {name} must be None", actual)
        else:
            require(actual is not None, f"claimed {name} must not be None")
            close_scalar(name, actual, want)

    close_vector(
        "reference_point_m", claimed.reference_point_m, expected.reference_point_m
    )
    close_vector(
        "reference_velocity_m_s",
        claimed.reference_velocity_m_s,
        expected.reference_velocity_m_s,
    )
    close_vector(
        "angular_velocity_rad_s",
        claimed.angular_velocity_rad_s,
        expected.angular_velocity_rad_s,
    )
    close_vector("axis_direction", claimed.axis_direction, expected.axis_direction)
    close_optional_vector("axis_point_m", claimed.axis_point_m, expected.axis_point_m)
    close_optional_scalar("pitch_m_rad", claimed.pitch_m_rad, expected.pitch_m_rad)
    close_scalar(
        "angular_rate_rad_s", claimed.angular_rate_rad_s, expected.angular_rate_rad_s
    )
    close_scalar("axial_speed_m_s", claimed.axial_speed_m_s, expected.axial_speed_m_s)
    close_optional_scalar("radius_m", claimed.radius_m, expected.radius_m)
    close_vector(
        "orbital_velocity_m_s",
        claimed.orbital_velocity_m_s,
        expected.orbital_velocity_m_s,
    )
    close_vector(
        "axial_velocity_m_s", claimed.axial_velocity_m_s, expected.axial_velocity_m_s
    )
    close_scalar(
        "reconstruction_residual_m_s",
        claimed.reconstruction_residual_m_s,
        expected.reconstruction_residual_m_s,
    )
    return expected
