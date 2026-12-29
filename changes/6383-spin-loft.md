---
issue: 6383
summary: "Preserve small spin-loft angles and analytic sensitivities in the Plane Tilts impact map."
next_step: "Require independent head review and green CI before queueing the Phase 2a fix."
branch: "astra-tools-labs/6383-spin-loft-parity"
---

At velocity (32, 2⁻²⁷, 0) m/s against the x normal, the old map returned zero spin loft and a face rotation derivative of −1.334 × 10¹⁴² degrees per radian. The angle is atan(2⁻³²) radians and the derivative is −180/π. Reject exact collinearity and finite-difference probes outside the open hemisphere of the original oriented plane normal. Unobserved faces retain unavailable rows.

The unchanged Python golden has a maximum absolute event-section Jacobian difference of 4.233 × 10⁻⁹ after rounding up. Only spin-loft outputs changed in the browser digest. The screw and impact kernels share the compensated vector products.

For a reproducible planar sweep, use face angles 0° and 45° and velocities (v, v(tan θ ± 2⁻ᵇ), 0), with tan θ exactly 0 or 1, b = 1…52 and v = ±2ᵏ for k in {1, 2, 5, 8, 12, 18, 29, 48, 90, 128, 240, 380, 500}. Compare against the tangent subtraction identity, the signed heading derivative in lateral velocity and the opposite signed face rotation derivative. Maximum relative errors in 5,408 cases were below 1.69 × 10⁻¹⁶, 4.04 × 10⁻¹⁶ and 2.49 × 10⁻¹⁶ respectively.
