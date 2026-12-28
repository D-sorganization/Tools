---
issue: 6383
summary: "Check Plane Tilts mass conditioning in absolute link angles before each TypeScript acceleration solve."
next_step: "Keep the absolute-link diagnostics aligned with pendulum_invariant_gate.py when changing the relative wrist equations."
branch: "astra-tools-labs/6383-mass-conditioning"
---

The Python reference requires determinant above 1e-12 kg² m⁴ and condition number at most 1e8. The browser now enforces both limits at all four RK4 stages. The existing relative-coordinate equations and axial roll remain unchanged.

For a reference sweep, put point masses at the tips of two unit links. Use every even power of two from 2⁻³² through 2³² for the first mass and 2⁻²² through 2²² for the second, plus 10⁻⁶ kg in each set. At relative wrist angles 0, 2⁻²⁰, 2⁻¹², 1/16, π/2 and π radians, compare Python diagnose_mass_matrix with TypeScript tiltCoupledDerivatives at rest under zero gravity and torque. Set pivot inertias equal to the respective masses in SI units. Both kernels accepted 3,573 cases and rejected 1,323. Every accepted case had zero acceleration.
