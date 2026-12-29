---
issue: 6391
summary: "Align Python screw joint velocities and residuals with the browser on uneven time grids."
branch: "astra-tools-labs/6391-joint-stencils"
next_step: "Keep the exact shared stencil fixture in both kernel suites."
---

At times [0, 1, 4] in step units, the sampled unit link follows the
quadratic interpolant (1 − f, f, 0) with f(u) = u(5 − u)/4. Its sampled
z angular velocities are [5/4, 3/4, −3/4] radians per step. Both kernels
check these values and the residual speeds exactly for steps from 2⁻⁵⁵⁰
to 2⁵⁵⁰ seconds. Python now computes adjacent slopes before weighting
them, and measures the residual with a scaled norm. A nonfinite span or
an interpolation weight lost to underflow invalidates the grid.

PR #6595 also checks a translating metre-long link at times [0, 1, 4, 5, 8]
in step units. Before the fix, a 2⁵⁵⁰ s step gave zero velocity at all
five samples instead of 1 m/s. A 2⁻³⁶⁰ s step gave an initial transverse
velocity of −1.63 × 10⁹² m/s for a fixed offset. All five samples now
return exactly [1, 0, 0] m/s with zero angular velocity and a 1 m/s
residual from base translation alone.

Implementation 2885c29fc passed 297 focused Python tests, 91 optimized
Python tests and 140 browser kernel tests. Two additional quadratic
checks passed in both Python modes. No tolerance changed.
