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
