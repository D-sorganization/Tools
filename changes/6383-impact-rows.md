---
issue: 6383
summary: "Reject nonfinite Plane Tilts impact sensitivities before reporting an available outcome."
next_step: "Run the pinned impact-map suite in CI and obtain independent review."
branch: "astra-tools-labs/6383-impact-rows"
---

The web map now checks both analytic kinematics matrices, speed, fixed-time and event-section Jacobians, and outcome rates. Explicitly unavailable rows retain their NaNs. The Python reference, golden data, digest and tolerances are unchanged.

PR #6537 reproduced six failures at d8afeeed1. At d87a96531, 68 web
impact tests and 124 Python reference tests passed.

A cross-check used an identity club rotation at the origin and a plane
normal of (0, -1, 0). For each speed in {8, 16, 32, 64, 128} m/s along
negative y, set flow[0] to each of {-2, -0.5, 0, 0.5, 2} m/s and
flow[7] to half the speed in m/s². Keep the other constant-twist terms.
With the face visible or unobserved and using either analytic or central
differences, this produced 100 maps. Given the web fixed-time matrices,
Python section_jacobian and NumPy matrix-vector multiplication matched
all 7,200 projected entries and 600 rates exactly, including the NaN masks.
