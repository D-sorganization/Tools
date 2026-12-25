---
issue: 6383
summary: "Reject nonfinite Plane Tilts impact sensitivities before reporting an available outcome."
next_step: "Run the pinned impact-map suite in CI and obtain independent review."
branch: "astra-tools-labs/6383-impact-rows"
---

The web map now checks both analytic kinematics matrices, speed, fixed-time and event-section Jacobians, and outcome rates. Explicitly unavailable rows retain their NaNs. The Python reference, golden data, digest and tolerances are unchanged.
