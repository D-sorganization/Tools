---
issue: 6383
summary: "Resolve descending launch-plane contact for short upward flights in the Plane Tilts tracer and Auto-Center."
next_step: "Verify this head against the flight tests and review the remaining impact sensitivity cases."
branch: "astra-tools-labs/6383-descending-contact"
---

A spinless launch at g/256 m/s with sin(elevation) = 1/2 returns after
1/256 s. A 6 ms integration step previously reported 97.4 ns. For rising
shots, refine the final step using the same acceleration model. Require
resolved positive height and a descending return. Fail closed if the
shared step budget runs out. Keep custom contact surfaces and flat or
descending launches on their existing paths.

Compared with 3,360 analytic flights and 90 spinless trajectories with
quadratic drag integrated using SciPy DOP853, the maximum discrepancies
were 2.23 × 10⁻¹³ s and 2.73 × 10⁻¹² m. Each reference solve required a
positive height sample before the descending event to exclude launch.

For an upward launch below the aerodynamic cutoff in still air, speed
cannot exceed launch speed before return. Evaluate the gravity-only
parabola from launch, factoring both roots to distinguish the exact
return from the preceding representable time. Wind and aerodynamic
shots continue to use the RK4 model.
