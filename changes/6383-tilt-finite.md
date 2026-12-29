---
issue: 6383
summary: "Reject incomplete or nonfinite tilt-coupled pendulum inputs and results before returning a trajectory."
next_step: "Check the Plane Tilts engine tests on the merge queue."
branch: "astra-tools-labs/6383-tilt-finite"
---

The web kernel checks all tuple slots, projected gravity, roll acceleration, mechanical energy, RK4 end times and states, and world kinematics. A constant torque of 2 N m on 0.5 kg m² over half a second takes axial angle and rate from (1, 2) to (2.5, 4), with zero planar excitation and final kinetic energy 4 J. No physics, tolerance, renderer or asset changes.
