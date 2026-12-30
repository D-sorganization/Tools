---
issue: 6558
summary: "Warn when an axle launched without spin picks up rotation and then reverses in flight."
next_step: "Resolve the admissible launch range identified in PR #6580."
branch: "astra-tools-labs/6558-spin-verdict"
---

The verdict now compares adjacent spin signs in both engines. Launch from zero is allowed. The solver, event times and conservation residuals are unchanged.

For the symmetric 1 kg fixture in PR #6659, the launch energy is
μ l₀² θ′₀² / 2, so V = l₀ |θ′₀| / 2. I checked both wrap sides, with
θ′₀ matching the wrap sign and magnitudes 0.25, 0.5, 1, 2 and 4 rad/s.
Each case used 2, 3, 17 and 121 samples per branch. Both engines found
spin-up alone at t |θ′₀| = 4 and a reversal by t |θ′₀| = 6. Across all
80 runs the largest turnaround time difference was below 6.68e-13 L/V.

A successful conservation check cannot certify the spin direction. At
l₀ = 0.5 m and θ′₀ = −0.5 rad/s with zero launch spin and the other page
defaults, the axle reverses despite conserved momentum and energy.
