---
issue: 6558
summary: "Sample zero-tension yoyo motion at constant speed through extension and hand clearance in Python and JavaScript."
next_step: "Keep #6558 open for the loaded launch range decision and separate conservation checks."
branch: "astra-tools-labs/6558-neutral-samples"
---

At zero tangent rate the tension vanishes, so spin and line speed are
constant. Sample the affine solution in SI units with the physical length
at each reached endpoint. Loaded trajectories still use DOP853 in Python
and Dormand–Prince 5(4) with Hermite output in the browser.

For unit masses, L = 1 m, initial length 0.5 m, radius a = 2⁻⁶⁰ m,
inertia 1.5 a² kg m² and spin ±1/a rad/s, clearance time rounds to
1.5 s. Python previously exhausted its step size and the browser reported
68 times the clearance length. Both now end at exactly 2a.

For the same unit line speed, check both signs, radii 2⁻ᵏ for k = 3…80,
angles 0, 0.75 and −1.5 rad, and hand masses 1 and 3 kg.
With nine samples per branch, both engines preserved spin, zero tension,
the turnaround and clearance endpoints, and the conservation verdict in
all 936 cases each. For k ≤ 48 every sampled length and time also matched
the rational solution exactly.
