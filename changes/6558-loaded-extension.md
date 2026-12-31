---
issue: 6558
summary: "Match loaded yoyo turnaround to the first outward root of the squared-length equation in Python and JavaScript."
next_step: "Keep #6558 open pending a launch domain or mechanism for the reversal in #6580."
branch: "astra-tools-labs/6558-loaded-extension"
---

For constant C = 2Ea²/(I + μa²), the no-slip equations give l²(t) = l₀² − 2s l₀a(ω₀ − θ′₀)t + Ct². The first branch stops at inbound clearance if reached, otherwise at outward full extension or the observation horizon. Both engines compare that polynomial exactly against L² and round the horizon length from the squared midpoint of adjacent doubles. The analytic event bounds the existing DOP853 and Dormand–Prince steps. A wrap change that shares the last solver knot with the horizon leaves no resolvable rewind interval. The prior 7 rad/s test horizon is still short of extension by 8.35 × 10⁻¹⁴ s. A separate 1.5 s exact root now tests the shared knot.
