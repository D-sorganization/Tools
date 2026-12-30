---
issue: 6558
summary: "Preserve the Python yo-yo momentum residual and turnaround displacement across mass and length scales."
next_step: "Keep full launch-range clearance under review as documented in PR #6580."
branch: "astra-tools-labs/6558-jump-metrics"
---

Python uses scaled Euclidean norms for both diagnostics. The browser already uses Math.hypot. The solver, event times and conservation limits are unchanged.

With both masses and inertia multiplied by 2⁻⁶⁰⁰, the two mirrored loaded
rewinds reported zero linear momentum error instead of 8.066554184987156e-17.
At 2⁶⁰⁰ the norm overflowed. The normalized error now matches the unscaled
trajectory exactly, through both sides of the impulse and hand clearance.
