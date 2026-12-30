---
issue: 6558
summary: "Preserve the Python yo-yo momentum residual and turnaround displacement across mass and length scales."
next_step: "Keep full launch-range clearance under review as documented in PR #6580."
branch: "astra-tools-labs/6558-conservation-norms"
---

Python uses scaled Euclidean norms for both diagnostics. The browser already uses Math.hypot. The solver, event times and conservation limits are unchanged.
