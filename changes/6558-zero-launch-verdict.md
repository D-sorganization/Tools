---
issue: 6558
summary: "Warn when an axle launched without spin picks up rotation and then reverses in flight."
next_step: "Resolve the admissible launch range identified in PR #6580."
branch: "astra-tools-labs/6558-spin-verdict"
---

The verdict now compares adjacent spin signs in both engines. Launch from zero is allowed. The solver, event times and conservation residuals are unchanged.
