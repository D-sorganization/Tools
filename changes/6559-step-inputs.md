---
issue: 6559
summary: "Reject browser RATTLE steps that start with inconsistent link lengths or axial velocities before projection can mask the error."
next_step: "Keep Python ChainMesh and browser input checks aligned at the panel drift and tangency limits."
branch: "astra-tools-labs/6559-step-inputs"
---

The browser now checks the input mesh against the existing Python length and velocity constraints. The Newton solve, kick equations and benchmark fixtures are unchanged.
