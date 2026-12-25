---
issue: 6383
summary: "Preserve nonzero plane rotations and reject missing coordinates and axis tips that overflow."
next_step: "Retain the Python quarter-turn and small-yaw reference cases when revising the rotation helper."
branch: "astra-tools-labs/6383-axis-guide-parity"
---

The shared Rodrigues helper now uses identity only at zero angle. The manual inspection window uses integer step indices to avoid spurious rotation at its midpoint. Plane guide tips and traces must have three finite coordinates. No visual asset or UI changes.
