---
issue: 6383
summary: "Preserve nonzero plane rotations and reject missing coordinates and axis tips that overflow."
next_step: "Retain the Python quarter-turn and small-yaw reference cases when revising the rotation helper."
branch: "astra-tools-labs/6383-guide-rotation"
---

The shared Rodrigues helper now uses identity only at zero angle. The manual inspection window uses integer step indices to avoid spurious rotation at its midpoint. Plane guide tips and traces must have three finite coordinates. No visual asset or UI changes.

PR #6573 also checks exact cancellation at quarter side tilts. In Python,
round the products before summing each matrix entry so equal opposing
terms cancel independent of the BLAS implementation. The Python verifier
accepted all 686 web frames for yaw, side and forward in the Cartesian
product of {−90, −30, −1e−11, 0, 1e−11, 30, 90} degrees, with origin
(1, 2, 3) m and lengths 1 and 1e13 m. Before the change four tips failed.
