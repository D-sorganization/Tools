---
issue: 6383
summary: "Cancel gravity and hub acceleration before projecting loads onto the tilted pendulum plane."
next_step: "Keep the exact free-fall and transverse-load cases in the Phase 1a parity checks."
branch: "astra-tools-labs/6383-hub-acceleration"
---

At 30° side and forward tilt, projecting gravity and hub acceleration separately introduced a fictitious load of ±2⁻⁵⁰ m/s² during free fall. Subtracting in world coordinates retains small transverse accelerations and leaves an unforced pendulum at rest. The solver projects the terms separately only if their vertical difference overflows, and retries nonfinite projections at one quarter scale to allow cancellation. It rejects any final nonfinite component. The stationary hub path is unchanged.

Both components matched the Python cross-kernel sign gate exactly in 9,295 cases.
Use side tilt kπ/12 for integer k from −5 to 5 with zero yaw and forward tilt.
Independently choose each horizontal hub component from zero and ±2ⁿ for n in
{−900, −100, −54, −10, 0, 4}. Use vertical acceleration −g, either adjacent
binary64 value, zero or +g with g = 9.80665 m/s². Map Python (x, y, z) to app
(x, z, −y) and compare forward and negative down. Pure free fall also gave
zero at all 4,225 combinations of yaw from −180° to 180° and side and forward
tilts from −90° to 90° in 15° increments.
