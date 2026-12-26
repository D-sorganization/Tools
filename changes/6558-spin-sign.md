---
issue: 6558
summary: "Preserve the measured axle spin direction when a product of same-sign samples would round to zero."
branch: "astra-tools-labs/6558-spin-sign"
next_step: "Retain the mirrored torque checks and resolve the launch-domain conflict documented in #6580."
---

At a nonzero launch spin of ±2⁻⁵⁵⁰ rad/s, squaring the launch sample
rounds to zero. The Python and browser cores now compare measured signs
directly. A sample at zero or across zero still fails the spin check when
the initial spin is nonzero. The equations, accepted steps, solver
tolerances and controls are unchanged.
