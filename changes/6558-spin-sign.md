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

PR #6596 validation at 05dc37fdb covered both spin signs and wrap sides
at twelve binary launch exponents from −40 to −950. Over 1/64 s, all
48 launches per engine retained positive tension, had no attachment
jump and passed conservation. The sign of the applied torque is −s.
Replaying the old product test on these samples produced 28 false
crossings across the two engines. The sign comparison gave the expected
verdict in all 96 runs. The full 172-test lab suite passed in normal
and optimized Python.
