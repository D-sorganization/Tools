---
issue: 6558
summary: "Detect in-flight spin reversals after a loaded launch from zero axle spin in Python and JavaScript."
next_step: "Leave #6558 open for the launch-domain decision documented in #6580."
branch: "astra-tools-labs/6558-zero-launch-reversal"
---

For fixed wrap side, positive tension gives spin acceleration of sign opposite the wrap. The impulse preserves spin and both endpoints are sampled. Ignore departures from zero, but flag any subsequent arrival at zero or sign change. The integrators and conservation checks are unchanged.
