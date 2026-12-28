---
issue: 6383
branch: "astra-tools-labs/6383-latch-momentum"
next_step: "Retain the strict approach check when verifying additional impact modes."
summary: "Prevent a perfectly inelastic Plane Tilts latch from triggering a second impact."
---

For unit masses and lengths, incoming rates of −2 and 1 rad/s leave a
locked pair rotating at −4/5 rad/s. Rounding the two updates separately
left a closing speed of 2⁻⁵² rad/s and admitted another collision. The
internal latch now uses one common rate from conserved pivot momentum at
zero restitution. The strict approach test and all other contact laws
are unchanged.

Rounding the mass matrix before calculating momentum also gave a balanced
pair of 0.3 m links a spurious rate of −1.23 × 10⁻¹⁶ rad/s. The kernel now
uses exact ratios of the binary64 masses, lengths, rates and computed
cosine for both momentum diagnostics and the locked rate. Regression
tests distinguish exact rest from a one-ulp perturbation of the distal
rate without introducing a speed threshold.

An independent check used the two Cartesian point velocities of a straight
chain to calculate angular momentum about the pivot. Each mass and length
ranged independently over 1/16, 1/2, 1, 8, 0.3 and 0.7 in SI units. Rate pairs
(−2, 1), (−1, 1), (−2, 3) and (1, 5) were scaled by powers of two with
exponents 0, −48, −530 and −1060. All 20,736 cases matched the rational
reference rounded to binary64 for the locked rate and both momentum
diagnostics. Each case rejected a second impact.

A folded pair with equal masses and half-length distal link has weights
in the ratio 6 to −1. At 1 and 6 rad/s it must lock at rest, even though
both incoming rates are positive. A separate regression checks this case.
Repeating the 20,736 Cartesian checks at a half turn with distal radius
L₁ − L₂ and speed L₁ω₁ − L₂ω₂ gave the same exact agreement and rejected
every repeat contact.
