---
issue: 6383
summary: "Prevent a perfectly inelastic Plane Tilts latch from triggering a second impact."
---

For unit masses and lengths, incoming rates of −2 and 1 rad/s leave a
locked pair rotating at −4/5 rad/s. Rounding the two updates separately
left a closing speed of 2⁻⁵² rad/s and admitted another collision. The
internal latch now uses one common rate from conserved pivot momentum at
zero restitution. The strict approach test and all other contact laws
are unchanged.

An independent check used the two Cartesian point velocities of a straight
chain to calculate angular momentum about the pivot. Each mass and length
ranged independently over 1/16, 1/2, 1 and 8 in SI units. Rate pairs
(−2, 1), (−1, 1), (−2, 3) and (1, 5) were scaled by powers of two with
exponents 0, −48, −530 and −1060. All 4,096 cases matched the rational
reference rounded to binary64 and rejected a second impact.
