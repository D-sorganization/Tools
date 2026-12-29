---
issue: 6559
summary: "Reject unrepresentable RATTLE conservation scales and nonfinite Python trajectory measurements while preserving exact rest."
next_step: "Check the remaining benchmark and browser parity requirements before closing #6559."
branch: "astra-tools-labs/6559-conservation-scales"
---

With two unit masses at uniform speed 2⁻⁶⁰⁰ m/s, the launch energy is
2⁻¹²⁰⁰ J, strictly positive but below binary64 range. This cannot use the
zero-energy convention for rest. Check that the three residual scales
are finite and positive for nonzero characteristic speed. Reject any
nonfinite sampled result, including reductions that evade NumPy traps.
When finite coordinates at ±2¹⁰²³ m yield an unrepresentable separation,
mesh validation must raise FallingChainError under both NumPy modes.

For a horizontal unit link with unit masses at zero gravity, advance
one 1/128 s step at uniform transverse speed ±2ᵏ m/s. In the sweep from
k = −600 through 550, all 2,098 cases with −537 ≤ k ≤ 511 preserved
the expected displacement, speed scale, kinetic energy of 2²ᵏ J and
three zero residuals exactly. The other 204 cases were refused.
