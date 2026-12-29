---
issue: 6558
summary: "Reject full-extension launches with equal nonzero spin and tangent rates before either yoyo solver can invent a wrap flip."
next_step: "Keep the loaded launch range open for the admissibility decision documented in #6580."
branch: "astra-tools-labs/6558-tangent-limit"
---

At l = L and ω = θ′ ≠ 0, the no-slip law gives l′ = 0. The radial
velocity l l′ / √(l² + a²) is therefore zero. The central attachment
requires a strictly outward velocity. Differentiating the no-slip law
and substituting the smooth equations gives l″ = a²(T/I + θ′²/l) > 0
on either wrap side. A free step would immediately leave the allowed
interval. The current model supplies no sustained stop force.

Both engines compare the supplied SI rates before scaling. Exact rest
at the limit and equal rates below it remain valid. With l = L = 1 m
and both rates 1 rad/s, the browser previously reported a successful
wrap flip at 0 s. Python could report an outward velocity of 2⁻⁵⁴ m/s
after rotating the same launch by 1 rad.

PR #6600 checked 320 launch configurations against both input validators.
For L in {0.4, 0.5, 0.8, 1} m, θ′ = ±1 rad/s, both wrap sides and
angles in {0, 1, −1, 2.5} rad, the rejected case was l = L, ω = θ′.
Each validator admitted the four controls for each launch, comprising
the two adjacent floating-point spin values, the next smaller string
length and exact rest. These are input checks, separate from integration
or certification of the loaded return.

The 185 yoyo tests passed normally and under optimized Python. Headless
Chrome receipts under docs/development/receipts/6558-tangent-limit show
the same launch at 1280 × 844 and 390 × 844 before and after validation.
