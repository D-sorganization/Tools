---
issue: 6383
summary: "Preserve gravitational potential near hanging equilibrium in both Plane Tilts energy diagnostics so the conservation audit detects lost energy."
---

The conservation gate and impact diagnostic now evaluate the exact half-angle
identity for each link. The previous subtraction rounded away the entire
potential of a unit two-link pendulum released at 2⁻²⁷ rad on the first link.
With gravity set to 8 m/s² that lost 2⁻⁵¹ J, enough to hide a drift violation.
The reference tests also cover a pair of contributions whose sum rounds to the
smallest positive binary64 energy. No force law, stepper or drift limit changed.

For 2,048 stationary states, the two kernels agreed with the unique binary64
rounding between rational lower and upper bounds for each potential. The sweep
used angles (x, 0), (0, −x), (−x, x) and (x, −x/2) for x = 2⁻²⁷ through 2⁻⁵³⁸.
The bounds on each rise were x²/2 − x⁴/24 and x²/2 at the corresponding angle.

A separate midpoint case uses both angles at 2⁻⁵³⁹ rad and gravity of
16 m/s². The quadratic term is 1.5 times the least positive binary64 value.
The true energy lies just below that midpoint, so rounding the quadratic term
alone doubles the answer. For subnormal weighted rises, both diagnostics
now refine rational bounds until they round to the same value. An unresolved
interval raises an error.
