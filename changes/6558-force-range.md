---
issue: 6558
summary: "Preserve representable axle tension across mass and radius scales in both engines and reject positive loads that round to zero or overflow."
next_step: "Keep the immediate-clearance cases with both engines. The launch-range conflict documented in PR #6580 remains separate."
branch: "astra-tools-labs/6558-force-range"
---

With unit tangential speed and I = μa², the exact load is μ/(2ℓ). Both engines align the inertia terms before restoring the force exponent. This keeps the smallest positive binary64 load, rejects the tie at half that value and preserves zero for neutral motion.

For each engine, 25,266 immediate-clearance cases matched an independent rational reference, including 7,898 expected rejections. The sweep covered both wrap signs and inertia ratios I/(μa²) of 1, 3 and 7.

Intermediate rounding can still turn a load just above half the smallest subnormal into a tie, or return a finite value for an overflowing load. At the limits Python uses exact fractions and JavaScript uses integer multiples of 2⁻¹⁰⁷⁴ to round the quotient once. For each engine, 8,064 additional checks against rational forces at neighboring inertias gave 2,034 small loads, 1,974 large loads and 4,056 required rejections.
