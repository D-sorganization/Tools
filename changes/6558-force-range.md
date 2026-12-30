---
issue: 6558
summary: "Preserve representable axle tension across mass and radius scales in both engines and reject positive loads that round to zero or overflow."
next_step: "Keep the immediate-clearance cases with both engines. The launch-range conflict documented in PR #6580 remains separate."
branch: "astra-tools-labs/6558-force-range"
---

With unit tangential speed and I = μa², the exact load is μ/(2ℓ). Both engines align the inertia terms before restoring the force exponent. This keeps the smallest positive binary64 load, rejects the tie at half that value and preserves zero for neutral motion.

For each engine, 25,266 immediate-clearance cases matched an independent rational reference, including 7,898 expected rejections. The sweep covered both wrap signs and inertia ratios I/(μa²) of 1, 3 and 7.

Intermediate rounding can still turn a load just above half the smallest subnormal into a tie, or return a finite value for an overflowing load. At the limits Python uses exact fractions and JavaScript uses integer multiples of 2⁻¹⁰⁷⁴ to round the quotient once. For each engine, 8,064 additional checks against rational forces at neighboring inertias gave 2,034 small loads, 1,974 large loads and 4,056 required rejections.

Loaded flight also requires I/(M a²) in the solver. Both engines round that ratio once and reject an unrepresentable inertia or spin denominator before stepping. Rescaling length and time together preserved all nine samples of length, spin and tension exactly in three cases per engine, including a subnormal input inertia. A 5,000-case rational comparison matched both engines at the inertia conversion, including 713 unrepresentable results.

At a launch tension of exactly 2 × 2⁻¹⁰⁷⁴ N the dimensional event multiplier rounded to zero, so Python raised an unconfirmed compression error and JavaScript stopped at false slack. Both now divide the event force and its threshold by μV²/L before evaluation. The full loaded interval matches the rescaled trajectory in both engines.
