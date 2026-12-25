---
issue: 6391
summary: "Preserve Screw Axis Lab motion and tracer classifications when a small relative tolerance rounds away before the length or spin scale is applied."
next_step: "Verify both kernels on the shared cutoff fixtures in CI and obtain independent review."
branch: "astra-tools-labs/6391-com-thresholds"
---

The Python and TypeScript kernels now apply the same boundary rules. The shared fixtures include exact equality, subnormal products and physical scales that overflow before the relative factor is applied. Default tolerances are unchanged.

PR #6536 reproduced five Python and eight web failures at df2b6a8c6.
At b68b30495, 236 Python tests and 102 web model tests passed. The eight
shared fixture cases check exact cutoffs against rational arithmetic.

An additional Python sweep checked powers of two with exponents
{-1074, -1073, -1050, -1022, -800, -512, -200, -10, -1, 0, 1, 10, 200,
512, 800, 1023}. Use the negative exponents for relative tolerance,
the full set independently for length, speed and spin, and 2^-1074 for
both absolute floors. Adding the exponents for the linear cutoff and
subtracting the length exponent for the angular cutoff gives a reference
without intermediate products. All 34,336 finite pairs matched exactly.
The kernel rejected the other 2,528 pairs because a cutoff overflowed.
