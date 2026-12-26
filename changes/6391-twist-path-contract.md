---
issue: 6391
summary: "Validate screw paths against the Python axis geometry contract and match the tracer cutoff at adjacent radii."
next_step: "Check the shared tracer fixture when changing either kernel."
branch: "astra-tools-labs/6391-path-geometry"
---

The web classifier, frozen replay and explainer reject inconsistent geometry. Fixture cases preserve the measured ratio on both sides of the existing cutoff.

PR #6569 reproduced 24 test failures on 80dce97ae. At 0fef6d941,
153 web tests, 236 Python tests and 34 optimized Python tests passed.

For an independent parity check, draw 500 distances in metres with Python
Random(6391), using ldexp(rng.uniform(1, 2), rng.randrange(-1000, 29)).
Use angular velocity (0, 0, 1) rad/s and COM velocity (d, 0, -0.5) m/s.
For each d, check d times each of 1e-9, 1 - 1e-9 and 1 + 1e-9, plus
the immediate binary64 neighbors of each product toward zero and infinity.
The Python and TypeScript kernels agreed exactly on all 4,500 curve names,
radial ratios and frozen positions at zero swept angle.
