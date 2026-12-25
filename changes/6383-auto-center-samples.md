---
issue: 6383
summary: "Preserve measured Auto-Center landing offsets in Python and the web lab and keep Python probes in the tilt bracket."
next_step: "Check both Auto-Center test suites on the merge queue."
branch: "astra-tools-labs/6383-auto-center-samples"
---

The solvers return the accepted landing sample directly. The Python oracle rescales secant weights by a common power of two and refuses non-finite interpolation residuals. No solver tolerances or flight equations changed.
