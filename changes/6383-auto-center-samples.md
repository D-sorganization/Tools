---
issue: 6383
summary: "Preserve measured Auto-Center landing offsets in Python and the web lab and keep Python probes in the tilt bracket."
next_step: "Check both Auto-Center test suites on the merge queue."
branch: "astra-tools-labs/6383-landing-parity"
---

The solvers return the accepted landing sample directly. The Python oracle rescales secant weights by a common power of two and refuses non-finite interpolation residuals. No solver tolerances or flight equations changed.

Additional checks for #6574 used exact equality throughout.

- Python recovered all 70 roots in one probe on [-1, 1] for slope × (tilt − root),
  slopes ±2^k with k in {0, 10, 500, 900, 1023}, and quarter-step roots from −0.75 to 0.75.
- All 128 web results matched the nonzero lateral offset of a replay at the accepted tilt.
  Launch speeds were 20, 45, 65 and 85 m/s at 0.22 rad elevation with zero spin,
  azimuth ±2^-k rad for k in {50, 80, 100, 150, 300, 500, 750, 1000},
  targets ±2^-21 m and tilt bracket [0, 0.4] rad.
