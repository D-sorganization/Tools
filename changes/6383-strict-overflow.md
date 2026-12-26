---
issue: 6383
summary: "Keep Plane Tilts axis and impact validation errors consistent under strict NumPy overflow handling."
---

Overflowed reference values raise not_finite. Opposite finite extremes raise mismatch even when the caller requests floating-point exceptions. The tolerance and valid calculations are unchanged.

PR #6591 reproduced four raw FloatingPointError exceptions on the previous implementation. The two calculation cases overflowed in axis-tip addition and matrix multiplication. The two verification cases compared opposing finite values of magnitude 1e308 under the maximum permitted relative tolerance. All 522 Plane Tilts tests passed in normal and optimized Python with RuntimeWarning promoted to an error at implementation commit d3911d7dc.
