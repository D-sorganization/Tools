---
issue: 6383
summary: "Keep Plane Tilts axis and impact validation errors consistent under strict NumPy overflow handling."
---

Overflowed reference values raise not_finite. Opposite finite extremes raise mismatch even when the caller requests floating-point exceptions. The tolerance and valid calculations are unchanged.
