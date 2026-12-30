---
issue: 6391
summary: "Keep representable screw glyphs finite across large spans and reject overflowing world coordinates in both kernels."
next_step: "Retain the shared scale and translation cases when changing glyph geometry."
branch: "astra-tools-labs/6391-finite-glyph"
---

The 96 helix points are sampled over a dimensionless interval before scaling. Both engines reject an overflowing radius even when the axis coordinates are finite, and validate world coordinates before returning the glyph.
