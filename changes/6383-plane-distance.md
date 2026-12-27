---
issue: 6383
summary: "Preserve signed ball-plane gaps across changes of origin and reject overflow before impact classification."
branch: "astra-tools-labs/6383-plane-distance"
---

The Phase 2a impact map measures the gap from the club origin, rotated face
offset and plane point using the stored unit normal. It rounds once after
projection. It rejects a nonfinite result before classifying contact. The
one-micrometre threshold, gradient, fixture and UI are unchanged.

With the club origin and plane point both at x = 2 m, the earlier sum
rejected a face offset of exactly 1e-6 m. At x = 1 m it accepted the next
binary64 offset above that limit. The tests also cover opposing terms on
an oblique plane, ties to even, subnormal projections and overflow.

A Python Fraction check used the browser's stored normals and identity
rotations. For each of 512 trials it checked both signs of the limit and
its two neighbours at a shared random origin, a tangential displacement,
a lever cancelling the origin, independent vectors and opposing maximum
positions. All 5,120 distances matched after rounding to binary64, including
334 overflow rejections.
