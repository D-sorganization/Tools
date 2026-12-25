---
issue: 6383
summary: "Preserve Plane Tilts ball-plane distances and frame directions when the raw norm exceeds float64, and reject invalid rotation matrices."
next_step: "Verify the pinned map and exact geometry cases on the reviewed commit."
branch: "astra-tools-labs/6383-impact-frame"
---

For a plane through the origin with normal [1.2e308, 1.6e308, 0],
the face centres [3, 4, 0] and [-3, -4, 0] have signed distances of
+5 m and -5 m. The web kernel previously returned zero for both.
The normalized direction [0.6, 0.8, 0] now gives the same complete
event map. Nonfinite rotation errors fail the proper-rotation check.

All 115 focused web tests and 494 Python Plane Tilts tests passed.
The original fixture hash, output digest and physical cutoffs remain
unchanged.

PR #6521 resolves the inventory index conflict with #6519. On the
combined tree at abf048a11, 231 Vitest cases across 20 files passed,
including both laboratories, the full outcome map and both pinned
parity checks. The strict inventory check also passed.
