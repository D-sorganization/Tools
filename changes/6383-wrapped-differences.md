---
issue: 6383
summary: "Keep small angular differences in the browser impact map, including one-ulp steps across the half-turn cut. Reject unrepresentable Richardson steps before evaluation."
---

Browser regression digest recomputed from all four impact-map cases. The pinned Python reference, parity tolerances and analytic Jacobian are unchanged.

PR #6593 verifies exact slopes of +1 and -1 at a step of 2^-48 degrees and signed crossings of 2^-45 degrees at the half turn. Across the nominal, grazing, unobserved-face and off-event fixtures, the maximum absolute difference from the Python event-section Jacobian fell from 3.21525e-8 to 4.23279e-9. The grazing case sets both maxima. All 154 scoped tests passed.
