---
issue: 6559
summary: "Reject unresolved Python SHAKE tolerances and test the same power-of-two limits in both engines."
next_step: "Verify launch-array reuse separately against the merged free-flight predictor from #6640."
branch: "astra-tools-labs/6559-resolvable-tolerance"
---

For length d = 2⁻⁵³⁵ m and transverse tip speed d m/s, a step of 1/64 s adds d²/4096 to the squared chord. Python reported zero drift and zero tangency error when both the defect and tolerance rounded to zero. Validate the bounds once per mesh before stepping. Both engines preserve rest at 2⁻⁵¹⁷ and 2⁵¹¹ m and refuse 2⁻⁵¹⁸ and 2⁵¹² m. The panel tolerance remains 1e-12 times the squared length.
