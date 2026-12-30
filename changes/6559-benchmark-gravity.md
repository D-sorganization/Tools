---
issue: 6559
summary: "Apply the Python gravity limit to browser free-fall and supported U-drop benchmarks."
next_step: "Retain the gravity boundary when updating the shared benchmark fixtures."
branch: "astra-tools-labs/6559-benchmark-gravity"
---

The benchmark limit is inclusive at 1,000 m/s². The zero-gravity whip and single-step API are unchanged.

Both engines agreed on 34 free-fall and U-drop runs covering 17 consecutive
binary64 values centered on the limit. They accepted nine values and rejected
eight for each benchmark. The largest relative difference between accepted
support impulse vectors was below 3.09e-15.

With the shared baseline, half timestep and doubled mesh, the largest relative
change in U-drop impulse was 0.8215%. The measured whip amplification stayed
above 1.23116 in both engines. No convergence thresholds changed.
