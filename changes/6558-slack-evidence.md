---
issue: 6558
summary: "Require finite tension and a resolved zero boundary before reporting slack in the Python axle model."
branch: "astra-tools-labs/6558-slack-evidence"
---

Stop the 256-interval scan on strict compression. Reject invalid tension, a missing preceding zero, an unresolvable time bracket or an unconfirmed solver event. Immediate compression still returns the initial time. The approved dynamics and the launch-range limitation in #6580 are unchanged.

For k from 1 through 256 and gain 2^p with p in {-8, -2, 0, 4}, test gain × (k − 257t) and its negative part min(0, T) on [0, 1] s with threshold gain/2. All 2,048 results were within 1.805e-12 s of k/257 at a requested tolerance of 2^-38 s. The finite scan cannot exclude arbitrary excursions between samples.
