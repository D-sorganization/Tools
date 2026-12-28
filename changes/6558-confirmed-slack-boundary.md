---
issue: 6558
summary: "Require finite strict compression evidence and a resolvable zero-tension boundary before reporting Yo-Yo slack. End the sampled trajectory at that boundary."
next_step: "Verify independent review and CI. Keep the launch-domain decision separate. The finite scan cannot exclude dips between samples."
branch: "astra-tools-labs/6558-confirmed-slack-boundary"
---

For k = 1 through 256, gain = 2^p for p in {−8, −2, 0, 4}, test gain × (k − 257t) and its negative part on [0, 1] with threshold gain/2. All 2,048 detected times were within 1.812e-12 s of k/257 at tolerance 2^-38 s. Controlled event tests cover the solver interface because the ideal taut model has nonnegative tension.
