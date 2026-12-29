---
issue: 6646
summary: "Require resolvable axle-winding continuation times in both engines and bound dense sampling to the solved interval."
next_step: "Require CI and independent approval of the exact commit before queueing. Keep #6558 open for the launch-domain decision."
branch: "astra-tools-labs/6646-continuation-clock"
---

Both engines require distinct absolute solver endpoints and positive relative duration for each positive span. Preserve true zero-duration rewinds and clamp event times to the observation horizon.
