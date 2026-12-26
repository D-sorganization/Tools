---
issue: 6558
summary: "Resolve energy drift between accepted browser integration steps in the Astronaut Yoyo lab."
next_step: "Resolve the admissible loaded launch range described in #6580 before certifying clearance."
branch: "astra-tools-labs/6558-browser-dense-output"
---

For each sampled loaded step, compute a Dormand-Prince midpoint and interpolate each half with cubic Hermite output. Preserve the accepted endpoint, its derivative and all event solves. The sweep used the 4,140 launches in the #6585 change fragment and 121 samples per branch. All turnaround records, termination reasons and clearance times were identical before and after. Maximum relative energy error fell from 1.108e-9 to 6.704e-11.
