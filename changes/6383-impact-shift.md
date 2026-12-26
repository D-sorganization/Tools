---
issue: 6383
summary: "Keep resolved Plane Tilts impacts with subnormal gradients and reject unrepresentable event time shifts in Python."
next_step: "Keep the Python and web event-section cases in the parity suite."
branch: "astra-tools-labs/6383-impact-shift"
---

The Python impact oracle now divides the absolute floor by the larger scale
first. A crossing at 2^-39 passes, while 2^-40 stays below the 1e-12 floor.
A finite section projection remains available when the physical time shift
would overflow. Requesting that shift raises EventSectionError (not_finite).

The Python and web kernels agreed exactly on 1,120 cases. For n = 984
through 1023, k in {-41, -40, -39, -38, -10, -1, 0}, and both signs,
use a = 2^(k-n), b = ±2^n. Compare g = [a, 0] and f = [b, -b], then
swap a and b. There were 624 finite shifts, 320 rejected crossings and
176 unrepresentable shifts. Both golden pins remain unchanged.
