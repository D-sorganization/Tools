---
issue: 6383
summary: "Use the analytic gravity-only return time when a rounded height would misclassify Plane Tilts contact."
next_step: "Check flight and Auto-Center parity and require independent review of this commit before queueing."
branch: "astra-tools-labs/6383-contact-time"
---

In still air below the aerodynamic cutoff, a launch with speed g times 2^-535 and sine of elevation 1/2 returns after exactly 2^-535 seconds. Reject unresolved positive heights before that time. Refine overshoots at the known root within the existing evaluation budget.

When the analytic root falls between timestamps, the first timestamp at or
after contact is the landing. A compensated evaluation of z(t)/t detects
rounding toward launch even when the rounded product g*t equals twice the
vertical launch speed. Vertical speed at contact is exactly the negative of
its launch value. Across 23,976 horizons checked against rational arithmetic,
5,816 remained airborne, 9,994 landed and 8,166 were unresolved and rejected.

The same compensated evaluation preserves the direction of motion near
the apex. For constant gravity the height divided by elapsed time is
exactly the vertical velocity at the midpoint of that interval.
