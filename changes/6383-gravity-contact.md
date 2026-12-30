---
issue: 6383
summary: "Use the analytic gravity-only return time when a rounded height would misclassify Plane Tilts contact."
next_step: "Check flight and Auto-Center parity and require independent review of this commit before queueing."
branch: "astra-tools-labs/6383-gravity-contact"
---

In still air below the aerodynamic cutoff, a launch with speed g times 2^-535 and sine of elevation 1/2 returns after exactly 2^-535 seconds. Reject unresolved positive heights before that time. Refine overshoots at the known root within the existing evaluation budget.
