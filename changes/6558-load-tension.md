---
issue: 6558
summary: "Preserve finite axle tension when the reciprocal mass or squared radius exceeds binary64 range in Python and JavaScript."
next_step: "Keep the exact clearance fixtures with both engines. The unresolved launch-domain constraint in #6580 remains separate."
branch: "astra-tools-labs/6558-load-tension"
---

At unit tangential speed with I = μa² the load is μ/(2l). Both engines now combine scaled inertia terms before restoring the force exponent. They reject an unrepresentable positive load and retain zero tension for neutral motion. Both matched 11,256 rational reference cases each at immediate clearance.
