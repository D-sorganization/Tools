---
issue: 6558
summary: "Preserve axle spin energy and the SI slack threshold when a squared rate overflows or underflows."
next_step: "Retain the launch-range constraint documented in #6580 pending a specified domain or physical mechanism."
branch: "astra-tools-labs/6558-spin-energy"
---

Both engines now form spin energy from half the product of spin angular momentum and spin rate. With I = μa², aω = ±1 and no orbital rate, each kinetic term contributes μ/2 joules. Tests cover mirrored neutral and loaded motion at radii 2⁻⁵⁵⁰ and 2⁵⁵⁰ metres. The Python threshold compares both acceleration scales as exact ratios before rounding the final force. The dimensionless event and integrator tolerances are unchanged.
