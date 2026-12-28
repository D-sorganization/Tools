---
issue: 6391
summary: "Preserve finite translation speeds and unit directions in both screw kernels and reject incomplete twists in the browser."
next_step: "Retain the shared translation cases in Python and TypeScript parity checks."
branch: "astra-tools-labs/6391-translation-parity"
---

A velocity of (3, 0, −4) × 2¹⁰²¹ m/s has speed 5 × 2¹⁰²¹ m/s although its square overflows. Both kernels now use hypot. Direct component division keeps the direction of (0, −49, 0) exactly (0, −1, 0). Missing spin components cannot establish translation, and speeds outside binary64 remain errors.
