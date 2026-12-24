---
issue: 6391
summary: "Preserve signed Screw Axis Lab velocity projections when a finite direction or its square exceeds the norm calculation range."
next_step: "Check shared projection fixtures in Python and Vitest on the reviewed head."
branch: "astra-tools-labs/6391-projection-parity"
---

For angular velocity [0, 0, 1] rad/s and reference velocity [1, 0, -1] m/s,
the shared 3-4-5 direction gives 0.6 m/s orbital and 0.8 m/s axial,
or 1.4 m/s total. Both kernels previously lost that direction when
computing its norm. Both now reject nonfinite projections. The existing
motion cutoff and original golden fixture are unchanged.
