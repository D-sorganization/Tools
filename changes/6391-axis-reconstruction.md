---
issue: 6391
summary: "Reconstruct world-frame screw velocity from the reported axis and reject lost lever arms above the existing error limit."
next_step: "Verify Python and web parity in CI and obtain independent review of the exact head."
branch: "astra-tools-labs/6391-axis-reconstruction"
---

Both kernels compute the orbital velocity as ω × (P − q), where q is the reported axis point and P is the reference point. Shared binary64 cases cover an exact metre, a quarter-ulp residual and three inaccurate axes. TypeScript divides directly by squared spin to match Python. The acceptance limit remains 1e-9 m/s.
