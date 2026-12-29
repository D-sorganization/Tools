---
issue: 6647
summary: "Guard browser RATTLE link scales and preserve finite translation when twice the launch energy overflows."
next_step: "Verify CI and independent review of the exact commit before queueing."
branch: "astra-tools-labs/6647-anchor-parity"
---

Browser and Python use all node masses for the speed scale. Shared fixed-anchor cases check both signs at the tangency limit and one float beyond.
