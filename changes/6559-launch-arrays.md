---
issue: 6559
summary: "Preserve the falling chain\u2019s launch masses and prescribed lengths when callers reuse browser mesh arrays."
next_step: "Retain the shared free-fall, U-drop and matched-work whip fixtures as regression gates in both engines."
branch: "astra-tools-labs/6559-launch-arrays"
---

ChainBalance snapshots the three mesh arrays once at launch. Two exact rod tests expose a previously hidden 50% stretch and a missing 2 N·s support impulse. No change to the solver or tolerance settings.
