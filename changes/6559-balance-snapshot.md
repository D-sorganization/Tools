---
issue: 6559
summary: "Keep the original falling-chain masses and lengths when callers reuse the browser mesh."
next_step: "Retain free fall, U-drop and matched-work whip as shared regression gates."
branch: "astra-tools-labs/6559-balance-snapshot"
---

ChainBalance reads each mesh property once and retains its own arrays. Exact rod tests cover prototype accessors, a 50% stretch and a missing 2 N·s support impulse. The solver and thresholds are unchanged.
