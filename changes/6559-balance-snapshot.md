---
issue: 6559
summary: "Keep the original falling-chain masses and lengths when callers reuse the browser mesh."
next_step: "Retain free fall, U-drop and matched-work whip as shared regression gates."
branch: "astra-tools-labs/6559-balance-snapshot"
---

ChainBalance reads each mesh property once and retains its own arrays. Exact rod tests cover prototype accessors, a 50% stretch and a missing 2 N·s support impulse. The solver and thresholds are unchanged.

Both engines passed the shared fixture with independent timestep halving and mesh doubling. The lowest tapered-to-uniform peak speed ratio was 1.23116853. The largest changes were 0.821491% for the U-drop support impulse and 0.007567% for the speed ratio, both below 1%. Free-fall tension and shape drift were zero. These measurements apply to the canonical RATTLE implementation only.
