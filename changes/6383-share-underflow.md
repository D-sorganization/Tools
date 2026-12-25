---
issue: 6383
summary: "Reject nonzero Plane Tilts link values that round to zero, so an invalid spin cannot silently become a spinless launch."
next_step: "Verify the shared binary64 boundary cases in CI and obtain independent review."
branch: "astra-tools-labs/6383-share-underflow"
---

Python and TypeScript both return SHARE_INVALID_NUMBER and the existing default state on decimal underflow. Exact zero and representable subnormal spin remain valid. Python also rejects overflow and lossy narrowing during encoding.
