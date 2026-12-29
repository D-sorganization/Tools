---
issue: 6383
summary: "Reject nonzero Plane Tilts link values that round to zero, so an invalid spin cannot silently become a spinless launch."
next_step: "Verify the shared binary64 boundary cases in CI and obtain independent review."
branch: "astra-tools-labs/6383-share-numbers"
---

Python and TypeScript both return SHARE_INVALID_NUMBER and the existing default state on decimal underflow. Exact zero and representable subnormal spin remain valid. Python also rejects overflow and lossy narrowing during encoding.

Cross-runtime replay for #6575 matched all 1,728 URLs on fallback flag, error code
and canonical encoding of the returned state. Of these, 855 were accepted, 592
returned SHARE_INVALID_NUMBER and 281 returned SHARE_OUT_OF_RANGE.

Each of the eight numeric fields was replaced in turn in the default URL, using
both signs, significands {0, 0.0, 1, 2, 2.47, 2.48, 3, 5, 9.90} and exponents
{−999, −400, −325, −324, −323, −310, −308, −10, 0, 3, 308, 999}.
