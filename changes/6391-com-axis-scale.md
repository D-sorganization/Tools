---
issue: 6391
summary: "Preserve the unit axis, pitch and offset of subnormal COM twists in the Python and TypeScript Screw Axis Lab kernels."
next_step: "Verify the shared subnormal fixture during independent review."
branch: "astra-tools-labs/6391-com-geometry"
---

The two kernels use the same binary scaling before dividing the dot and
cross products by the squared spin. For q = 2⁻¹⁰⁷⁴, ω = (2q, 2q, 0) and
v = (2q, 0, 0), the exact pitch is 1/2 m/rad and the z offset is −1/2 m.
Rounding the norm to 3q first gave a pitch of 1/3. A normal spin can
also lose a subnormal velocity during projection. With the same velocity
and both nonzero spin components equal to 2⁻⁵², the pitch is 2⁻¹⁰²².

The shared fixture uses integer multiples of q. For independent verification,
draw 512 pairs of integer triples per exponent pair from Python Random(6391)
with randint(-19, 19), in component order, spin first. Multiply each triple
by two raised to its exponent. Use these ordered pairs of exponents.
First use equal exponents −1074, −1073, −1060, −1040 and −1030. Then pair
−1026, −1022, −1020, −1000 and −774 with velocity exponent −1074. Next
use (−1074, −774). Finish with spin exponents −700, −513, −512, −511,
−256, −52, −10, 0, 256 and 1000 at velocity exponent −1074.

Use absolute cutoffs q and relative cutoff zero. Skip unresolved spins.
Evaluate both ratios with exact fractions of the binary64 inputs, round
once and canonicalize signed zero. All 10,751 pitches and offset vectors
matched in each kernel. The scale factor cancels from both ratios. Motion
classification and the reported velocities still use the original SI units.
