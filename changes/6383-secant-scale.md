---
issue: 6383
summary: "Rescale both Auto-Center weights together to preserve small spin-axis corrections and require exactly two bracket endpoints in the web solver."
---

The validation sweep used the web flight model at 65 m/s, 0.22 rad elevation,
zero azimuth and 260 rad/s spin. Each bracket ran between zero and a signed
power of two in radians. The exponents ran from −550 through −1000 in steps
of ten. Both signs gave 92 cases in total. Each midpoint landed at exactly
half the signed outer displacement even though multiplying the endpoint tilt
by that midpoint displacement rounded to zero.

With a single interior evaluation and the smallest positive binary64 tolerance,
the web solver recovered all 92 midpoints exactly. The optimized Python oracle
used only the three measured landing samples per case and returned identical
tilts, lateral offsets and iteration counts. No flight coefficients changed.
