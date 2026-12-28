---
issue: 6383
summary: "Reject Plane Tilts Auto-Center records that miss the requested target or report impossible probe counts."
next_step: "Check the Python oracle against future browser landing fixtures."
branch: "astra-tools-labs/6383-landing-contract"
---

The verifier checks both reported and recomputed residuals at the requested tolerance. It validates endpoint and iteration bounds without replaying the probe sequence. Solver tolerances and flight physics are unchanged.

For targets of ±64 m with 2⁻³⁰ m residual tolerance, a 2⁻²⁹ m discrepancy
fits the default relative comparison but misses the target. Endpoint roots
at exactly the tolerance still pass. NumPy durations express time, so their
integer tick counts cannot stand for distances, angles or iteration counts.

For a second check, run the TypeScript flight model at 65 m/s, launch
angle 0.22 rad, azimuth zero and spin 260 rad/s. Use brackets bounded by
zero and ±2ⁿ rad for n from −550 through −1000 in steps of −10. Set the
target to the measured midpoint landing and the tolerance to 2⁻¹⁰⁷⁴ m.
Require actual ground contact at each sampled tilt. Feed those measurements
to the Python oracle. Both solvers agreed exactly on all 92 one-probe
results, and the verifier rejected all 92 substitutions of zero for the
reported landing.
