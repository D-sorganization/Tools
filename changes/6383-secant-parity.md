---
issue: 6383
summary: "Round bracketed Auto-Center probes once in Python and TypeScript so representable landing targets survive cancellation."
next_step: "Retain exact binary64 landing fixtures when changing the flight model."
branch: "astra-tools-labs/6383-secant-parity"
---

For a 65 m/s launch at 0.22 rad elevation, zero azimuth, 260 rad/s spin
and a 0.01 s step, use the bracket ±5 × 2⁻⁴⁵ rad. The measured outer
offsets are ±1446772739221681 × 2⁻⁸⁷ m. Targets at one quarter of either
offset occur at exactly one quarter of the corresponding tilt. Separate
rounding of the secant products moved the first probe one binary64 step
toward zero. Both engines missed the requested tolerance in one probe.

The solver now computes the rational secant of the current binary64
weights and rounds once, ties to even. The flight model, Illinois updates,
tolerances and probe budget are unchanged. For each n from 45 to 995 in
steps of ten, the same experiment with edges ±5 × 2⁻ⁿ rad recovered both
signed quarter tilts. The Python oracle replayed all 192 web landings with
identical tilts, offsets and evaluation counts.
