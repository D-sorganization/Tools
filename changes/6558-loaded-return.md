---
issue: 6558
summary: "Time loaded hand clearance from launch and round the pre-clearance return length in Python and JavaScript."
next_step: "Keep #6558 open pending the launch-domain or mechanism decision documented in #6580."
branch: "astra-tools-labs/6558-loaded-return"
---

Write C = 2Ea²/(I + μa²), b = |l₀ l′₀| and D(z) = b² + C(z² − l₀²). On payout l l′ = b + Ct. At extension the elastic jump changes √D(L) to −√D(L), so during rewind l l′ = b + Ct − 2√D(L). Both solvers compare this expression against −√D(2a) without rounding either root or reusing the rounded extension timestamp. The same comparison at adjacent length midpoints gives the terminal length before clearance. With μ = 1, a = 1/4, I = 7/16, initial length 1, L = 3/2 and mirrored rates (ω, θ′) = ±(1, −2), payout takes 2/3 s and rewind takes 4/3 s. Clearance must occur at exactly 2 s. The old calculation delayed it to the next binary64 time.
