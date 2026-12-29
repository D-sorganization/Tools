---
issue: 6558
summary: "Conserve the tangent angular rate through Yoyo turnaround and keep DOP853 rewinds away from the zero-length singularity."
next_step: "Verify loaded launch limits separately before certifying the full slider range."
branch: "astra-tools-labs/6558-turnaround-rate"
---

For r = L n + s a Jn and v = -s a omega n + L theta' Jn, the central
attachment preserves r × v = L² theta' + a² omega. Both L and omega
are unchanged, so theta' is copied across the jump, including zero.
Velocity diagnostics use the actual reconstructed state on each side.

In units of L, V and total mass, energy gives
(mu_nd + i_nd) (a omega / V)² + mu_nd (l theta' / V)² = 1.
For l >= 2a, Cauchy-Schwarz bounds |l'| / V by the square root of
1/(mu_nd + i_nd) + 1/(4 mu_nd). The Python rewind limits each trial
to half the current string length at that bound because DOP853 evaluates
the trial before checking hand clearance.

Both kernels passed 336 launches with L = V = 1, equal unit masses,
a = 2^-k for k in {4, 5, 6, 8, 10, 12, 16}, I = 1.5 a², spin ±1/a,
initial length 0.5 or 1, angles 0, 0.75, -1.25 or 2.5 rad mirrored with
spin, and initial tangent rate 0 or ±2^-60 rad/s. Neutral tension stayed
exactly zero. Worst neutral clearance time error was 6.67e-16 s or less.
