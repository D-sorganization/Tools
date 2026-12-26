---
issue: 6558
summary: "Bound the DOP853 startup probe and resolve fast rotation in sampled axle rewinds without changing integration or conservation tolerances."
next_step: "Resolve the inadmissible loaded launch range documented in #6580 before certifying the full slider range."
branch: "astra-tools-labs/6558-inbound-integration"
---

Verified positive trial lengths in 360 short-string launches and all three conservation bounds in 4,140 loaded slider settings.

For nondimensional speed and length, energy bounds the angular rate by
1/(l sqrt(mu_nd)) and the payout speed by sqrt(1 + 1/4)/sqrt(mu_nd)
above hand clearance. An initial step no larger than 0.2 l sqrt(mu_nd)
therefore uses at most 0.2 rad at the initial rate and under one quarter
of the current length at the speed bound. Supplying it explicitly avoids
the separate unbounded Euler probe in SciPy's initial-step selection.
Retain any shorter excursion guard and the horizon. On subsequent steps
also cap the current-rate angular advance at 0.2 rad to resolve the dense
output. This is a numerical step cap, not a bound on the physical angle.

Loaded sweep with the page masses and drift, 121 samples per branch and
20 s horizon, excluding invalid lengths. Cartesian product of l0 in
{0.1, 0.12, 0.25, 0.5, 1}, L in {0.4, 1.2, 1.6}, a in {0.01, 0.03, 0.05, 0.1},
I in {0.00005, 0.0002, 0.001}, spin in {1, 5, 10, 25, 40}, and rate in
{±0.3, ±0.5, ±1}. Two energy violations before, none after. Maximum
relative error fell from 2.0971e-9 to 6.1862e-10. On the two regression
launches the rewind derivative counts changed from 418 and 419 to 508
and 406. Outbound counts stayed at 107 for both.
