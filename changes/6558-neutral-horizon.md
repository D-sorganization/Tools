---
issue: 6558
summary: "Use closed-interval arrival times for neutral payout and rewind while retaining the DOP853 and browser Dormand-Prince integrators."
next_step: "Keep #6558 open for the launch-domain decision. The remaining loaded trajectories require separate validation."
branch: "astra-tools-labs/6558-neutral-horizon"
---

Zero tangent rate gives zero tension and constant spin. Compute the directional event time in SI units before integrating through the earlier of the event and horizon. Mirrored payout, direct rewind and full-cycle tests cover the representable neighbors of 20 s.
