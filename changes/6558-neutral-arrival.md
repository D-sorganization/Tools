---
issue: 6558
summary: "Keep zero-tension turnaround and clearance outside the observation window until the exact line travel reaches each boundary."
next_step: "Keep the launch-range decision in #6580 open pending an approved domain or mechanism."
branch: "astra-tools-labs/6558-neutral-arrival"
---

For a neutral launch the line moves at constant speed a|ω|. Payout covers L − l₀, direct inbound motion covers l₀ − 2a and a round trip covers 2L − l₀ − 2a. Both engines compare these distances with travel since launch and report the first representable time at or after each crossing. At a = 1/8 m and |ω| = 3 rad/s, 1/8 m takes exactly one third of a second. A rounded-down horizon must still show payout. Loaded dynamics and tolerances are unchanged.
