---
issue: 6558
summary: "Preserve yo-yo tension and angular momentum across finite mass scales in Python and JavaScript."
next_step: "Keep the loaded launch range decision in #6580 separate."
branch: "astra-tools-labs/6558-reduced-mass"
---

Both engines compute reduced mass using the heavier body's fraction of total mass. At inbound clearance with masses 3m and m, radius 1/4 m and inertia 3m/64, the exact fixture gives tension 3m/4 and signed angular momentum ±3m/4. A nonfinite total mass or a reduced mass rounded to zero now stops the run before it can certify conservation.
