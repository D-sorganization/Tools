---
issue: 6732
summary: "Keep the plot-engine matplotlib renderer and its tests off the process-global pyplot backend: build figures through the object-oriented Figure API plus an explicit Agg canvas for export, and drop module-level matplotlib.use calls so CI workers cannot switch backends mid-session and segfault pytest-qt's event pump"
dl_state: "in_review"
next_step: "Merge this Tools PR."
branch: "fix/6732-matplotlib-renderer-segfault"
---
