---
issue: 6539
summary: "ci(cross-repo): one digest-verified injection helper links or copies the real Tools contracts.py and a required verify step recomputes the module resolution, so an empty or stale downstream stub fails the lane by name instead of shadowing StateError"
---
