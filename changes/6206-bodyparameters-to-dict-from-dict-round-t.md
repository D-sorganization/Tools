---
issue: 6206
summary: "BodyParameters.to_dict/from_dict round-trip segment overrides (mass, inertia, COM, scale) instead of silently dropping them; malformed overrides fail closed; finite checks move to core/_finite_checks.py to keep body_parameters.py within the 500-LOC budget"
---
