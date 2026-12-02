---
issue: 6206
summary: "Reject non-finite height, mass, and scale factors in body validation"
dl_state: "in_review"
next_step: "Review the unarmed PR. The next Wave-2 finding is serialization dropping physical overrides in body_parameters.py."
branch: "cursor/tools-6206-nan-body-params"
paths: "src/shared/python/humanoid_character_builder/core/body_parameters.py"
---

Branch cursor/tools-6206-nan-body-params. Validation: body-parameter pytest, ruff, and mypy passed. Inventory stayed non-calculation. Blockers: none. Do not arm.
