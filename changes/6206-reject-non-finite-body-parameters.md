---
issue: 6206
summary: "Reject non-finite height, mass, and scale factors in body validation"
dl_state: "in_review"
next_step: "Review the unarmed PR together with paired UpstreamDrift#16165. The next Wave-2 finding is serialization dropping physical overrides in body_parameters.py."
branch: "cursor/tools-6206-nan-body-params"
paths: "src/shared/python/humanoid_character_builder/core/body_parameters.py"
---

Branch cursor/tools-6206-nan-body-params. Validation: body-parameter pytest, ruff, and mypy passed. Inventory stayed non-calculation. body_parameters.py was compacted to 490 lines for the file-size budget. Divergence-ledger pair: UpstreamDrift#16165 ports the identical fix to UD's copy (UD-PAIR in the PR body). Merge the two together.
