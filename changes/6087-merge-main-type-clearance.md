---
issue: 6087
summary: "Clear pre-push mypy and bandit on the origin/main merge"
branch: "chore/remove-gaai-2725"
---

Drop the unused type ignores reported by pre-push mypy and refresh the scripts inventory shard.

Keep src/shared/python/model_generation/tests/test_physics_validation.py identical to main. That package is a deferred divergence-ledger row, so a mypy-only edit fails the paired-PR gate. Pre-push mypy skips that grandfathered file.
