---
issue: 3193
summary: "Audit lockfile consistency and resync the stale uv.lock"
dl_state: "in_review"
next_step: "Independent exact-head review, then arm through the merge queue."
branch: "qwen/ogl-2-phase0-dep-audit"
---

Tools slice of the Phase 0 "run cargo audit and pip-audit and log findings"
line of D-sorganization/Repository_Management#3193 (the number this fragment
is keyed to; no Tools issue exists for it because new issues are on hold).

Nothing enforced the dependency-pin policy that DEPENDENCIES.md documents:
uv.lock had gone stale against pyproject (the calc-mcp extra was missing
wholly, its declared pydantic>=2.14.4 floor resolved to 2.13.4, and
opentelemetry-api was declared by seven extras but resolved nowhere), and no
check could catch a lockfile drifting, unpinning, or gaining a non-registry
source.

- New `scripts/check_lockfile_consistency.py` (fail closed, exit 1) audits the
  four dependency artifacts: exact `==` pins without duplicates, pins against
  the bounds they lock, the rate-pyqt mirror, specifier coverage,
  registry-only sourcing (VCS, direct URL, editable and `tool.uv.sources`
  pins all rejected because pip-audit and the license deny-list only
  understand registry coordinates), and uv.lock root `requires-dist` sync with
  `pyproject.toml` plus per-package version satisfaction.
- `uv lock` regenerated the lock: `calc-mcp` added, opentelemetry-api 1.45.3
  resolved, pydantic 2.14.4 / pydantic-core 2.50.5 / typing-inspection 0.4.5.
- `tests/scripts/test_check_lockfile_consistency.py` pins each failure mode
  against a fixture repo and gates the shipped repo itself, so the required
  tests jobs enforce the audit on every PR without a workflow edit. The
  command DEPENDENCIES.md documents is itself executed by that suite, which
  keeps it in the importable `-m scripts.*` form the checker needs.

