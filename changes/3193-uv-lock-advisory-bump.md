---
issue: 3193
summary: "Move the committed locks past the High/Critical advisories the Phase 0 audit found"
next_step: "Independent exact-head review, then arm through the merge queue."
branch: "qwen/ogl-6-rm3193-advisory-bump"
---

**Handoff.** Branch `qwen/ogl-6-rm3193-advisory-bump` off `origin/main`
`50dab087`. Validation: `pytest tests/scripts/test_check_lockfile_consistency.py`
14 passed, `python -m scripts.check_lockfile_consistency` clean, `ruff check`,
`ruff format --check` and `mypy` clean on the touched test, `cargo audit` and
`pip-audit` re-run after the bump. No blocker. Next: independent (non-Qwen)
exact-head review, then arm through the merge queue.

Tools slice of the Phase 0 "run cargo audit and pip-audit and log findings"
line of D-sorganization/Repository_Management#3193 (the number this fragment
is keyed to; no Tools issue exists because new issues are on hold).

The audit found the declared ranges clean and the _locks_ stale. `ci-standard.yml`
audits `requirements.txt` only, and that file uses `>=` floors, so every build
re-resolves to a patched release and the gate stays green while the exact pins
that actually reproduce an environment sit on vulnerable releases: 90 advisories
in `uv.lock` (5 CRITICAL pillow, 1 CRITICAL certifi, HIGH filelock/mcp) and 52
in `requirements-lock.txt` (10 HIGH pypdf, 42 pillow).

- `uv lock --upgrade-package` moved certifi 2026.4.22 -> 2026.11.20,
  filelock 3.29.0 -> 4.3.3, mcp 1.28.1 -> 1.30.0, pillow 12.3.0 -> 13.0.0,
  setuptools 83.0.0 -> 84.2.1 and tornado 6.5.9 -> 6.6.2; no declaration
  changed, so `check_lockfile_consistency` still passes.
- `requirements-lock.txt` moved pypdf 6.21.1 -> 6.21.4 and pillow
  12.3.0 -> 13.0.0, both inside the declared `pypdf>=6.21.1,<7.0.0` floor.
- `tests/scripts/test_check_lockfile_consistency.py` gains two live-repo
  guards keyed to the patched floors, so a lock refreshed against an older
  index cannot roll the vulnerabilities back unnoticed.
- Re-audited after the bump: `pip-audit` reports no known vulnerabilities for
  `requirements.txt`, `uv.lock` (all extras) and `requirements-lock.txt`.
  `cargo audit` on the `rust_core` workspace reports 0 vulnerabilities over
  388 dependencies (2 unmaintained warnings: RUSTSEC-2026-0543 chrono,
  RUSTSEC-2024-0436 paste, both with no fixed upgrade).

The major-version moves are not speculative: `uv pip compile requirements.txt`
for Python 3.11 already resolves pillow 13.0.0, filelock 4.3.3 and pypdf 6.21.4,
which is the set every required `tests` job installs today.
