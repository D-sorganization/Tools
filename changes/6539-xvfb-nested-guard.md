---
issue: 6539
summary: "ci(cross-repo): the UpstreamDrift consumer leg runs pytest with -p no:xvfb inside its xvfb-run wrapper and the nested-X invariant is pinned for every matrix leg, clearing the INTERNALERROR that kept downstream-consumer-contracts red on main"
branch: "feat/tools-6539-slice-12250801"
paths: "`.github/workflows/cross-repo-python-integration.yml`"
---

## Handoff

- Branch: `feat/tools-6539-slice-12250801`, base `44c89cc67` (origin/main at lane start).
- Reproduce: run 51804170418 / job 160162709583 on main — `downstream-consumer-contracts
  (D-sorganization/UpstreamDrift)` failed in *Run downstream consumer contracts* with
  `INTERNALERROR pyvirtualdisplay.abstractdisplay.XStartTimeoutError: No reply from
  program Xvfb` raised from `pytest_xvfb.pytest_configure`, i.e. a second X server
  started inside the `xvfb-run` wrapper. The Gasification_Model leg is green since
  #6540/#6543, so this nested X server is the last red in the job #6539 tracks.
- Red first: `tests/ops/test_cross_repo_python_integration.py::
  test_every_xvfb_wrapped_consumer_command_disables_nested_xvfb` failed at the pin with
  `AssertionError: D-sorganization/UpstreamDrift starts a nested X server`; adding
  `-p no:xvfb` makes it pass. Mutation-confirmed: moving the flag to the wrapper side
  (`xvfb-run --auto-servernum -p no:xvfb pytest ...`) turns the same test red again.
- Validation: `pytest -n 0 tests/ops/test_cross_repo_python_integration.py
  tests/ops/test_downstream_module_injection.py` 33 passed; `ruff check` and
  `ruff format --check` clean on both touched test modules; `mypy` reports the same
  pre-existing baseline (no new errors, 14 -> 14);
  `python -m scripts.build_tools_module_inventory --check` passes after regenerating the
  shard that traces these tests.
- Blockers / next step: none for the slice; independent exact-head review and arming by
  another provider, then confirm `downstream-consumer-contracts` is green on main.
