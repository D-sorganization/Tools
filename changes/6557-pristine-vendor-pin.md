---
issue: 6557
summary: "ci: keep the pinned Tools vendor tree pristine through the downstream editable install"
next_step: "confirm the UpstreamDrift leg goes green on a fleet runner; the overlay stays test-only"
branch: "feat/tools-6557-live"
paths: ".github/workflows/cross-repo-python-integration.yml;scripts/ci/inject_downstream_module.py"
---

The UpstreamDrift leg bound the PR's `contracts.py` onto its pinned `vendor/ud-tools`
snapshot inside the preparation step and only then ran the editable install.
UpstreamDrift's build hook refuses a pinned Tools tree that is not clean over its
provenance paths while it generates metadata, so the install died with
`metadata-generation-failed` and the required `tests/shared_contracts` suite was
skipped on every runner that took the leg.

The lane now installs against the untouched pin -- a new step proves the pin equals its
recorded gitlink and is clean over the same paths the hook checks -- overlays the candidate
only for the test stage, proves through a child interpreter that each injected root really
binds the candidate, and restores the pin in an `always()` step. A new gate refuses to report
green when the consumer suite never completed successfully, which is how this failure stayed
hidden.

Dispatching the workflow on the branch (`51876009294`, `51878459599`) is what made the shape
correct rather than merely plausible: it showed the proof had to compare the binding
*lexically*, because the injector links the destination to the candidate outside the root, and
that a consumer without a pin must not be given a synthetic `vendor/ud-tools` directory --
there `shared` merges as a namespace package and binds Tools instead of the pin, so both the
overlay and the proven-root list are gated on the real pin checkout existing.
