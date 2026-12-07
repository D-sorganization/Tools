---
issue: 3193
summary: "Sync the divergence ledger with the seam-rulings SSOT and block CI on drift"
dl_state: in_review
next_step: "Independent exact-head review, then arm through the merge queue."
branch: qwen-og-3/p2-seam-ssot
---

Tools slice of the Phase 0 CI-integrity line of
D-sorganization/Repository_Management#3193 (the number this fragment is keyed
to; no Tools issue exists for it because new issues are on hold).

`docs/shared/divergence_ledger.v1.json` copies the owner rulings that live in
UpstreamDrift's `docs/shared_tools/seam_rulings.v1.json`, and nothing compared
the copy with the source: 22 of 45 ruled packages disagreed, and `package:sidekick`
(ruled `split` upstream) still read `tools-canonical` here, which exempted every
Tools-side edit to a shared module from the `UD-PAIR` rule.

- Vendored the SSOT byte-identically to `docs/shared/seam_rulings.v1.json`
  (UpstreamDrift `7352bbe88e8c`), pinned by `sha256` in the ledger's new `ssot`
  block so the check runs offline and cannot be quietly re-targeted.
- New `scripts/check_seam_ssot.py` fails on a drifted `ruling`, on a row that
  exempts a tree the SSOT still requires to be paired, on a pair-required
  package with no ledger row, on a note that still claims an unrecorded ruling,
  and on a vendored copy that no longer matches the pinned digest; `--sync`
  regenerates the drifted lines in place.
- Regenerated the ledger from the SSOT: 22 rulings, 11 stale "owner ruling
  pending" notes, and a new `package:realtime` row (Tools carries the tree, the
  SSOT rules it `split`, and no row meant the gate never saw it).
- Wired `python3 -m scripts.check_seam_ssot` into the `divergence-ledger-gate`
  job as a blocking first step.

CI repair on this lane:

- The module inventory was only partly refreshed for the new gate, so
  `build_tools_module_inventory --check` stayed stale and failed
  `docs-governance` and three `tests-shard` unit contracts. Fully regenerated
  it; the new `scripts/check_seam_ssot.py` module entry and the new test path
  now appear in every shard that references them.
- `tests/scripts/test_check_seam_ssot.py` pins a real 40-hex commit, which
  `detect-secrets` reports as a high-entropy string. Suppressed it with the
  repo-standard allowlist pragma instead of weakening the fixture.
