---
issue: 3193
summary: "Close the unbacked-row bypass in the seam-SSOT ledger gate"
branch: "qwen/ogl-1-seam-pin-freshness"
---

Tools slice of the Phase 0 CI-integrity line of
D-sorganization/Repository_Management#3193 ("Regenerate
`divergence_ledger.v1.json` from `seam_rulings.v1.json` as SSOT and add a
blocking CI mismatch check"); the number this fragment is keyed to, because no
Tools issue exists for it and new issues are on hold.

#6281 vendored the seam SSOT and made `scripts/check_seam_ssot.py` the blocking
first step of `divergence-ledger-gate`, but it compared only in one direction:
the check walks the SSOT keys, so a ledger row whose module the SSOT does not
name was never compared with the source of truth at all. That left the pair rule
escapable without touching a ruled row -- `check_divergence_ledger.touched_rows`
lets the longest `tools_path` win, so one invented `tools-canonical` row silently
removes a single file from governance while every `package:<key>` row still
matches the SSOT byte-for-byte and the gate stays green. Reproduced on
`origin/main 7432a06f`: adding `calc_backend/registry/wire.py` as a
`tools-canonical` row flips `gate()` for that path from exit 1 to exit 0 with no
SSOT change, which is the same loosening that made `package:sidekick` exempt.

- `check_seam_ssot.py` gained the reverse direction: `governing_package()` maps
  every row to the deepest SSOT tree covering its `tools_path`, and
  `check_carveouts()` rejects an unbacked row that exempts a tree the SSOT still
  requires to be paired. A carve-out survives only on evidence that Tools holds
  the only copy -- `ud_path` null, an inventory with no `identical`/`diverged`/
  `ud_only`/`overlap` files and a `tools_only` count, plus an UpstreamDrift
  citation in `notes`. `ud-copy-deleted` stays accepted: that status is already
  citation-gated by `load_ledger`.
- The repair at head `60563a09` closed two holes that first version left open. A
  row carved at a *subtree* -- `calc_backend/routers`, or the package root
  itself -- satisfied the evidence test (extensionless `tools_path`, `ud_path`
  null, `tools_only: 1`, a note naming a 40-hex commit) and released every
  current and future file under a tree the SSOT still pairs; the inventory counts
  one file, so `check_carveouts()` now rejects an extensionless `tools_path`
  inside a pair-required tree. And `ud-copy-deleted` no longer releases a row that
  still names an `ud_path`, because that status asserts the UpstreamDrift copy is
  gone. Reproduced through `main()` plus `check_divergence_ledger.gate()` before
  the fix: `gate()` went from exit 1 to exit 0 on
  `src/shared/python/calc_backend/routers/new_unaudited.py` with the guard
  reporting `seam ssot ok`. Pinned by
  `test_check_reports_a_carveout_that_releases_a_subtree` and
  `test_check_reports_a_retired_copy_row_that_still_names_upstream`.
- The `ssot` provenance block was decorative: `repo`, `path`, `local_copy` and
  `commit` were recorded but never read, and the digest was taken from a constant
  rather than the path the pin names. `check_provenance()` now requires the block
  to name the origin that was actually hashed and a full 40-hex upstream commit.
- The ledger needed no regeneration: `--sync` is a no-op at this head (22 rulings,
  11 notes and the `package:realtime` row landed in #6281), and the four live
  leaf carve-outs under `calc_backend/` already carry absence evidence, so the
  widened check is green on `main` and guards the rows instead of rewriting them.
- 26 test cases in 13 functions, written failing first against `check()`/`main()`
  (the file goes 36 -> 63 collected), including
  `test_live_leaf_carveouts_carry_absence_evidence`, which pins the four real
  carve-out modules so their evidence cannot quietly decay, and
  `test_governing_package_matches_the_longest_tree`, which pins the
  `calc`/`calc_backend` boundary so prefix matching cannot over-claim.

Blocking path: the new tests live in `tests/scripts/test_check_seam_ssot.py`,
which `ci_test_shards.py` puts in the `tests-unit` shard, and `tests-gate` reds
the required `tests (3.11)` context unless every shard succeeds -- so the
invariant is enforced by a required check, not only by the non-required
`divergence-ledger-gate` job.

Not in this slice (deferred by #6281 to Phase 1): nothing yet detects that the
pinned upstream file has moved. Verified by hand today -- UpstreamDrift's newest
commit touching `docs/shared_tools/seam_rulings.v1.json` is `7352bbe88e8c`, the
pinned commit -- but the live-comparison belongs with the sync-bot.
