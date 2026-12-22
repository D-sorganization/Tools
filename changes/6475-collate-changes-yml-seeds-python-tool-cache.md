---
issue: 6475
summary: "Only the collate lane seeds its job-local Python tool cache, from one shared PYTHON_VERSION pin inside the /.dockerenv guard, with a content-private validated copy that fails closed and never deletes or replaces a cache it does not own; Heavy, Release and Benchmark keep main's content and take the seed in a follow-up"
next_step: "Independent exact-head review of D-sorganization/Tools#6476 at the collate-only scope."
branch: "fix/toolcache-hardlink-seed"
paths: ".github/scripts/seed-python-toolcache.sh,.github/workflows/collate-changes.yml,tests/ops/test_seed_python_toolcache.py,tests/ops/test_seed_python_toolcache_aliasing.py,manuals/tools/manifests/module-inventory.json"
---

This PR seeds exactly one consumer, `.github/workflows/collate-changes.yml`, the
single-canary scope that exact-head review 6444486960 (`d-sorggeminiagent` at
bf9b3008f) accepted. Rollout to the other self-hosted workflows is split out.

The collate job is a container job and cannot see the runner's tool cache, so
setup-python resolves the interpreter from a job-local tree. The seed fills
that tree with a real, content-private copy (never `cp -al`, so a job-local
write cannot reach the shared cache), passes the job's `PYTHON_VERSION` pin to
both the seed and setup-python, and runs inside the `/.dockerenv` guard so a
host job keeps the shared cache untouched.

The script fails the step closed rather than letting setup-python fall back to
a different interpreter: a missing or unusable source, an entry that traverses
out of the cache root, an interpreter that is not the one at its resolved path,
one that cannot `import ensurepip, venv`, a copy that dies
mid-operation, and a requested version/architecture that was not seeded all
stop the job. A source entry without its `.complete` marker (an interrupted
install) is skipped, never published. It also relocates absolute console-script shebangs into the
published tree: canary run 50813371189 proved a copied `bin/pip` kept execing
the shared interpreter, so installs wrote through to the runner cache while the
job read its own stale copy (Tools #6476). A failed publish `mv` removes the
staged `.seed-*` tree.

The seed is non-destructive (exact-head review 6449855703). It exits 8 before
writing anything when the destination, or any level of it down to the entry, is
a symlink, is the source under another name, or sits inside it. The only trees
it deletes are the `mktemp` directories of the same run: a copy already in the
job tree is set aside under `.superseded-*`, and a rejected entry only loses its
`.complete` marker. `tests/ops/test_seed_python_toolcache_aliasing.py` pins this.

Heavy, Release and Benchmark are byte-identical to `origin/main` in this PR:
their seed wiring, the `.github/actions/seed-python-toolcache` composite action
and the benchmark `--ignore-installed pip` fix all live at pre-strip head
`ba8d2784`, which is where the follow-up PR takes them from.

The three fail-closed behaviours review 6444486960 probed by hand are pinned by
Linux-contract tests in `tests/ops/test_seed_python_toolcache.py` and were
confirmed load-bearing by mutation: dropping the zero-published guard,
tolerating a failed `cp`, and swapping `cp -a` for `cp -al` respectively turn
the matching test red. `test_seed_is_wired_to_a_single_canary_consumer` pins the
single-canary scope for all three off-limit workflows.
