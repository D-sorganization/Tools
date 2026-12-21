---
issue: 6475
summary: "collate-changes.yml container lane now seeds its job-local Python tool cache via seed-python-toolcache.sh before setup-python (single-canary rollout; heavy-integration-tests.yml seeding split to a follow-up)"
---

The seed also relocates absolute console-script shebangs into the published
tree: canary run 50813371189 proved a copied ``bin/pip`` kept execing the
shared interpreter, so installs wrote through to the runner cache while the
job read its own stale copy (Tools #6476). The collate seed step passes its
3.12 pin, matching the fail-closed contract. Seeding
``heavy-integration-tests.yml`` was removed from this PR to keep a single
canary consumer; it is a follow-up once the collate lane is proven.

Exact-head review 6444486960 (`d-sorggeminiagent` at bf9b3008f) verified three
fail-closed behaviours by hand probe only: an empty-but-present ``Python/``
source tree, a copy that dies mid-operation, and a seed whose destination lives
on a different filesystem. Each is now pinned by a Linux-contract test in
``tests/ops/test_seed_python_toolcache.py`` and was confirmed load-bearing by
mutation: dropping the zero-published guard, tolerating a failed ``cp``, and
swapping ``cp -a`` for ``cp -al`` respectively turn the matching test red.

