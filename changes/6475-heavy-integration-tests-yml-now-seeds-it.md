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
