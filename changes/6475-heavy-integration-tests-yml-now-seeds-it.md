---
issue: 6475
summary: "heavy-integration-tests.yml now seeds its job-local tool cache via seed-python-toolcache.sh before setup-python, fixing the unseeded AGENT_TOOLSDIRECTORY merge-queue red"
---

The seed also relocates absolute console-script shebangs into the published
tree: canary run 50813371189 proved a copied ``bin/pip`` kept execing the
shared interpreter, so installs wrote through to the runner cache while the
job read its own stale copy (Tools #6476). The heavy seed step now passes
its 3.11 pin, matching the collate lane's fail-closed contract.
