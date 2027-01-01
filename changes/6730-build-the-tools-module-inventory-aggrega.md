---
issue: 6730
summary: "Build the Tools module-inventory aggregate from committed shards: untrack and gitignore manuals/tools/manifests/module-inventory.json, add --build-aggregate for CI and pre-commit, make consumers shard-native, and cover conflict-free concurrent module PRs"
dl_state: "in_review"
next_step: "Merge this Tools PR; the collate job writes the PR-keyed SPEC.md row and DL-#6730 entry from this fragment"
title: "Build Module-Inventory Aggregate From Shards"
owner: "deepseek"
branch: "fix/6730-build-module-inventory-from-shards"
paths: "`scripts/build_tools_module_inventory.py`, `scripts/tools_module_inventory_storage.py`, `scripts/check_design_manual_governance.py`, `scripts/tools_exemplar_contract.py`, `scripts/git/regenerate_module_inventory_during_merge.py`, `tests/architecture/test_tools_module_inventory_contract.py`, `tests/architecture/test_tools_exemplar_manuals_contract.py`, `tests/scripts/test_module_inventory_merge_driver.py`"
---
