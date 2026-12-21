---
issue: 6475
summary: "collate, heavy, release and benchmark jobs seed their job-local Python tool cache before setup-python; the seed rejects interpreters without ensurepip and benchmark no longer overlays pip with --ignore-installed"
---

The seed also relocates absolute console-script shebangs into the published
tree: canary run 50813371189 proved a copied ``bin/pip`` kept execing the
shared interpreter, so installs wrote through to the runner cache while the
job read its own stale copy (Tools #6476). The collate seed step passes its
3.12 pin, matching the fail-closed contract.

Main went red on Heavy, Release and Benchmark with "The version '3.11' with
architecture 'x64' was not found for Debian 12": those jobs point
setup-python at an empty ``${{ runner.temp }}/_tool_cache``. The
``.github/actions/seed-python-toolcache`` composite action now fills that
tree before each of their setup-python steps with the same pin (guarded by
``tests/ops/test_seeded_tool_cache_consumers.py``). The seed also refuses an
interpreter that cannot ``import ensurepip``, so a Debian system Python can
never be published and fail later with "ensurepip is not available". The
benchmark venv no longer installs pip with ``--ignore-installed``, which
left two pip releases mixed and failed with "cannot import name
get_runnable_pip".

Exact-head review 6444486960 (`d-sorggeminiagent` at bf9b3008f) verified three
fail-closed behaviours by hand probe only: an empty-but-present ``Python/``
source tree, a copy that dies mid-operation, and a seed whose destination lives
on a different filesystem. Each is now pinned by a Linux-contract test in
``tests/ops/test_seed_python_toolcache.py`` and was confirmed load-bearing by
mutation: dropping the zero-published guard, tolerating a failed ``cp``, and
swapping ``cp -a`` for ``cp -al`` respectively turn the matching test red.

