# WSCG Explorer Vitest Suite

The `*.test.ts` files in this directory exercise the WSCG Explorer physics core
(A2 KKT and ZTCF checks) and are run in CI by
`.github/workflows/wscg-explorer-tests.yml` whenever `src/web/wscg_explorer/`,
this directory, `tests/fixtures/wscg_explorer/`, or the workflow itself changes
(issue #6415).

To run them locally from the repository root:

```bash
npm ci --prefix src/rate_of_closure/web
./src/rate_of_closure/web/node_modules/.bin/vitest run tests/web/wscg_explorer
```
