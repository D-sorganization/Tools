# WSCG ZTCF/ZVCF Explorer (Phase 1)
Phase 1 reference view for Tools#6389. A1 is the default 141-frame reference sequence (100 Hz, 0.00 s to 1.40 s); the pinned fixture and SHA-256 manifest live in `tests/fixtures/wscg_explorer/a1_141_reference.v1.json`.
- `contracts.ts`: typed fixture/manifest contracts, `WscgContractError`, DbC guards, canonical JSON hashing, and bit-identical Float64Array extractors.
- `WscgExplorerView.tsx`: description-first walkthrough, approved caption, sticky frame controls, hand-midpoint trace, net wrench, and provenance footer.
- CI pins: `det(R) = +1`, targetward alignment, closure residual `|BASE - ZTCF - DELTA| <= 1.3e-13 N*m`, RMS velocity `0.39 m/s` (+/- 0.005).
- Decomposition tags (ADR-0062): `ztcf/1` is the zero-torque counterfactual and `zvcf/2` is the zero-velocity counterfactual; the tags are not interchangeable and bundles must carry both. ZVCF (`zvcf/2`) is displayed pointwise as DRIFT + CONTROL with no integrated trajectory, and it is non-zero at rest; quivers share one fixed MATLAB scale across frames.
- No storefront, checkout, or payment links are rendered until an official store exists.
- Run: `npx vitest run tests/web/wscg_explorer/wscg_explorer_phase1.test.ts`
