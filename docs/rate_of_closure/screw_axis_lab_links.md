# Screw Axis Lab hosted links

Open the [Rate of Closure Impact Explorer](https://d-sorganization.github.io/rate-of-closure-explorer/),
select **Simulation** and scroll to **Screw axis lab**. The panel has no separate
route. Use the explorer URL and these instructions in downstream docs.
Do not copy the lab or publish a separate build.

## Verified deployment

The [December 23 Pages deployment](https://github.com/D-sorganization/rate-of-closure-explorer/actions/runs/51423680990)
published mirror commit `2dd81f55d908fbd0bee64d9c214b66aab8e6f4af`.
On 2026-12-28, we opened the hosted panel at both viewport sizes. Switching
from the football preset to the frisbee preset changed the displayed lead
from 1.9817 to 0.1109 m/turn.

- [Desktop view at 1280 × 844](../development/receipts/6391-hosted/lab-1280.png)
- [Phone view at 390 × 844](../development/receipts/6391-hosted/lab-390.png)

In [the link contract](screw_axis_lab_links.v1.json), `lab_live` records that
readers can reach the panel. The mirror syncs manually. On the same date,
`python scripts/check_mirror_freshness.py --deep` found 61 missing or differing
files relative to the Tools web tree at `5d7d929d8173a6a4414fcaedf4c7e2a629cf1509`, including
the lab panel and kernel. [Check mirror freshness](mirror_freshness.md)
before relying on a particular Tools revision.

## Downstream Docs to Link

| Repository | Doc | Link text | Status |
| --- | --- | --- | --- |
| `D-sorganization/AffineDrift` | `articles/The_Geometry_of_Motion/quarto/vol0_ch05_screw_axes.qmd` | Screw Axis Lab (hosted) | planned |
| `D-sorganization/UpstreamDrift` | `docs/project_design_guidelines.qmd` | Screw Axis Lab (hosted) | planned |

Submit each link in its own downstream pull request. Mark that row `linked`
only after the change merges and the link works in the published document.
