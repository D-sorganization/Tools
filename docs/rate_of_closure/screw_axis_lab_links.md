# Screw Axis Lab: Hosted Links for the AffineDrift and UpstreamDrift Docs

Step 5 of the Screw Axis Lab epic (#6391, issue #6394). The machine-readable
contract is `docs/rate_of_closure/screw_axis_lab_links.v1.json`; this page explains it.

## Hosted Lab

The lab is a panel of the Rate of Closure Impact Explorer, which is published as the
Pages mirror <https://d-sorganization.github.io/rate-of-closure-explorer/>. The mirror
is a manual sync of `src/rate_of_closure/web`, and
`scripts/check_mirror_freshness.py` reports when it has drifted (see
`docs/rate_of_closure/mirror_freshness.md`). Downstream docs must link this one URL and
must not copy the lab or host their own build.

## Status: Not Live Yet

The lab is not live. The pure kernel and v1 panel (#6393) are on `main`, but the mirror
only shows them after its next sync. The contract therefore sets `lab_live` to `false`,
lists the mirror sync as the one blocker, and carries no deep link, because the panel
has no route of its own. Do not add the downstream links
before the mirror shows the lab, or readers land on an explorer without it.

## Downstream Docs to Link

| Repository | Doc | Link text | Status |
| --- | --- | --- | --- |
| `D-sorganization/AffineDrift` | `articles/The_Geometry_of_Motion/quarto/vol0_ch05_screw_axes.qmd` | Screw Axis Lab (hosted) | planned |
| `D-sorganization/UpstreamDrift` | `docs/project_design_guidelines.qmd` | Screw Axis Lab (hosted) | planned |

The AffineDrift chapter is the screw-axes chapter of The Geometry of Motion. The
UpstreamDrift doc is the one design page that already discusses screw axes; the
UpstreamDrift docs owner may pick a better page and change this row. Each downstream
change is its own pull request in that repository and flips its row to `linked` here.
