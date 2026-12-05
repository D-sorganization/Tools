# ADR-0051: Forma v0.4.5 — Out-of-Process CAD Generator and GPL-3.0 Repo Guard

- Status: Accepted
- Date: 2026-12-04
- Decision Makers: Runner Dashboard Expert Panel `th_8d63dc4fbb5c` (3/3 unanimous Conditional GO), repo owner
- Related Issues/PRs: Tools#6267, ADR-0049, ADR-008 (same out-of-process licensing pattern), `scripts/check_forma_distribution_guard.py`

## Context

The fleet needs a deterministic, scriptable generator for rigid CAD, props, and blueprints. Forma (`https://github.com/wrong-nebula/forma`) is a single static binary that performs CSG with a manifold kernel and exports STL, GLB, STEP, and SVG. It is licensed **GPL-3.0**, while Tools is MIT-licensed and consumed by UpstreamDrift and Gasification_Model. Any linkage, vendoring, or copied text would put the GPL obligations on those distributions.

The DeskComputer spike passed:

- 3.58 ms for CSG + manifold + export.
- Independent `trimesh` validation: `is_watertight=True`, `is_winding_consistent=True`, volume `0.00026723 m^3`, extents `[0.12, 0.06, 0.04]` m.
- Byte-identical determinism across `.stl`, `.glb`, `.step`, `.svg`.
- STEP header carries `SI_UNIT($,.METRE.)`.
- Zero GPL or template strings in the exports.

Forma was installed and verified in WSL on DeskComputer, ControlTower, and OGLaptop. Brick is untouched.

## Decision Flow

```mermaid
flowchart TD
    A[Need deterministic rigid CAD] --> B{Link or vendor GPL-3.0 Forma?}
    B -->|Yes: Cargo dep, submodule, FFI, vendored copy| C[Rejected: GPL spreads to MIT distributions]
    B -->|No: separate process, user-scoped install| D[Chosen: out-of-process CLI]
    D --> E[Pinned v0.4.5 plus SHA-256 receipts]
    E --> F[Tier-1 / Tier-2 QC gates]
    F --> G[Repo guard keeps artifacts out of Tools]
```

## Decision

Adopt Forma **v0.4.5** as an **out-of-process** CAD generator. Tools never contains, links, or redistributes it.

### Pinned release and checksums

- Upstream: `https://github.com/wrong-nebula/forma`
- Tag: `v0.4.5`, asset `forma-linux-x86_64-musl.tar.gz`
- Tarball SHA-256: `a4c382c4588bb89127f3a5661ea2afa042b1fc3ac605b951d950fda4316863ef`
- Installed binary (`~/.local/bin/forma`) SHA-256: `f746dc80c35120c52539c4c85950b7e877a770a447d2eabd75e1937aa2159e31`

A bump needs a new ADR (or amendment) with fresh receipts, and the digests in `scripts/check_forma_distribution_guard.py` move with it.

### Scope

In scope: rigid CAD, props, and blueprints. Out of scope: Blender, MuJoCo, and OpenSim remain mandatory for rigging, anatomy, skinning, and physics. Forma does not replace them.

### CLI-first workflow

- Invoke with `forma ... --unit m --strict --no-fs`.
- Stage outputs under `~/.forma/out/<repo>`; only reviewed, small outputs are committed, never the binary.
- The MCP profile is opt-in and user-scoped (user configuration, never committed to a repo or a package).

### GPL-3.0 out-of-process boundary

Zero Cargo dependency, git submodule, vendored copy, FFI binding, or copy of the GPL Forma Skill text anywhere in Tools or in any distribution or packaging tree (`dist/`, `build/`, `*.egg-info`, wheels, sidecars). Tools talks to Forma only by executing the user-installed binary and reading its output files. As in ADR-008, process separation is an architectural control, not a legal conclusion.

### QC gates

- **Tier-1 (every export, fast, in-process):** `trimesh` watertight and winding-consistent checks, positive volume, extents within tolerance of the declared bounding box, STEP unit header `SI_UNIT($,.METRE.)`.
- **Tier-2 (release or hand-off artifacts):** byte-identical re-export across `.stl`, `.glb`, `.step`, `.svg`, plus a no-GPL-or-template-strings scan of the exports.

### Rollback

`rm -f ~/.local/bin/forma*` on each host, and drop the opt-in MCP profile entry. Nothing in Tools depends on the binary, so rollback needs no Tools change.

## Alternatives Considered

1. **Vendor or link Forma (Cargo dep, submodule, FFI):** rejected; GPL-3.0 would propagate to MIT downstream distributions.
2. **Build the CAD kernel in Tools:** rejected; large, slow to reach parity, and offers no determinism advantage over the spike results.
3. **Use Blender for rigid CAD:** rejected for this scope; heavyweight and nondeterministic in headless export. It stays authoritative for rigging and skinning.

## Component / Deployment Diagram

```mermaid
graph LR
    subgraph Host["User host (WSL)"]
        F["~/.local/bin/forma (GPL-3.0, user-installed)"]
        O["~/.forma/out/repo"]
    end
    subgraph Tools["Tools (MIT)"]
        G[check_forma_distribution_guard]
        Q[Tier-1 / Tier-2 QC]
    end
    F -->|files| O
    O -->|read only| Q
    G -.->|forbids artifacts in repo and packaging| Tools
```

## Consequences

- Positive: deterministic CAD with a clean licence boundary; fast guard (a single tracked-file pass) in the existing pytest run.
- Negative: each host installs Forma itself; the checksum pin must be maintained on upgrades.
- Follow-up actions: Tier-1 QC helper once a Tools consumer of Forma output exists; bump the pin through a new ADR.

## Validation

- `tests/architecture/test_forma_distribution_guard.py` fails when a `forma` binary, `forma-3d-mcp` artifact, pinned-checksum file, or Forma-plus-GPL skill text appears in tracked files or `dist/`, `build/`, `*.egg-info`; it also asserts this ADR keeps the pins, boundary, and rollback.
- `python scripts/check_forma_distribution_guard.py` runs the same scan from the CLI.
- `python scripts/check_adr_references.py` keeps the ADR index consistent.
