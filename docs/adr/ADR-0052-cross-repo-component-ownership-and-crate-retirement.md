# ADR-0052: Cross-Repo Component Ownership, Crate Retirement, and Parked Targets

- Status: Accepted
- Date: 2026-12-02
- Decision Makers: Expert Panel `th_3afe18d15040` (3/3 unanimous) — `Astra-Rust-Systems`, `Neon-Perf-Physics`, `Fable-Architecture`; repo owner
- Related Issues/PRs: Tools#6023 (origin), Tools#5684, UpstreamDrift ADR-0005, `tests/architecture/test_cross_repo_governance_adr_6023.py`

## Context

The fleet ships overlapping Rust and Python implementations of the same physical
components across Tools, UpstreamDrift, and Gasification_Model. Ownership was
decided per repository and re-litigated per PR. On 2026-12-02 the Expert Panel
`th_3afe18d15040` reached a unanimous 3/3 consensus on three cross-repo
governance artifacts and recorded them as a comment on Tools#6023. A comment is
not durable policy: it is invisible to the next agent and cannot be checked in
CI. This ADR moves the decision into version control without changing it.

## Decision Flow

```mermaid
flowchart TD
    A[Duplicate component implementations] --> B{Who owns the canonical copy?}
    B -->|Default per UD ADR-0005| C[Tools owns shared-layer components]
    B -->|Unresolved| D[ai_backend: TBD, blocks Tools#5684]
    C --> E{Crate still needed?}
    E -->|Yes| F[Keep, reconcile consumers]
    E -->|No| G[Four-step retirement: zero consumers, fallback parity, workspace/CI removal, delete]
    G --> H[WASM and speculative kernels stay parked until profiled]
```

## Decision

### 1. Cross-Repo Owner-of-Record Table

Owner-of-record default: `Tools` for shared-layer components, per UpstreamDrift ADR-0005.

| Component | Default Owner | Consumers / Migration Gate |
| --- | --- | --- |
| `ball_flight` | `Tools` (`tools-core`) | Reconcile `UpstreamDrift/rust_core/upstream-physics/src/ball_flight.rs` before SoA/GIL expansion |
| `swing_plane` | `Tools` (`tools-core`) | Reconcile `UpstreamDrift` copy + consumer map |
| Double pendulum | `Tools` (`pendulum-core` / `swing-core`) | Reconcile duplicated Python/TS/Rust consumers |
| `ai_backend` | Canonical owner TBD here | **Blocks `Tools#5684`** until canonical single implementation is named |

The `ai_backend` row is deliberately unresolved: naming the canonical copy is an
owner decision, and Tools#5684 stays blocked until it is made.

### 2. Four-Step Crate Retirement Checklist

Sequence for every candidate crate:

1. **prove zero consumers** (including CLI and wheel consumers) →
2. **prove fallback parity** →
3. **remove from Cargo workspace** and CI →
4. **delete**.

Ordered candidates:

- **1st:** `src/movement_optimizer/rust_core` (holds the sole `pyo3 0.21` / `numpy<2` pin).
- **2nd:** `rust_core/data-processor-core` (only after the Tauri JSON-over-stdin security fix lands).
- **Hold pending consumer evidence:** `file_watcher` at `rust_core/file_watcher` (has a Python facade) and `upstream-codemap` (documented CLI workflow; the Tools package lives at `src/codemap`).
- **Pending verification (not yet panel-ruled):** `upstream-motion-matching`, `upstream-urdf`, `upstream-pinocchio-id`, `upstream-realtime` (`moving_horizon.rs`), `electrode_advisor`, `scada::AlarmEngine`, nine unwired `tools-core` submodules, and `ball_simulator.py` / `trc_adapter.py` boxing.

A crate may not skip a step. Step 1 evidence is a consumer search, not an
assumption; step 2 requires a parity test against the fallback path.

### 3. Parked List & Sequencing Principle

- **WASM:** Freeze all four WASM targets (`upstream-physics`, `tools-core`, `swing-core`, `pendulum-core`) until a profiled web bottleneck justifies wiring them.
- **Proposed new Rust kernels (parked behind Tools#6206 native baselines):** fused MPM (`bunkershot3d`), `incremental_contact` + Rayon landings, putting RK4, and DTW DP.
- **Sequencing:** Land NumPy/SciPy/Polars wins first. Tier-1 NumPy wins (FFT pink noise, cached `cho_factor`/`solve_banded`, `cKDTree` RQA, vectorized Spearman) may land as standalone PRs without dedicated issues.

## Alternatives Considered

1. **Leave the artifacts as a Tools#6023 comment:** rejected; the 2026-12-04
   review found the governance content would not be found by the next agent and
   cannot be validated.
2. **A new epic per artifact:** rejected by the panel; it would split one
   decision into three trackers and contradict "no new epic created".
3. **Edit UpstreamDrift ADR-0005 in place:** rejected; ADR-0005 is the
   UpstreamDrift-owned default-owner decision, and ADR-0049 puts shared-layer
   ADRs in Tools with consumers mirroring them.

## Consequences

- Positive: ownership, retirement order, and parked work are versioned and
  machine-checked; #5684's blocker is explicit.
- Negative: the ADR must be updated whenever a crate is retired or renamed, or
  the contract test fails.
- Follow-up actions: the owner must name the canonical `ai_backend` copy; the
  first retirement (`src/movement_optimizer/rust_core`) needs consumer evidence.

## Validation

`tests/architecture/test_cross_repo_governance_adr_6023.py` enforces this record
as a contract: panel provenance, owner-of-record rows, retirement step order and
candidate order, WASM freeze membership, existence of each cited crate path, and
the generated `docs/adr/README.md` index row. A revoked or edited decision fails
CI instead of silently drifting.
