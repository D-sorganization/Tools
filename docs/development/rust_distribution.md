# Rust Acceleration: Distribution Model and CI Gap

## Overview

Two Rust crates in this repository provide optional, high-performance acceleration
for signal processing and AI inference workloads. Both crates expose PyO3 bindings
built via [maturin](https://www.maturin.rs/) and fall back to pure-Python
implementations when the wheel is absent.

---

## Crate Inventory

### `rust_core/tools-core`

**Package name (Python):** `tools_core`

Shared simulation kernel: math primitives (Vector3, Matrix3, Quaternion),
physics solvers (RK4 ball-flight integration), and signal-processing kernels
(bilateral filter, LMS/RLS adaptive filters).

Key source files:

```
rust_core/tools-core/src/
  lib.rs           # crate root, PyO3 / WASM entry points
  math.rs          # scalar math: clamp, lerp, deg/rad conversions
  types.rs         # Vector3 with full arithmetic
  matrix3.rs       # 3x3 matrix (rotation, determinant, inverse)
  quaternion.rs    # unit quaternion for 3D rotations
  ball_flight.rs   # RK4 trajectory simulation
```

Feature flags:

| Flag     | Purpose                         | Build command                       |
| -------- | ------------------------------- | ----------------------------------- |
| `python` | PyO3 bindings for maturin wheel | `maturin develop --features python` |
| `wasm`   | wasm-bindgen for NPM package    | `wasm-pack build --features wasm`   |

### `rust_core/ai_backend`

**Package name (Python):** `ai_backend`

High-performance AI inference backend: vector-similarity search, RAG pipeline,
SQLite-backed memory manager, and async LLM streaming over SSE. Optionally
includes local ONNX embeddings via the `local-embeddings` feature (requires
`ORT_DYLIB_PATH` at runtime).

Key feature flags:

| Flag               | Purpose                                    | Build command                                        |
| ------------------ | ------------------------------------------ | ---------------------------------------------------- |
| `python`           | PyO3 bindings (required for maturin wheel) | `maturin develop --features python`                  |
| `local-embeddings` | ONNX `all-MiniLM-L6-v2` offline embeddings | `maturin develop --features python,local-embeddings` |

---

## Building Locally

Prerequisites: Rust toolchain (`rustup`), Python 3.10+, maturin.

```bash
# Install maturin into your active virtual environment
pip install maturin

# Build and install tools_core into the active interpreter
cd rust_core/tools-core
maturin develop --features python

# Build and install ai_backend (basic)
cd rust_core/ai_backend
maturin develop --features python

# Build ai_backend with local ONNX embeddings
cd rust_core/ai_backend
maturin develop --features python,local-embeddings
```

After `maturin develop`, the wheel is installed into the virtual environment
as an editable in-place extension. Subsequent `import tools_core` and
`import ai_backend` calls will use the compiled Rust code.

To verify:

```python
import tools_core
print(tools_core.Vector3(1, 2, 3))   # should print a Vector3 object

import ai_backend
print(ai_backend.__doc__)            # should print the crate doc string
```

---

## CI wheel qualification (in-repo today)

Several maturin workflows build and smoke-test wheels on the **fleet Linux
runner** (`d-sorg-fleet`, pinned as `[self-hosted, Linux, X64]` where the job
assumes Linux or needs a stable architecture). They upload PR artifacts; they do
**not** ship wheels on every `pip install tools`.

| Crate / package | Workflow | Qualified today |
| --- | --- | --- |
| `ai_backend` | `.github/workflows/maturin-ai-backend.yml` | Native **Linux** × Python 3.10–3.13: `build-wheels`, `linux-wheel-qualify` (clean install, auditwheel, Rust-path smoke, cp312/cp313 mismatch guard). Native **Windows** × 3.10–3.13 from committed workstation evidence (`rust_core/ai_backend/native-wheel-evidence.json`) |
| `tools_core` | `.github/workflows/maturin-tools-core.yml` | Fleet Linux build + import smoke (see workflow) |
| Other Rust sub-apps | `maturin-*` workflows under `.github/workflows/` | Per-workflow matrices (still Linux fleet unless noted in the workflow) |

**`ai_backend` macOS wheels are not qualified.** Native macOS import evidence
remains open in issue
[#5684](https://github.com/D-sorganization/Tools/issues/5684). Windows is
qualified from evidence collected on a real Windows host and committed to
`rust_core/ai_backend/native-wheel-evidence.json`; the workflow summary reads
that file. Do not document or imply three-OS `ai_backend` coverage until #5684
closes with real macOS evidence.

There is no standing native Windows/macOS fleet capacity. An operator who has an
authorised native runner can dispatch `maturin-ai-backend.yml` with
`native_runner` (a JSON label array) and `native_platform` (`Windows`, `Darwin`
or `Linux`). The `native-wheel-qualify` job is skipped when `native_runner` is
empty, asserts the host really reports the requested OS, provisions the
documented CPython 3.10-3.13 matrix with `actions/setup-python` (capacity-
neutral: it installs interpreters onto the already-dispatched runner and never
schedules the job), runs
`scripts/qualify_ai_backend_wheel.py --require-platform ...`, and uploads
`native-wheel-evidence-<platform>` for review. Evidence becomes qualification
only when it is committed to `rust_core/ai_backend/native-wheel-evidence.json`.
The workflow does not imply a runner label, hosted runner, or capacity.

A committed record qualifies only the Python row its own interpreter reports:
the gate binds the recorded `python_version` to the requested row and to the
wheel's `cpXY-cpXY` tags, so a release-series mismatch inside that public JSON
cannot manufacture coverage for an interpreter that never ran (#5684).

A committed record must also describe the crate itself: the gate binds the
distribution name in the wheel basename to `ai_backend`, so filing another
project's `win_amd64` wheels in that public JSON cannot print a qualified
Windows or macOS matrix for a build that never happened (#5684).

A committed record must finally be internally coherent: the gate requires every
provenance field (`runner_arch`, `wheel_tags` included) to be present, binds the
two recorded architecture names to one CPU family, and binds both tag lists to
the wheel the record names, so the public JSON cannot claim an ARM64 runner
beside an AMD64 host or a tag set from another wheel (#5684).

`CLAUDE.md` matches this contract (Linux fleet runner only for
`maturin-ai-backend.yml`).

For closing the full 3x4 native wheel matrix (#5684), the sole acceptance gate
authority is `scripts/ci/validate_ai_backend_native_matrix.py` (keyed
HMAC-SHA256 smoke receipts plus the SHA-256 manifest, #6542). Its optional
`--evidence-doc` flag runs the non-authoritative document-shape pre-check
(`is_closure: false`) and cannot close #5684 on its own. No workflow invokes
this gate until authorized native capacity covers all three operating systems.

## Distribution gap (pip installs)

Downstream `pip install` of the root Tools distribution still does **not**
bundle prebuilt Rust wheels for every crate. Consumers get pure-Python fallbacks
unless they install a wheel from CI artifacts, a release, or run `maturin develop`
locally. The in-repo survey for slice 2 (`config/ai_backend_downstream_consumer_survey.json`)
records no DownstreamDrift / Gasification_Model requirement for the native
`ai_backend` wheel at their pinned Tools commits.

---

## Performance Impact

When the Rust wheel is absent, the following modules transparently fall back to
slower pure-Python (NumPy) implementations and emit a `WARNING`-level log
message so users know they are on the slow path:

| Module                                                           | Rust symbol                                   | Fallback              | Warning emitted      |
| ---------------------------------------------------------------- | --------------------------------------------- | --------------------- | -------------------- |
| `src/shared/python/ai/adapters/rust_adapter.py`                  | `ai_backend.*`                                | `ImportError` at init | Yes -- on `__init__` |
| `src/shared/python/signal_toolkit/bilateral_rust.py`             | `tools_core.signal.bilateral_filter`          | `ImportError` at call | Yes -- on import     |
| `src/shared/python/signal_toolkit/adaptive_filter.py`            | `tools_core.signal.lms_filter` / `rls_filter` | NumPy loop            | Yes -- on import     |
| `src/vessel_drafter/python/vessel_drafter/models/rust_kernel.py` | `tools_core.electrode_advisor`                | pure-Python advisor   | `DeprecationWarning` |

Typical speedups (when Rust wheel is available):

- **Bilateral filter**: 15-40x on 10 k-sample signals (eliminates Python loop).
- **LMS/RLS adaptive filter**: 20-60x on long signals (no per-sample GIL crossing).
- **AI RAG pipeline**: 3-10x on embedding search (SIMD cosine via ONNX / Rust ndarray).

---

## Opting Into the Rust Path

Set the environment variable `GAS_THERMO_BACKEND=rust` to force Rust acceleration
in the vessel drafter's `rust_kernel.py` (raises `ImportError` rather than
silently falling back when the wheel is missing). Omit the variable or set
`GAS_THERMO_BACKEND=auto` (default) to use Rust when available and Python otherwise.

---

## See Also

- `rust_core/tools-core/README.md` -- crate-level quickstart and design principles
- `rust_core/ai_backend/Cargo.toml` -- feature flag definitions
- `docs/development/rust-setup.md` -- Rust toolchain setup for new contributors
