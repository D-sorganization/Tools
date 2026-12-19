"""Pure-Python verifier for Tools#6388 WSCG ZTCF/ZVCF decomposition and speed additivity.

Definitions follow UpstreamDrift ADR-0062: bundles must declare
``ztcf/1`` (zero-control-torque drift) and ``zvcf/2`` (control part
``H B tau``, normally nonzero at rest). Verdicts are recomputed from
the input fields, never trusted from claimed contributions.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

FRAME_COUNT: int = 141
ADDITIVITY_TOL: float = 1e-12
UNIT_NORM_TOL: float = 1e-12
QUADRATURE_TOL_M_S: float = 1e-11
SPEED_CLOSURE_TOL_M_S: float = 1e-9
ZTCF_DEFINITION_TAG: str = "ztcf/1"
ZVCF_DEFINITION_TAG: str = "zvcf/2"
_MODES: tuple[str, str, str] = ("ztcf", "zvcf", "total")
Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]


class WscgDecompositionError(ValueError):
    """Raised when a WSCG ZTCF/ZVCF decomposition bundle violates a contract."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True, slots=True)
class ZtcfZvcfDecompositionReport:
    """Summary metrics from a verified 141-frame ZTCF/ZVCF decomposition."""

    frame_count: int
    impact_frame_index: int
    max_torque_additivity_err_nm: float
    max_accel_additivity_err_m_s2: float
    max_tangential_proj_err_m_s2: float
    max_quadrature_err_m_s: float
    impact_ztcf_speed_m_s: float
    impact_zvcf_speed_m_s: float
    impact_total_speed_m_s: float


@dataclass(frozen=True, slots=True)
class _ValidatedFrame:
    tangential_accel: Vec3
    speed_contrib: Vec3
    clubhead_speed_m_s: float
    tangent_unit: Vec3
    torque_err_nm: float
    accel_err_m_s2: float
    tangential_proj_err_m_s2: float


def _fail(code: str, msg: str) -> NoReturn:
    raise WscgDecompositionError(code, msg)


def _canon(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _require_f64(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        _fail("INVALID_SCALAR", f"{name} must be int/float, got {type(val).__name__}")
    try:
        x = float(val)
    except OverflowError:
        _fail("INVALID_SCALAR", f"{name} is outside the float64 range")
    if not math.isfinite(x) or (x == 0.0 and math.copysign(1.0, x) < 0.0):
        _fail("INVALID_SCALAR", f"{name} must be finite and not -0.0, got {val!r}")
    return x


def _require_vec3(name: str, raw: Any) -> Vec3:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 3:
        _fail("INVALID_STRUCTURE", f"{name} must be a 3-element sequence")
    return (
        _require_f64(f"{name}[0]", raw[0]),
        _require_f64(f"{name}[1]", raw[1]),
        _require_f64(f"{name}[2]", raw[2]),
    )


def _require_mode_triad(name: str, raw: Any) -> Vec3:
    if not isinstance(raw, Mapping):
        _fail("INVALID_STRUCTURE", f"{name} must be a mapping")
    return tuple(_require_f64(f"{name}.{m}", raw.get(m)) for m in _MODES)  # type: ignore[return-value]


def _require_mat3(name: str, raw: Any) -> Mat3:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 3:
        _fail("INVALID_STRUCTURE", f"{name} must be a 3x3 sequence")
    return (
        _require_vec3(f"{name}[0]", raw[0]),
        _require_vec3(f"{name}[1]", raw[1]),
        _require_vec3(f"{name}[2]", raw[2]),
    )


def _vec3_norm(v: Vec3) -> float:
    # hypot avoids the x*x overflow that sent components above ~1.34e154 to inf.
    return math.hypot(v[0], v[1], v[2])


def _vec3_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _mat3_vec3_mul(m: Mat3, v: Vec3) -> Vec3:
    return (_vec3_dot(m[0], v), _vec3_dot(m[1], v), _vec3_dot(m[2], v))


def _vec3_add_err(a: Vec3, b: Vec3, total: Vec3) -> float:
    return _vec3_norm(
        (a[0] + b[0] - total[0], a[1] + b[1] - total[1], a[2] + b[2] - total[2])
    )


def _exceeds(err: float, tol: float) -> bool:
    """Absolute tolerance check that fails closed on a non-finite residual.

    ADR-0062: tolerances are machine-precision and never widened, so ``tol``
    does not scale with operand magnitude (cancellation could otherwise hide
    residuals). A NaN/inf residual must reject, never slip past ``err > tol``.
    """
    return not (math.isfinite(err) and err <= tol)


def _require_definition_tags(bundle: Mapping[str, Any]) -> None:
    tags = bundle.get("definition_tags")
    if tags is None:
        tags = {
            "ztcf": bundle.get("ztcf_definition"),
            "zvcf": bundle.get("zvcf_definition"),
        }
    if not isinstance(tags, Mapping):
        _fail("DEFINITION_TAG_MISMATCH", "definition_tags must be a mapping")
    if (
        tags.get("ztcf") != ZTCF_DEFINITION_TAG
        or tags.get("zvcf") != ZVCF_DEFINITION_TAG
    ):
        _fail(
            "DEFINITION_TAG_MISMATCH",
            f"definition_tags must be ztcf={ZTCF_DEFINITION_TAG!r} "
            f"zvcf={ZVCF_DEFINITION_TAG!r} (ADR-0062 D2)",
        )


def _verify_timebase(raw_time: Any) -> tuple[float, ...]:
    if not isinstance(raw_time, list) or len(raw_time) != FRAME_COUNT:
        _fail("FRAME_COUNT_ERROR", f"time_s must be a list of length {FRAME_COUNT}")
    times = tuple(_require_f64(f"time_s[{i}]", v) for i, v in enumerate(raw_time))
    for i in range(FRAME_COUNT - 1):
        if times[i + 1] - times[i] <= 0.0:
            _fail("NON_MONOTONIC_TIME", f"time_s[{i + 1}] <= time_s[{i}]")
    return times


def _verify_single_frame(idx: int, raw: Any) -> _ValidatedFrame:
    if not isinstance(raw, Mapping):
        _fail("INVALID_STRUCTURE", f"frames[{idx}] must be a mapping")
    p = f"frames[{idx}]"
    # Validated for input shape/finiteness; ADR-0062 zvcf/2 does not depend on omega.
    _omega = _require_vec3(f"{p}.omega_rad_s", raw.get("omega_rad_s"))
    tangent = _require_vec3(f"{p}.tangent_unit", raw.get("tangent_unit"))
    if _exceeds(abs(_vec3_norm(tangent) - 1.0), UNIT_NORM_TOL):
        _fail("UNIT_TANGENT_ERROR", f"{p}.tangent_unit must have unit norm")

    tau_zvcf = _require_vec3(f"{p}.tau_zvcf_nm", raw.get("tau_zvcf_nm"))
    tau_err = _vec3_add_err(
        _require_vec3(f"{p}.tau_ztcf_nm", raw.get("tau_ztcf_nm")),
        tau_zvcf,
        _require_vec3(f"{p}.tau_total_nm", raw.get("tau_total_nm")),
    )
    if _exceeds(tau_err, ADDITIVITY_TOL):
        _fail("ADDITIVITY_RESIDUAL_EXCEEDED", f"{p} torque residual {tau_err}")
    # zvcf/2 is the control part H B tau: require tau_control_nm on every frame
    # and recompute both torque booking and acceleration from inputs.
    tau_control = _require_vec3(f"{p}.tau_control_nm", raw.get("tau_control_nm"))
    control_err = _vec3_norm(
        (
            tau_zvcf[0] - tau_control[0],
            tau_zvcf[1] - tau_control[1],
            tau_zvcf[2] - tau_control[2],
        )
    )
    if _exceeds(control_err, ADDITIVITY_TOL):
        _fail(
            "ZVCF_DEFINITION_MISMATCH",
            f"{p} tau_zvcf must equal tau_control_nm (zvcf/2 control part)",
        )
    control_operator = _require_mat3(
        f"{p}.control_operator", raw.get("control_operator")
    )
    expected_acc_zvcf = _mat3_vec3_mul(control_operator, tau_control)

    acc_ztcf = _require_vec3(f"{p}.accel_ztcf_m_s2", raw.get("accel_ztcf_m_s2"))
    acc_zvcf = _require_vec3(f"{p}.accel_zvcf_m_s2", raw.get("accel_zvcf_m_s2"))
    acc_control_err = _vec3_norm(
        (
            acc_zvcf[0] - expected_acc_zvcf[0],
            acc_zvcf[1] - expected_acc_zvcf[1],
            acc_zvcf[2] - expected_acc_zvcf[2],
        )
    )
    if _exceeds(acc_control_err, ADDITIVITY_TOL):
        _fail(
            "ZVCF_DEFINITION_MISMATCH",
            f"{p} accel_zvcf_m_s2 must equal control_operator @ tau_control_nm "
            f"(zvcf/2 control part)",
        )
    acc_total = _require_vec3(f"{p}.accel_total_m_s2", raw.get("accel_total_m_s2"))
    acc_err = _vec3_add_err(acc_ztcf, acc_zvcf, acc_total)
    if _exceeds(acc_err, ADDITIVITY_TOL):
        _fail("ADDITIVITY_RESIDUAL_EXCEEDED", f"{p} accel residual {acc_err}")

    at_triad = _require_mode_triad(
        f"{p}.tangential_accel_m_s2", raw.get("tangential_accel_m_s2")
    )
    accs = (acc_ztcf, acc_zvcf, acc_total)
    proj_errs = [abs(at_triad[m] - _vec3_dot(accs[m], tangent)) for m in range(3)]
    max_proj_err = max(proj_errs)
    if any(_exceeds(err, ADDITIVITY_TOL) for err in proj_errs):
        _fail("TANGENTIAL_SIGN_MISMATCH", f"{p} tangential proj err {max_proj_err}")

    dv_triad = _require_mode_triad(
        f"{p}.speed_contrib_m_s", raw.get("speed_contrib_m_s")
    )
    v_club = _require_f64(f"{p}.clubhead_speed_m_s", raw.get("clubhead_speed_m_s"))
    return _ValidatedFrame(
        at_triad, dv_triad, v_club, tangent, tau_err, acc_err, max_proj_err
    )


def _verify_speed_quadrature(
    time_s: tuple[float, ...], frames: Sequence[_ValidatedFrame]
) -> float:
    dv = [0.0, 0.0, 0.0]
    v0 = frames[0].clubhead_speed_m_s
    max_quad_err = 0.0
    for i, frame in enumerate(frames):
        if i > 0:
            dt = time_s[i] - time_s[i - 1]
            prev_at, curr_at = frames[i - 1].tangential_accel, frame.tangential_accel
            for m in range(3):
                dv[m] += 0.5 * (prev_at[m] + curr_at[m]) * dt
        for m in range(3):
            err = abs(dv[m] - frame.speed_contrib[m])
            max_quad_err = max(max_quad_err, err)
            if _exceeds(err, QUADRATURE_TOL_M_S):
                _fail(
                    "SPEED_CONTRIBUTION_MISMATCH",
                    f"frames[{i}] {_MODES[m]} quad err {err}",
                )
        if _exceeds(
            abs(
                frame.speed_contrib[0] + frame.speed_contrib[1] - frame.speed_contrib[2]
            ),
            ADDITIVITY_TOL,
        ):
            _fail("SPEED_CONTRIBUTION_MISMATCH", f"frames[{i}] speed additivity err")
        if _exceeds(
            abs((v0 + dv[2]) - frame.clubhead_speed_m_s), SPEED_CLOSURE_TOL_M_S
        ):
            _fail("SPEED_CONTRIBUTION_MISMATCH", f"frames[{i}] closure err")
    return max_quad_err


def verify_ztcf_zvcf_decomposition(
    bundle: Mapping[str, Any],
) -> ZtcfZvcfDecompositionReport:
    """Verify a 141-frame WSCG ZTCF/ZVCF decomposition bundle against AC-01..AC-06."""
    if not isinstance(bundle, Mapping):
        _fail("INVALID_STRUCTURE", "bundle must be a mapping")
    _require_definition_tags(bundle)
    time_s = _verify_timebase(bundle.get("time_s"))
    raw_frames = bundle.get("frames")
    if not isinstance(raw_frames, list) or len(raw_frames) != FRAME_COUNT:
        _fail("FRAME_COUNT_ERROR", f"frames must be a list of length {FRAME_COUNT}")

    impact_idx = bundle.get("impact_frame_index")
    if (
        isinstance(impact_idx, bool)
        or not isinstance(impact_idx, int)
        or not (1 <= impact_idx < FRAME_COUNT)
    ):
        _fail("INVALID_STRUCTURE", "impact_frame_index must be an int in [1, 140]")

    target_unit = _require_vec3("targetward_unit", bundle.get("targetward_unit"))
    if _exceeds(abs(_vec3_norm(target_unit) - 1.0), UNIT_NORM_TOL):
        _fail("UNIT_TANGENT_ERROR", "targetward_unit must have unit norm")

    frames = [_verify_single_frame(i, raw) for i, raw in enumerate(raw_frames)]
    if _vec3_dot(frames[impact_idx].tangent_unit, target_unit) <= 0.0:
        _fail(
            "IMPACT_SIGN_CONVENTION_ERROR",
            "impact tangent_unit must align with targetward_unit",
        )

    max_quad_err = _verify_speed_quadrature(time_s, frames)
    imp = frames[impact_idx]
    return ZtcfZvcfDecompositionReport(
        frame_count=FRAME_COUNT,
        impact_frame_index=impact_idx,
        max_torque_additivity_err_nm=_canon(max(f.torque_err_nm for f in frames)),
        max_accel_additivity_err_m_s2=_canon(max(f.accel_err_m_s2 for f in frames)),
        max_tangential_proj_err_m_s2=_canon(
            max(f.tangential_proj_err_m_s2 for f in frames)
        ),
        max_quadrature_err_m_s=_canon(max_quad_err),
        impact_ztcf_speed_m_s=_canon(imp.speed_contrib[0]),
        impact_zvcf_speed_m_s=_canon(imp.speed_contrib[1]),
        impact_total_speed_m_s=_canon(imp.speed_contrib[2]),
    )


def _reject_json_constant(token: str) -> Any:
    _fail("INVALID_JSON", f"non-standard JSON constant {token!r} rejected")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: verify a JSON decomposition bundle and return 0 or 2."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        sys.stderr.write("INVALID_ARGS: expected exactly one <bundle.json> path\n")
        return 2
    try:
        payload = json.loads(
            Path(args[0]).read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
        verify_ztcf_zvcf_decomposition(payload)
    except WscgDecompositionError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"INVALID_JSON: {exc}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
