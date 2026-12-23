"""Viewport audit gate for the moving-ISA explainer (#6391); -O-safe.

Split from ``moving_isa_explainer_contract`` because the gate is a presentation
check: it compares the labels and units a snapshot claims, with no numerical
dependency on the twist decomposition. Keeping it apart leaves each module one
responsibility, and both inside the AGENTS.md file-size budget.
"""

from __future__ import annotations

from dataclasses import dataclass

from .moving_isa_explainer_contract import (
    AMBER_THREAD_LABEL,
    COM_REFERENCE_LABEL,
    LEAD_UNIT,
    PITCH_UNIT,
    _require,
)


@dataclass(frozen=True, slots=True)
class ViewportAuditSnapshot:
    width_px: int
    height_px: int
    has_horizontal_overflow: bool
    reference_label: str
    pitch_unit: str
    lead_unit: str
    isa_fha_separated: bool
    real_tracer_first: bool
    amber_thread_optional: bool
    amber_thread_label: str


def _check_snapshot(
    name: str, snap: ViewportAuditSnapshot, *, is_desktop: bool
) -> None:
    _require(
        isinstance(snap, ViewportAuditSnapshot),
        "INVALID_SNAPSHOT",
        f"{name} must be a ViewportAuditSnapshot",
    )
    for field in ("width_px", "height_px"):
        val = getattr(snap, field)
        _require(
            isinstance(val, int) and not isinstance(val, bool) and val > 0,
            "OUT_OF_RANGE",
            f"{name}.{field} must be a positive int",
        )
    size_ok = (
        snap.width_px >= 1280
        if is_desktop
        else ((snap.width_px, snap.height_px) == (390, 844))
    )
    checks = [
        (size_ok, "OUT_OF_RANGE", "viewport size mismatch"),
        (snap.has_horizontal_overflow is False, "OVERFLOW", "horizontal overflow"),
        (snap.reference_label == COM_REFERENCE_LABEL, "UI_CONTRACT", "reference"),
        (snap.pitch_unit == PITCH_UNIT, "UI_CONTRACT", "pitch unit must be m/rad"),
        (snap.lead_unit == LEAD_UNIT, "UI_CONTRACT", "lead unit must be m/turn"),
        (snap.isa_fha_separated is True, "UI_CONTRACT", "ISA/FHA separated"),
        (snap.real_tracer_first is True, "UI_CONTRACT", "real tracer first"),
        (snap.amber_thread_optional is True, "UI_CONTRACT", "amber thread optional"),
        (snap.amber_thread_label == AMBER_THREAD_LABEL, "UI_CONTRACT", "amber label"),
    ]
    for cond, code, msg in checks:
        _require(cond, code, f"{name}: {msg}")


def verify_explainer_ui_contract(
    desktop: ViewportAuditSnapshot, mobile: ViewportAuditSnapshot
) -> bool:
    _check_snapshot("desktop", desktop, is_desktop=True)
    _check_snapshot("mobile", mobile, is_desktop=False)
    return True
