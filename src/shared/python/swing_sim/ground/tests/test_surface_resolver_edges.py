"""Exact edge and overlay cases for the planar resolver in GROUND_SKID_ROLL."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import pytest

from shared.python.swing_sim.ground import (
    PlanarSurfaceDomain,
    PlanarSurfaceRegion,
    SurfaceKinematicSegment,
    SurfaceResolver,
)

from ._support import _request, _surface


def _strip(lower: float, upper: float) -> PlanarSurfaceDomain:
    # The intrinsic coordinate is z - 5, independent of downrange motion.
    return PlanarSurfaceDomain(_surface(), (2, 0, 5), (0, 0, 1), lower, upper)


def test_reversal_skips_inward_start_and_tangent_then_exits_at_step_end() -> None:
    """s(t) = 1 + 2t - t² touches 2 at t = 1 and exits through 1 at t = 2."""
    path = SurfaceKinematicSegment((2, 0.02135, 6), (4, 0, 2), (0, 0, -2), 2)
    resolver = SurfaceResolver(_strip(1, 2))
    assert resolver.first_crossing(replace(path, duration_s=1.5)) is None
    crossing = resolver.first_crossing(path)
    assert crossing is not None
    assert crossing.time_offset_s == 2
    assert crossing.boundary_coordinate_m == 1
    assert crossing.position_m == (10.0, 0.02135, 6.0)
    # Touching an overlay at the turning point never enters its interior.
    apron = PlanarSurfaceRegion("apron", _strip(2, 3), 1)
    assert SurfaceResolver(_strip(0, 4), (apron,)).first_transition(path, None) is None


def test_reverse_exit_reveals_next_material_and_ignores_shadowed_boundary() -> None:
    """At s = 1 the outgoing side belongs to the outer overlay."""
    rough = replace(_surface(), surface_id="rough", grass_height_m=0.05)
    outer = PlanarSurfaceRegion("outer", replace(_strip(0, 4), surface=rough), 2)
    inner = PlanarSurfaceRegion("inner", _strip(1, 3), 3)
    hidden = PlanarSurfaceRegion("hidden", _strip(1.5, 2.5), 1)
    resolver = SurfaceResolver(_strip(-1, 5), (hidden, inner, outer))
    path = SurfaceKinematicSegment((2, 0.02135, 7), (4, 0, -2), (0, 0, 0), 1)
    transition = resolver.first_transition(path, "inner")
    assert transition is not None
    assert transition.time_offset_s == 0.5
    assert transition.position_m == (4.0, 0.02135, 6.0)
    assert resolver.region_at(transition.position_m) == inner
    assert transition.from_region_id == "inner"
    assert transition.to_region_id == "outer"
    assert transition.to_surface == rough


def test_overlay_and_handoff_ownership_fail_closed() -> None:
    """A strip must be contained and cannot own the initial skid handoff."""
    base = _strip(0, 5)
    apron = PlanarSurfaceRegion("apron", _strip(1, 2), 1)
    with pytest.raises(ValueError, match="lower bound"):
        SurfaceResolver(base, (replace(apron, domain=_strip(-1, 1)),))
    with pytest.raises(ValueError, match="region_id"):
        SurfaceResolver(base, (apron, replace(apron, precedence=2)))
    with pytest.raises(ValueError, match="precedence"):
        SurfaceResolver(base, (apron, replace(apron, region_id="other")))
    resolver = SurfaceResolver(base, (apron,))
    with pytest.raises(ValueError, match="handoff"):
        resolver.validate_handoff((2, 0.02135, 6))
    path = SurfaceKinematicSegment((2, 0.02135, 4), (0, 0, 1), (0, 0, 0), 1)
    with pytest.raises(ValueError, match="inside"):
        resolver.first_transition(path, None)
    with pytest.raises(ValueError, match="unknown active region"):
        resolver.first_transition(
            replace(path, start_position_m=(2, 0.02135, 5)), "lost"
        )


def test_region_cap_allows_4096_distinct_overlays() -> None:
    """The documented v1 region budget is inclusive."""
    domain = _strip(0, 1)
    regions = tuple(PlanarSurfaceRegion(str(i), domain, i) for i in range(4097))
    assert SurfaceResolver(domain, regions[:-1]).regions == regions[:-1]
    with pytest.raises(ValueError, match="4096"):
        SurfaceResolver(domain, regions)


def test_resolver_requires_matching_motion_and_typed_inputs() -> None:
    """Do not accept a different plane velocity or silently coerce records."""
    moving = replace(_surface(), surface_velocity_m_s=(1, 0, 0))
    domain = _strip(0, 1)
    resolver = SurfaceResolver(replace(domain, surface=moving))
    with pytest.raises(ValueError, match="surface velocity"):
        resolver.validate_request(_request())
    with pytest.raises(ValueError, match="exact planar surface domain"):
        SurfaceResolver(cast(Any, moving))
    with pytest.raises(ValueError, match="exact planar surface regions"):
        SurfaceResolver(domain, (cast(Any, domain),))
    with pytest.raises(ValueError, match="exact ground request"):
        resolver.validate_request(cast(Any, _request().to_dict()))
    with pytest.raises(ValueError, match="exact kinematic segment"):
        resolver.first_crossing(cast(Any, _request().last_separated_state))
    with pytest.raises(ValueError, match="exact kinematic segment"):
        resolver.first_transition(cast(Any, _request().last_separated_state), None)
