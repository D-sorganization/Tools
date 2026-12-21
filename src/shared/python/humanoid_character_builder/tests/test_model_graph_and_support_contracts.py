"""Wave-2 findings on ``core/model.py`` (Tools #6206).

* A cyclic joint graph made ``get_global_transforms`` loop forever.
* A NaN point was classified as inside the support polygon with an infinite
  stability margin, because every NaN cross product compares false.
"""

from __future__ import annotations

import pytest
from humanoid_character_builder.core.model import (
    GeneratedJoint,
    GeneratedLink,
    HumanoidModel,
    SupportPolygon,
)
from humanoid_character_builder.mesh.inertia_calculator import InertiaResult
from humanoid_character_builder.validation.physics_validator import PhysicsValidator
from scipy.spatial import QhullError

NAN = float("nan")
SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
FOOT_BOX = {"type": "box", "size": (0.3, 0.1, 0.05)}


def _link(name: str, mass: float = 1.0) -> GeneratedLink:
    return GeneratedLink(
        name=name,
        mass=mass,
        inertia=InertiaResult.create_default(1.0),
        visual_geometry=FOOT_BOX if "foot" in name else {},
        collision_geometry=None,
        origin_xyz=(0.0, 0.0, 0.0),
        origin_rpy=(0.0, 0.0, 0.0),
    )


def _joint(parent: str, child: str, xyz: tuple[float, float, float]) -> GeneratedJoint:
    zero, z_axis = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    name = f"{parent}_to_{child}"
    return GeneratedJoint(name, "fixed", parent, child, xyz, zero, z_axis, None, {})


def _model(edges: list[tuple[str, str]], mass: float = 1.0) -> HumanoidModel:
    names = {name for edge in edges for name in edge}
    links = {name: _link(name, mass) for name in names}
    joints = [_joint(p, c, (0.1 * i, 0.0, -0.5)) for i, (p, c) in enumerate(edges)]
    return HumanoidModel(links, joints, root_link_name="pelvis")


@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    "edges",
    [
        [("pelvis", "thigh"), ("thigh", "pelvis")],
        [("pelvis", "thigh"), ("thigh", "shin"), ("shin", "thigh")],
        [("pelvis", "a"), ("pelvis", "b"), ("a", "shin"), ("b", "shin")],
    ],
    ids=["two_cycle", "three_cycle", "two_parents"],
)
def test_non_tree_joint_graph_fails_fast(edges: list[tuple[str, str]]) -> None:
    model = _model(edges)

    with pytest.raises(ValueError, match="not a tree"):
        model.get_global_transforms()
    with pytest.raises(ValueError, match="not a tree"):
        model.compute_center_of_mass()


def test_tree_joint_graph_still_resolves() -> None:
    model = _model([("pelvis", "left_foot"), ("pelvis", "right_foot")])

    assert set(model.get_global_transforms()) == {"pelvis", "left_foot", "right_foot"}


@pytest.mark.parametrize("point", [(NAN, 0.5), (0.5, NAN), (float("inf"), 0.5)])
def test_non_finite_point_is_never_supported(point: tuple[float, float]) -> None:
    polygon = SupportPolygon(SQUARE)

    with pytest.raises(ValueError, match="point must be finite"):
        polygon.contains(point)
    with pytest.raises(ValueError, match="point must be finite"):
        polygon.distance_to_edge(point)


def test_non_finite_vertices_are_rejected() -> None:
    with pytest.raises(ValueError, match="vertices must be finite"):
        SupportPolygon([(0.0, 0.0), (1.0, 0.0), (NAN, 1.0)])


@pytest.mark.parametrize(
    "vertices",
    [
        [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
        [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
        [(1e6, 1e6), (2e6, 1e6), (3e6, 1e6)],
        [(0.0, 0.0), (1.0, 0.0), (0.5, 2e-12)],
    ],
    ids=["collinear", "coincident", "far_from_origin", "at_degenerate_threshold"],
)
def test_degenerate_polygon_supports_nothing(
    vertices: list[tuple[float, float]],
) -> None:
    polygon = SupportPolygon(vertices)
    probe = vertices[0]

    assert polygon.contains(probe) is False
    assert polygon.distance_to_edge(probe) == -1.0


def test_degenerate_rule_is_translation_invariant_and_keeps_winding() -> None:
    translated_square = [(x + 1000.0, y - 500.0) for x, y in SQUARE]
    clockwise_square = list(reversed(SQUARE))

    assert SupportPolygon(translated_square).contains((1000.5, -499.5))
    assert SupportPolygon(clockwise_square).contains((0.5, 0.5))
    assert SupportPolygon([(0.0, 0.0), (1.0, 0.0), (0.5, 1e-6)]).contains((0.5, 1e-7))


@pytest.mark.parametrize(
    "vertex",
    [(True, 0.0), (0.0, False), ("1.0", 0.0), (None, 0.0), (1j, 0.0)],
    ids=["bool_x", "bool_y", "str_x", "none_x", "complex_x"],
)
def test_non_real_vertices_are_rejected_with_type_error(
    vertex: tuple[object, object],
) -> None:
    with pytest.raises(TypeError):
        SupportPolygon([(0.0, 0.0), (1.0, 0.0), vertex])


def test_bool_query_point_is_rejected_with_type_error() -> None:
    with pytest.raises(TypeError):
        SupportPolygon(SQUARE).contains((True, 0.5))


def test_collinear_points_fall_back_to_raw_polygon() -> None:
    model = _model([("pelvis", "left_foot")])
    points = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]

    polygon = model._create_support_polygon_from_points(points)

    assert list(polygon.vertices) == points
    assert polygon.contains((1.0, 0.0)) is False
    assert polygon.distance_to_edge((1.0, 0.0)) == -1.0


def test_finite_queries_keep_their_meaning() -> None:
    polygon = SupportPolygon(SQUARE)

    assert polygon.contains((0.5, 0.5))
    assert polygon.distance_to_edge((0.5, 0.25)) == pytest.approx(0.25)
    assert polygon.distance_to_edge((2.0, 2.0)) == -1.0


def test_nan_mass_model_is_not_reported_stable() -> None:
    model = _model([("pelvis", "left_foot"), ("pelvis", "right_foot")], mass=NAN)

    with pytest.raises(ValueError, match="finite"):
        PhysicsValidator().check_static_stability(model)


def test_flat_simplex_on_nondegenerate_points_is_not_swallowed() -> None:
    """QH6154 on a genuinely 2-D set must raise, not return raw points (#6471)."""
    model = _model([("pelvis", "left_foot")])
    big = 1e200
    points = [(0.0, 0.0), (big, 0.0), (big, big), (0.0, big), (1e-200, 1e-200)]

    try:
        polygon = model._create_support_polygon_from_points(points)
    except QhullError:
        return
    for query in [(1e199, 9e199), (5e199, 9.5e199), (9.5e199, 5e199)]:
        assert polygon.contains(query)
        assert polygon.distance_to_edge(query) != float("inf")


def test_collinear_points_at_extreme_scale_still_fall_back() -> None:
    model = _model([("pelvis", "left_foot")])
    points = [(0.0, 0.0), (1e160, 1e160), (2e160, 2e160), (5e159, 5e159)]

    polygon = model._create_support_polygon_from_points(points)

    assert list(polygon.vertices) == points
    assert polygon.contains((1e160, 1e160)) is False
