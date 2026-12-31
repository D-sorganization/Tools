"""Copy operations on the editor's per-instance, in-memory model data."""

from __future__ import annotations

from typing import Any

import pytest

from shared.python.model_generation.editor import FrankensteinEditor

pytestmark = pytest.mark.unit

_SOURCE = """<robot name="bench">
  <material name="paint"><color rgba="0.2 0.4 0.6 1"/></material>
  <link name="frame"/>
  <link name="arm"><visual><geometry><sphere radius="0.1"/></geometry>
    <material name="paint"/></visual></link>
  <link name="tip"><visual><geometry><box size="0.1 0.2 0.3"/></geometry>
    <material name="paint"/></visual></link>
  <link name="pad"/>
  <joint name="mount" type="fixed"><parent link="frame"/><child link="arm"/></joint>
  <joint name="tool" type="fixed"><parent link="arm"/><child link="tip"/></joint>
  <joint name="seat" type="fixed"><parent link="frame"/><child link="pad"/></joint>
</robot>"""


def test_subtree_snapshot_includes_incoming_joint_and_deduplicates_material() -> None:
    """Preserve the chosen branch, its boundary joint and one shared color."""
    editor = FrankensteinEditor()
    source = editor.load_model("source", _SOURCE)
    target = editor.create_model("target")
    assert editor.copy_subtree("source", "arm")
    assert editor.get_clipboard_info() == {
        "empty": False,
        "type": "subtree",
        "link_count": 2,
        "joint_count": 2,
        "material_count": 1,
        "link_names": ["arm", "tip"],
    }
    # A copy must survive changes to both the source graph and its material.
    source.materials["paint"].color = (0.0, 0.0, 0.0, 1.0)
    tip = source.get_link("tip")
    assert tip is not None
    tip.name = "detached"
    next(j for j in source.joints if j.name == "tool").child = "detached"
    assert editor.unload_model("source")
    assert editor.paste("target", attach_to="base_link") == ["arm", "tip"]
    assert {(j.parent, j.child) for j in target.joints} == {
        ("base_link", "arm"),
        ("arm", "tip"),
    }
    paint = target.materials["paint"]
    assert paint.color == (0.2, 0.4, 0.6, 1.0)


def test_link_options_and_full_root_replace_the_previous_selection() -> None:
    """A root has no incoming edge and a detached link keeps its material."""
    editor = FrankensteinEditor()
    editor.load_model("source", _SOURCE)
    assert editor.copy_link("source", "arm", include_joint=False)
    info = editor.get_clipboard_info()
    assert (info["joint_count"], info["material_count"]) == (0, 1)
    assert editor.copy_link("source", "frame")
    assert editor.get_clipboard_info()["joint_count"] == 0
    assert editor.copy_subtree("source", "frame")
    whole = editor.get_clipboard_info()
    assert (whole["link_count"], whole["joint_count"]) == (4, 3)
    assert FrankensteinEditor().get_clipboard_info() == {"empty": True}
    editor.clear_clipboard()
    assert editor.get_clipboard_info() == {"empty": True}


def test_material_only_copy_is_independent_of_source_and_link_data() -> None:
    """Paste the saved definition without introducing links or joints."""
    editor = FrankensteinEditor()
    source = editor.load_model("source", _SOURCE)
    target = editor.create_model("target")
    assert editor.copy_material("source", "paint")
    source.materials["paint"].color = (1.0, 1.0, 1.0, 1.0)
    assert editor.get_clipboard_info()["type"] == "material"
    assert editor.paste("target", prefix="new_") == []
    assert target.materials["new_paint"].color == (0.2, 0.4, 0.6, 1.0)
    assert len(target.links) == 1 and not target.joints


def test_failed_lookups_do_not_discard_a_previous_copy() -> None:
    """A missing model, link or material leaves the pending selection intact."""
    editor = FrankensteinEditor()
    editor.load_model("source", _SOURCE)
    assert editor.copy_link("source", "arm")
    saved = editor.get_clipboard_info()
    missing: Any = None
    for operation in (editor.copy_link, editor.copy_subtree, editor.copy_material):
        assert not operation("unknown", "part")
        with pytest.raises(ValueError, match="model_id"):
            operation(missing, "part")
    assert not editor.copy_link("source", "absent")
    assert not editor.copy_material("source", "absent")
    assert editor.get_clipboard_info() == saved
