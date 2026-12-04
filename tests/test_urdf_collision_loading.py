"""Collision meshes are loaded lazily (startup speed) without losing the toggle.

The URDF parser can skip collision mesh I/O; the checkbox visibility is decided
from the URDF collision *geometry*, and meshes are parsed on first toggle.
"""

from __future__ import annotations

from ros2_viser.config import ROS2ViserConfig
from ros2_viser.visualizer import ROS2ViserVisualizer

URDF = """<?xml version="1.0"?>
<robot name="lazy">
  <link name="base_link">
    <visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual>
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
  </link>
</robot>
"""


def _visualizer(load_collision_meshes: bool) -> ROS2ViserVisualizer:
    return ROS2ViserVisualizer(
        ROS2ViserConfig(load_collision_meshes=load_collision_meshes)
    )


def test_default_skips_collision_mesh_parse_but_keeps_geometry_flag():
    visualizer = _visualizer(False)
    urdf, *_ = visualizer._load_urdf_model(URDF)
    assert urdf.collision_scene is None
    assert visualizer._urdf_has_collision_geometry(urdf) is True


def test_collision_meshes_can_be_loaded_explicitly():
    visualizer = _visualizer(False)
    urdf, *_ = visualizer._load_urdf_model(URDF, load_collision_meshes=True)
    assert urdf.collision_scene is not None
    assert visualizer._urdf_has_collision_geometry(urdf) is True


def test_config_default_is_lazy():
    assert ROS2ViserConfig().load_collision_meshes is False
