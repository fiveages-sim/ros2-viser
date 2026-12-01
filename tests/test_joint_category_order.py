"""Joint sliders follow the controller list order from categorized state."""

from __future__ import annotations

import pytest

pytest.importorskip("viser", reason="joint panel imports viser")
pytest.importorskip(
    "arms_ros2_control_msgs", reason="needs a sourced ROS workspace"
)

from ros2_viser.panels.joint_panel import JointPanel  # noqa: E402


class _Arm:
    def __init__(self):
        self.sent = None

    def send_joint_positions(self, positions):
        self.sent = list(positions)


class _Interface:
    def __init__(self):
        self.head_joint_controller_pub = object()
        self.body_joint_controller_pub = object()
        self.left_hand_joint_controller_pub = None
        self.right_hand_joint_controller_pub = None
        self.left_arm_handler = _Arm()
        self.right_arm_handler = _Arm()
        self.body_sent = None
        self.head_sent = None
        self._body_target = None

    def send_body_joint_positions(self, positions):
        self.body_sent = list(positions)

    def send_head_joint_positions(self, positions):
        self.head_sent = list(positions)

    def get_body_current_target(self):
        return None if self._body_target is None else list(self._body_target)

    def get_robot_description(self):
        return None


def _panel():
    interface = _Interface()
    panel = JointPanel(None, interface)
    # Controller joints order is yaw then pitch. Alphabetical order is the reverse.
    panel._initialize_joints_from_categorized(
        {
            "body": {
                "names": ["torso_yaw", "torso_pitch"],
                "positions": [0.1, 0.2],
            },
            "head": {
                "names": ["camera_tilt", "camera_pan"],
                "positions": [0.3, 0.4],
            },
            "left_arm": {
                "names": ["shoulder_roll", "shoulder_pitch"],
                "positions": [0.5, 0.6],
            },
            "other": {
                "names": ["body_extra"],
                "positions": [9.0],
            },
        }
    )
    panel._current_fsm_state = 4
    return panel, interface


def test_sliders_and_commands_keep_controller_joint_order():
    panel, interface = _panel()

    assert panel._category_to_joints["body"] == ["torso_yaw", "torso_pitch"]
    assert panel._category_to_joints["head"] == ["camera_tilt", "camera_pan"]
    assert panel._category_to_joints["left"] == ["shoulder_roll", "shoulder_pitch"]
    assert "body_extra" not in panel._joint_to_category

    panel._current_category = "body"
    panel._publish_joint_positions()
    assert interface.body_sent == [0.1, 0.2]

    panel._current_category = "head"
    panel._publish_joint_positions()
    assert interface.head_sent == [0.3, 0.4]

    panel._current_category = "left"
    panel._publish_joint_positions()
    assert interface.left_arm_handler.sent == [0.5, 0.6]


def test_body_feedback_with_a_different_length_is_ignored():
    panel, interface = _panel()
    interface._body_target = [1.0, 2.0, 3.0]

    panel._update_body_current_target_from_interface()

    assert panel._joint_positions["torso_yaw"] == 0.1
    assert panel._joint_positions["torso_pitch"] == 0.2

    interface._body_target = [1.5, 2.5]
    panel._update_body_current_target_from_interface()

    assert panel._joint_positions["torso_yaw"] == 1.5
    assert panel._joint_positions["torso_pitch"] == 2.5
