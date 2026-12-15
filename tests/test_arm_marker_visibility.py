"""In OCS2 mode a disabled arm must lose its interactive marker.

Regression context: the WBC panel can disable one arm, but the draggable
end-effector marker stayed visible and kept publishing poses for that arm.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

msgs = pytest.importorskip(
    "arms_ros2_control_msgs.msg", reason="needs a sourced ROS workspace"
)
WbcCurrentState = msgs.WbcCurrentState

from ros2_viser.end_effector_marker import EndEffectorMarkerManager  # noqa: E402

ENABLED = WbcCurrentState.ARM_ENABLED
DISABLED = WbcCurrentState.ARM_DISABLED


def _state(left: int = ENABLED, right: int = ENABLED):
    return SimpleNamespace(
        left_arm_state=left,
        right_arm_state=right,
        bimanual_state=WbcCurrentState.BIMANUAL_INDEPENDENT,
        body_state=WbcCurrentState.BODY_FREE,
        head_state=WbcCurrentState.HEAD_DISABLED,
    )


def _manager(state=_state()):
    mgr = object.__new__(EndEffectorMarkerManager)
    mgr._left_ee_marker = SimpleNamespace(visible=False)
    mgr._right_ee_marker = SimpleNamespace(visible=False)
    mgr._body_marker = None
    mgr._head_marker = None
    mgr._last_arm_marker_visible = None
    mgr.ros2_interface = SimpleNamespace(wbc_state=state, is_connected=True)
    return mgr


def _visibility(mgr) -> tuple[bool, bool]:
    return mgr._left_ee_marker.visible, mgr._right_ee_marker.visible


def test_both_arms_enabled_show_both_markers():
    mgr = _manager()
    mgr._update_marker_visibility(True, show_body=False, show_head=False)
    assert _visibility(mgr) == (True, True)


def test_disabled_left_arm_hides_left_marker_only():
    mgr = _manager(_state(left=DISABLED))
    mgr._update_marker_visibility(True, show_body=False, show_head=False)
    assert _visibility(mgr) == (False, True)


def test_disabled_right_arm_hides_right_marker_only():
    mgr = _manager(_state(right=DISABLED))
    mgr._update_marker_visibility(True, show_body=False, show_head=False)
    assert _visibility(mgr) == (True, False)


def test_both_arms_disabled_hide_both_markers():
    mgr = _manager(_state(left=DISABLED, right=DISABLED))
    mgr._update_marker_visibility(True, show_body=False, show_head=False)
    assert _visibility(mgr) == (False, False)


def test_markers_follow_state_transitions():
    mgr = _manager()
    mgr._update_marker_visibility(True, show_body=False, show_head=False)
    assert _visibility(mgr) == (True, True)

    mgr.ros2_interface.wbc_state = _state(left=DISABLED)
    mgr._update_marker_visibility(True, show_body=False, show_head=False)
    assert _visibility(mgr) == (False, True)

    mgr.ros2_interface.wbc_state = _state()
    mgr._update_marker_visibility(True, show_body=False, show_head=False)
    assert _visibility(mgr) == (True, True)


def test_outside_ocs2_markers_stay_hidden():
    mgr = _manager()
    mgr._update_marker_visibility(False, show_body=False, show_head=False)
    assert _visibility(mgr) == (False, False)


def test_markers_visible_when_wbc_state_is_unknown():
    """Before the first current_state message, hiding would just flicker."""
    mgr = _manager(state=None)
    mgr._update_marker_visibility(True, show_body=False, show_head=False)
    assert _visibility(mgr) == (True, True)


def test_arm_marker_enabled_reads_wbc_state():
    mgr = _manager(_state(left=ENABLED, right=DISABLED))
    assert mgr._arm_marker_enabled("left") is True
    assert mgr._arm_marker_enabled("right") is False

    mgr.ros2_interface.wbc_state = None
    assert mgr._arm_marker_enabled("left") is True
    assert mgr._arm_marker_enabled("right") is True


def test_disabled_arm_target_axes_are_hidden_without_querying_the_handler():
    mgr = _manager(_state(left=DISABLED))
    mgr._show_current_target_axes = True
    mgr._left_current_target_axes = SimpleNamespace(visible=True)
    mgr._right_current_target_axes = SimpleNamespace(visible=True)
    mgr._last_left_current_target_display = None
    mgr._last_right_current_target_display = None

    def _must_not_be_called():
        raise AssertionError("disabled arm marker must not be queried")

    mgr.ros2_interface.left_arm_handler = SimpleNamespace(
        get_target_pose=_must_not_be_called,
        get_frame_id=lambda: "base",
    )
    mgr.ros2_interface.right_arm_handler = SimpleNamespace(
        get_target_pose=lambda: None,
        get_frame_id=lambda: "base",
    )

    mgr._update_current_target_axes()

    assert mgr._left_current_target_axes.visible is False


def test_base_marker_visibility_and_planar_projection():
    import math
    from ros2_viser.end_effector_marker import _project_pose_to_planar

    pos, wxyz = _project_pose_to_planar(
        (1.25, -0.5, 0.8),
        (math.cos(0.35), 0.1, -0.2, math.sin(0.35)),
    )
    assert pos == pytest.approx((1.25, -0.5, 0.0))
    assert wxyz[1] == 0.0 and wxyz[2] == 0.0

    sent_stamped: list[tuple[str, object]] = []
    sent_raw: list[object] = []

    mgr = object.__new__(EndEffectorMarkerManager)
    mgr._left_ee_marker = None
    mgr._right_ee_marker = None
    mgr._body_marker = None
    mgr._head_marker = None
    mgr._base_marker = SimpleNamespace(visible=False)
    mgr._last_arm_marker_visible = None
    mgr._visualization_frame = ""
    mgr._urdf_root_link = "world"
    mgr._base_frame_id = "world"
    mgr._marker_base_frame = "world"
    mgr._is_sending = False
    mgr._pending_left_pose = None
    mgr._pending_right_pose = None
    mgr._pending_body_pose = None
    mgr._pending_head_pose = None
    mgr._pending_base_pose = None

    state = SimpleNamespace(
        left_arm_state=ENABLED,
        right_arm_state=ENABLED,
        bimanual_state=WbcCurrentState.BIMANUAL_INDEPENDENT,
        body_state=WbcCurrentState.BODY_FREE,
        head_state=WbcCurrentState.HEAD_DISABLED,
        base_state=WbcCurrentState.BASE_TRACKING,
    )
    cap = SimpleNamespace(
        has_mobile_base=True,
        base_tracking_enabled=True,
        head_tracking_ee_enabled=False,
    )
    mgr.ros2_interface = SimpleNamespace(
        is_connected=True,
        is_wbc=True,
        wbc_state=state,
        wbc_capability=cap,
        get_fsm_state=lambda: 3,
        send_base_target_stamped=lambda f, p: sent_stamped.append((f, p)),
        send_base_target=lambda p: sent_raw.append(p),
    )

    assert mgr._should_show_base_marker() is True
    mgr._update_marker_visibility(True)
    assert mgr._base_marker.visible is True

    state.base_state = WbcCurrentState.BASE_LOCKED
    assert mgr._should_show_base_marker() is False
    mgr._update_marker_visibility(True)
    assert mgr._base_marker.visible is False

    # Sending in single-shot and continuous modes projects to XY plane + yaw.
    state.base_state = WbcCurrentState.BASE_TRACKING
    yaw = math.pi / 3.0
    pose_tuple = ((2.0, -1.0, 0.9), (math.cos(yaw / 2.0), 0.1, -0.1, math.sin(yaw / 2.0)))
    mgr._send_pose_command("base", pose_tuple, use_stamped=False)
    assert len(sent_raw) == 1
    assert sent_raw[0].position.z == 0.0
    assert sent_raw[0].orientation.x == 0.0 and sent_raw[0].orientation.y == 0.0

    mgr._pending_base_pose = pose_tuple
    mgr.on_send_button_clicked()
    assert mgr._pending_base_pose is None
    assert len(sent_stamped) == 1
    assert sent_stamped[0][0] == "world"
    assert sent_stamped[0][1].position.x == pytest.approx(2.0)
    assert sent_stamped[0][1].position.z == 0.0


def test_update_self_heals_missing_arm_marker_and_drops_unsupported_base_marker():
    mgr = object.__new__(EndEffectorMarkerManager)
    mgr.config = SimpleNamespace(enable_end_effector_marker=True, marker_scale=0.15)
    mgr.server = None
    mgr._initialized = True
    mgr._left_ee_marker = SimpleNamespace(visible=False)
    mgr._right_ee_marker = None
    mgr._body_marker = None
    mgr._head_marker = None
    removed: list[object] = []

    class _BaseHandle:
        def __init__(self):
            self.visible = False

        def remove(self):
            removed.append(self)

    base_handle = _BaseHandle()
    mgr._base_marker = base_handle
    mgr._base_marker_holonomic = True
    mgr._last_base_marker_pose = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    mgr._left_current_target_axes = None
    mgr._right_current_target_axes = None
    mgr._base_current_target_axes = None
    mgr._show_current_target_axes = False
    mgr._last_fsm_mode = False
    mgr._last_body_tracking = False
    mgr._last_head_tracking = False
    mgr._last_base_tracking = False
    mgr._last_arm_marker_visible = None
    mgr._marker_publish_mode_dropdown = None
    mgr._send_marker_pose_button = None
    mgr._marker_base_frame = "base_footprint"
    mgr._urdf_root_link = "base_footprint"
    mgr._visualization_frame = "world"
    mgr._left_frame_id = "base_footprint"
    mgr._right_frame_id = "base_footprint"
    mgr._body_frame_id = "base_footprint"
    mgr._head_frame_id = "base_footprint"
    mgr._base_frame_id = "world"

    mgr.ros2_interface = SimpleNamespace(
        is_connected=True,
        is_wbc=True,
        left_arm_handler=SimpleNamespace(get_frame_id=lambda: "base_footprint"),
        right_arm_handler=SimpleNamespace(get_frame_id=lambda: "base_footprint"),
        wbc_state=_state(),
        wbc_capability=SimpleNamespace(
            has_mobile_base=False,
            base_tracking_enabled=False,
            has_holonomic_base=False,
            head_tracking_ee_enabled=True,
        ),
        get_fsm_state=lambda: 2,
        body_current_target_pose_frame_id=None,
        body_current_pose_frame_id=None,
        head_current_target_pose_frame_id=None,
        base_current_target_pose_frame_id=None,
    )

    inited_arms: list[str] = []
    base_inits: list[bool] = []
    mgr._init_single_ee_marker = lambda arm: (
        inited_arms.append(arm),
        setattr(mgr, f"_{arm}_ee_marker", SimpleNamespace(visible=False)),
    )
    mgr._init_base_marker = lambda: base_inits.append(True)

    mgr.update()

    assert inited_arms == ["right"]
    assert mgr._right_ee_marker is not None
    assert removed == [base_handle]
    assert mgr._base_marker is None
    assert base_inits == []
