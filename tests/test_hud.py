"""RViz-parity HUD rendering (data formatting, gating and colours)."""

from __future__ import annotations

import time
from types import SimpleNamespace

from ros2_viser.hud import (
    GREEN,
    MUTED,
    RED,
    YELLOW,
    ErrorHudTelemetry,
    SessionHud,
    TeleopHudTelemetry,
    _JoySample,
    _Sample,
    _TeleopSample,
    _position_error_mm,
    _quat_angle_deg,
    _sparkline,
    _value_color,
)

import math


def _pose(x: float = 0.0, frame: str = "world", yaw_deg: float = 0.0):
    half = math.radians(yaw_deg) / 2.0
    return SimpleNamespace(
        header=SimpleNamespace(frame_id=frame),
        pose=SimpleNamespace(
            position=SimpleNamespace(x=x, y=0.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=math.sin(half), w=math.cos(half)),
        ),
    )


class _FakeInterface:
    def __init__(self, fsm: int = 3, wbc=None):
        self._fsm = fsm
        self.wbc_state = wbc
        self.robot_node = None

    def get_fsm_state(self) -> int:
        return self._fsm


def _wbc(left=1, right=1, body=2, head=1):
    return SimpleNamespace(
        left_arm_state=left,
        right_arm_state=right,
        body_state=body,
        head_state=head,
    )


def test_value_colour_thresholds_match_rviz():
    assert _value_color(3.0, 5.0, 20.0) == GREEN
    assert _value_color(12.0, 5.0, 20.0) == YELLOW
    assert _value_color(25.0, 5.0, 20.0) == RED
    assert _value_color(None, 5.0, 20.0) == MUTED


def test_pose_errors_match_rviz_formulas():
    assert abs(_position_error_mm(_pose(0.0), _pose(0.004)) - 4.0) < 1e-6
    assert _quat_angle_deg((0, 0, 0, 1), (0, 0, 0, 1)) == 0.0
    assert abs(_quat_angle_deg((0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)),
                               (0, 0, 0, 1)) - 90.0) < 1e-6


def test_sparkline_is_plain_unicode_text():
    line = _sparkline([0.0, 1.0, None], 2.0, GREEN)
    assert "▁" in line and "rv-hud-green" in line
    assert "<svg" not in line


def _error_telemetry(iface, *, pos_mm: float = 4.0, stale: bool = False):
    telemetry = ErrorHudTelemetry(iface)
    now = time.monotonic() - (5.0 if stale else 0.0)
    telemetry._samples[(0, 0)] = _Sample(pose=_pose(0.0), received=now, valid=True)
    telemetry._samples[(0, 1)] = _Sample(pose=_pose(pos_mm / 1000.0), received=now, valid=True)
    telemetry._mpc = SimpleNamespace(solve_ms=2.5, period_ms=3.0, received=now, valid=True)
    return telemetry


def test_error_hud_hidden_outside_ocs2():
    telemetry = _error_telemetry(_FakeInterface(fsm=2), pos_mm=4.0)
    markdown, visible = telemetry.render()
    assert visible is False
    assert markdown == ""


def test_error_hud_renders_coloured_values_in_ocs2():
    telemetry = _error_telemetry(_FakeInterface(fsm=3, wbc=_wbc()), pos_mm=4.0)
    markdown, visible = telemetry.render()
    assert visible is True
    assert "MPC" in markdown and "LEFT ARM" in markdown
    assert "4.00" in markdown
    assert "rv-hud-card" in markdown
    assert "rv-hud-green" in markdown


def test_error_hud_marks_stale_measurements_invalid():
    telemetry = _error_telemetry(_FakeInterface(fsm=3), pos_mm=4.0, stale=True)
    markdown, visible = telemetry.render()
    assert visible is True
    assert "State timed out" in markdown


def test_error_hud_only_shows_wbc_enabled_ends():
    iface = _FakeInterface(fsm=3, wbc=_wbc(left=1, right=0, body=0, head=0))
    telemetry = _error_telemetry(iface, pos_mm=4.0)
    markdown, _ = telemetry.render()
    # Only the left arm is enabled: the RViz HUD drops the "LEFT" prefix then.
    assert "ARM" in markdown
    assert "RIGHT ARM" not in markdown


def test_teleop_hud_event_bus_and_control_input_cards():
    telemetry = TeleopHudTelemetry(_FakeInterface())
    markdown, visible = telemetry.render()
    assert visible is False and markdown == ""

    telemetry.mode = _TeleopSample(
        enabled=True, update_mode=True, mirror=True, valid=True, left_stick_plane=1
    )
    telemetry.joy = _JoySample(active=True, chassis_mode=False, mirror=True, speed_level=1, valid=True)
    markdown, visible = telemetry.render()
    assert visible is True
    assert "TELEOP" in markdown and "ON" in markdown
    assert "MIRROR" in markdown and "SPD" in markdown
    assert "rv-hud-green" in markdown and "rv-hud-yellow" in markdown


def test_session_hud_combines_cards_and_close_is_safe():
    hud = SessionHud(_FakeInterface(fsm=2), enable_error=True, enable_teleop=False)
    markdown, visible = hud.render()
    assert visible is False and markdown == ""
    hud.close()  # never started: must not raise


def test_session_hud_embeds_css_and_glass_style():
    iface = _FakeInterface(fsm=3, wbc=_wbc())
    hud = SessionHud(iface, enable_error=True, enable_teleop=False, transparent=True)
    hud.error = _error_telemetry(iface, pos_mm=4.0)
    markdown, visible = hud.render()
    assert visible is True
    assert markdown.count("<style>") == 1
    assert "backdrop-filter" in markdown
    assert "mantine-Paper-root:has(.rv-hud-card)" in markdown

    opaque = SessionHud(iface, enable_error=True, enable_teleop=False, transparent=False)
    opaque.error = _error_telemetry(iface, pos_mm=4.0)
    opaque_md, _ = opaque.render()
    assert opaque_md.count("<style>") == 1
    assert "backdrop-filter" not in opaque_md


class _FakeHandle:
    def __init__(self):
        self.content = ""
        self.visible = True
        self.removed = False

    def remove(self):
        self.removed = True


class _FakeGui:
    def __init__(self):
        self.handle = _FakeHandle()

    def add_markdown(self, content, order=None):
        self.handle.content = content
        return self.handle


class _FakeClient:
    def __init__(self):
        self.gui = _FakeGui()


class _FakeSessionHud:
    def render(self):
        return "<div>TELEOP ON</div>", True


def test_visualizer_creates_and_updates_per_client_hud_handle():
    from types import SimpleNamespace

    from ros2_viser.config import ROS2ViserConfig
    from ros2_viser.visualizer import ClientView, ROS2ViserVisualizer

    topic = "/robot_description"
    viz = object.__new__(ROS2ViserVisualizer)
    viz.config = ROS2ViserConfig()
    viz._robot_sessions = {
        topic: SimpleNamespace(hud=_FakeSessionHud()),
    }
    view = ClientView(client_id=1, client=_FakeClient())
    view.selected_robot_topic = topic

    viz._init_client_hud(view, viz._robot_sessions[topic])
    assert view.hud_handle is not None

    viz._update_client_hud(view)
    assert "TELEOP" in view.hud_handle.content
    assert view.hud_handle.visible is True

    viz._cleanup_client_control_ui(view)
    assert view.hud_handle is None
    assert view.client.gui.handle.removed is True


class _FakeTab:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakePanel:
    def __init__(self):
        self.visible = True
        self.width = None
        self.docked = None
        self.floated = None
        self.removed = False
        self.tab = _FakeTab()

    def add_tab(self, label):
        return self.tab

    def dock_left(self):
        self.docked = "left"

    def dock_right(self):
        self.docked = "right"

    def float(self, x=None, y=None):
        self.floated = (x, y)

    def set_width(self, width):
        self.width = width

    def remove(self):
        self.removed = True


class _PanelGui(_FakeGui):
    def __init__(self):
        super().__init__()
        self.panel = _FakePanel()

    def add_panel(self, order=None):
        return self.panel


def test_hud_uses_standalone_panel_when_available():
    from types import SimpleNamespace

    from ros2_viser.config import ROS2ViserConfig
    from ros2_viser.visualizer import ClientView, ROS2ViserVisualizer

    topic = "/robot_description"
    viz = object.__new__(ROS2ViserVisualizer)
    viz.config = ROS2ViserConfig()
    viz._robot_sessions = {topic: SimpleNamespace(hud=_FakeSessionHud())}
    view = ClientView(client_id=1, client=SimpleNamespace(gui=_PanelGui()))
    view.selected_robot_topic = topic

    viz._init_client_hud(view, viz._robot_sessions[topic])
    assert view.hud_panel is not None
    assert view.client.gui.panel.floated == (16.0, 16.0)
    assert view.client.gui.panel.width == 340.0
    assert view.client.gui.panel.visible is False

    viz._update_client_hud(view)
    assert view.client.gui.panel.visible is True
    assert "TELEOP" in view.hud_handle.content

    viz._cleanup_client_control_ui(view)
    assert view.client.gui.panel.removed is True
    assert view.hud_panel is None


def test_mpc_row_is_below_the_tracking_error_title():
    telemetry = _error_telemetry(_FakeInterface(fsm=3, wbc=_wbc()), pos_mm=4.0)
    markdown, _ = telemetry.render()
    assert markdown.index("Tracking error") < markdown.index("MPC")
    assert 'class="rv-hud-mpc"' in markdown
    assert 'class="rv-hud-card"' in markdown


def test_hud_style_is_light_and_has_min_width():
    telemetry = _error_telemetry(_FakeInterface(fsm=3, wbc=_wbc()), pos_mm=4.0)
    hud = SessionHud(
        _FakeInterface(fsm=3, wbc=_wbc()),
        enable_error=True,
        enable_teleop=False,
        transparent=False,
    )
    hud.error = telemetry
    markdown, visible = hud.render()
    assert visible is True
    assert "min-width:300px" in markdown
    assert "rgba(255,255,255,.97)" in markdown
    assert "#0F172A" in markdown


def test_hud_overrides_viser_markdown_asymmetric_margins():
    """Viser's markdown wrapper is max-width:95% + px padding, which used to
    leave a bigger right gap; the HUD wrapper is made full-width with symmetric
    inline padding instead."""
    hud = SessionHud(_FakeInterface(fsm=2), enable_error=True, enable_teleop=False)
    _, _ = hud.render()
    from ros2_viser.hud import HUD_STYLE

    assert "div:has(> .rv-hud-card)" in HUD_STYLE
    assert "max-width:100%!important" in HUD_STYLE
    assert "padding-inline:10px!important" in HUD_STYLE


def test_body_tracking_shows_waist_stick_semantics():
    """Small stick drives the waist in BODY_TRACKING: expose the plane meaning."""
    iface = _FakeInterface(fsm=3, wbc=_wbc(body=2, head=1))
    telemetry = TeleopHudTelemetry(iface)
    telemetry.mode = _TeleopSample(
        enabled=True,
        update_mode=True,
        body_stick_plane=1,
        body_right_stick_plane=1,
        valid=True,
    )
    telemetry.joy = _JoySample(active=True, valid=True)

    markdown, visible = telemetry.render()

    assert visible is True
    assert "WAIST L" in markdown and "WAIST R" in markdown
    assert "ROLL" in markdown and "PYAW" in markdown
    assert "STICK" not in markdown


def test_chassis_mode_shows_chassis_stick_labels():
    iface = _FakeInterface(fsm=3, wbc=None)
    telemetry = TeleopHudTelemetry(iface)
    telemetry.mode = _TeleopSample(enabled=True, update_mode=True, chassis_mode=True, valid=True)
    telemetry.joy = _JoySample(active=True, chassis_mode=True, valid=True)

    markdown, _ = telemetry.render()

    assert "CHASSIS" in markdown and "YAW" in markdown


def test_body_tracking_flag_picks_up_late_wbc_state():
    """mode_state may arrive before the transient-local WBC state."""
    iface = _FakeInterface(fsm=3, wbc=None)
    telemetry = TeleopHudTelemetry(iface)
    telemetry.mode = _TeleopSample(enabled=True, update_mode=True, valid=True)
    telemetry.joy = _JoySample(active=True, valid=True)
    before, _ = telemetry.render()
    assert "WAIST" not in before

    iface.wbc_state = _wbc(body=2, head=1)
    after, _ = telemetry.render()
    assert "WAIST L" in after and "WAIST R" in after


def test_teleop_rows_use_symmetric_two_column_layout():
    iface = _FakeInterface(fsm=3, wbc=_wbc(body=2, head=1))
    telemetry = TeleopHudTelemetry(iface)
    telemetry.mode = _TeleopSample(enabled=True, update_mode=True, valid=True)
    telemetry.joy = _JoySample(active=True, valid=True)

    markdown, _ = telemetry.render()

    assert "rv-hud-cols" in markdown
    assert markdown.count('class="rv-hud-cell"') >= 4


def test_teleop_hud_is_hidden_when_teleop_is_off():
    iface = _FakeInterface(fsm=3, wbc=_wbc(body=2, head=1))
    telemetry = TeleopHudTelemetry(iface)
    telemetry.joy = _JoySample(active=True, mirror=True, speed_level=1, valid=True)

    # UPDATE=OFF while the event bus is still enabled: hide the HUD.
    telemetry.mode = _TeleopSample(enabled=True, update_mode=False, valid=True)
    assert telemetry.render() == ("", False)

    # Event bus disabled as well: still hidden.
    telemetry.mode = _TeleopSample(enabled=False, update_mode=False, valid=True)
    assert telemetry.render() == ("", False)

    # TELEOP ON restores both cards.
    telemetry.mode = _TeleopSample(enabled=True, update_mode=True, valid=True)
    markdown, visible = telemetry.render()
    assert visible is True
    assert "TELEOP" in markdown


def test_error_hud_renders_base_row_only_in_base_tracking():
    iface = _FakeInterface(
        fsm=3,
        wbc=SimpleNamespace(
            left_arm_state=1,
            right_arm_state=1,
            body_state=0,
            head_state=0,
            base_state=0,
        ),
    )
    telemetry = ErrorHudTelemetry(iface)
    now = time.monotonic()
    telemetry._samples[(4, 1)] = _Sample(pose=_pose(0.0, frame="world", yaw_deg=0.0), received=now, valid=True)
    iface.get_base_current_pose = lambda frame_id=None: SimpleNamespace(
        position=SimpleNamespace(x=0.003, y=0.004, z=0.5),
        orientation=SimpleNamespace(
            x=0.0,
            y=0.0,
            z=math.sin(math.radians(2.0) / 2.0),
            w=math.cos(math.radians(2.0) / 2.0),
        ),
    )

    md_locked, _ = telemetry.render()
    assert "BASE" not in md_locked

    iface.wbc_state.base_state = 2  # BASE_TRACKING
    md_track, visible = telemetry.render()
    assert visible is True
    assert "BASE" in md_track
    # Planar distance = hypot(3mm, 4mm) = 5.00mm (ignores z=0.5m)
    assert "5.00" in md_track
    assert "2.00" in md_track

    # Stale TF should flag "State timed out".
    iface.config = SimpleNamespace(base_marker_link_name="base_footprint")
    iface.get_last_tf_time = lambda frames: time.time() - 5.0
    md_stale, _ = telemetry.render()
    assert "State timed out" in md_stale


def test_error_hud_skips_right_arm_subscriptions_for_single_arm():
    import pytest

    pytest.importorskip("geometry_msgs.msg", reason="needs a sourced ROS workspace")

    class _RecordingNode:
        def __init__(self):
            self.topics: list[str] = []

        def create_subscription(self, msg_type, topic, cb, qos):
            self.topics.append(topic)
            return SimpleNamespace(topic=topic)

        def destroy_subscription(self, sub):
            pass

    single_node = _RecordingNode()
    single_iface = SimpleNamespace(robot_node=single_node, right_arm_handler=None)
    single_hud = ErrorHudTelemetry(single_iface)
    single_hud.start()
    assert "left_current_pose" in single_node.topics
    assert "right_current_pose" not in single_node.topics
    assert "right_current_target" not in single_node.topics
    single_hud.close()

    dual_node = _RecordingNode()
    dual_iface = SimpleNamespace(robot_node=dual_node, right_arm_handler=object())
    dual_hud = ErrorHudTelemetry(dual_iface)
    dual_hud.start()
    assert "right_current_pose" in dual_node.topics
    assert "right_current_target" in dual_node.topics
    dual_hud.close()
