"""Clean old-connection / new-connection handling for cached robot sessions."""

from __future__ import annotations

import threading

from ros2_viser.config import ROS2ViserConfig
from ros2_viser.visualizer import ClientView, ROS2ViserVisualizer, RobotSession


class FakeInterface:
    def __init__(self, connected: bool = True, connect_ok: bool = True) -> None:
        self._connected = connected
        self._connect_ok = connect_ok
        self.connect_calls = 0

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        self.connect_calls += 1
        if not self._connect_ok:
            raise RuntimeError("connect failed")
        self._connected = True


def _session(interface: FakeInterface, topic: str = "/robot_description") -> RobotSession:
    return RobotSession(
        robot_description_topic=topic,
        topic_prefix="",
        root_node_name="/robot",
        interface=interface,
        urdf=None,
        urdf_vis=None,
        robot_base_frame=None,
        urdf_root_link=None,
        urdf_hash="",
    )


def _visualizer() -> ROS2ViserVisualizer:
    viz = object.__new__(ROS2ViserVisualizer)
    viz.config = ROS2ViserConfig()
    viz._robot_sessions = {}
    viz._client_views = {}
    viz._active_session_key = None
    viz._selected_robot_topic = None
    viz._scene_lock = threading.Lock()
    viz._cleanup_control_ui = lambda: None
    viz._bind_session = lambda session: None
    viz._ensure_scene_environment = lambda: None
    return viz


def _view(client_id: int, topic: str) -> ClientView:
    view = ClientView(client_id=client_id, client=None)
    view.selected_robot_topic = topic
    view.controls_bound = True
    return view


def test_connected_session_is_usable_without_reconnect():
    viz = _visualizer()
    interface = FakeInterface(connected=True)
    assert viz._ensure_session_connected(_session(interface)) is True
    assert interface.connect_calls == 0


def test_disconnected_session_is_reconnected_once():
    viz = _visualizer()
    interface = FakeInterface(connected=False, connect_ok=True)
    session = _session(interface)
    assert viz._ensure_session_connected(session, reason="test") is True
    assert interface.connect_calls == 1
    assert session.interface.is_connected is True


def test_failed_reconnect_reports_unusable():
    viz = _visualizer()
    interface = FakeInterface(connected=False, connect_ok=False)
    assert viz._ensure_session_connected(_session(interface)) is False
    assert interface.connect_calls == 1


def test_destroy_session_detaches_every_bound_client():
    viz = _visualizer()
    interface = FakeInterface(connected=True)
    session = _session(interface)
    viz._robot_sessions["/robot_description"] = session
    viz._selected_robot_topic = "/robot_description"
    bound = _view(1, "/robot_description")
    other = _view(2, "/other/robot_description")
    viz._client_views = {1: bound, 2: other}

    viz._destroy_session("/robot_description")

    assert "/robot_description" not in viz._robot_sessions
    assert viz._selected_robot_topic is None
    assert bound.selected_robot_topic is None
    assert bound.controls_bound is False
    assert other.selected_robot_topic == "/other/robot_description"


def test_visualizer_initializes_lifecycle_locks():
    """Real constructor must create the locks used by connect/teardown paths."""
    viz = ROS2ViserVisualizer(ROS2ViserConfig())
    assert isinstance(viz._session_lock, type(threading.RLock()))
    assert isinstance(viz._client_views_lock, type(threading.RLock()))
