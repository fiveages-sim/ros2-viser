"""Periodic discovery while nothing is loaded (auto-connect when a robot appears)."""

from __future__ import annotations

import time
from types import SimpleNamespace

from ros2_viser.config import ROS2ViserConfig
from ros2_viser.visualizer import (
    ROS2ViserVisualizer,
    graph_has_right_arm_cartesian,
    graph_mode_signature,
    pick_auto_load_topic,
)


def test_pick_prefers_root_when_it_is_the_only_candidate():
    assert pick_auto_load_topic(["/robot_description"]) == "/robot_description"


def test_pick_single_namespaced_robot():
    assert pick_auto_load_topic(["/g1d/robot_description"]) == "/g1d/robot_description"


def test_pick_multiple_namespaced_waits_for_user():
    assert pick_auto_load_topic(
        ["/a/robot_description", "/b/robot_description"]
    ) is None


def test_pick_root_and_single_namespaced_prefers_namespaced_by_default():
    assert pick_auto_load_topic(
        ["/robot_description", "/g1d/robot_description"]
    ) == "/g1d/robot_description"
    assert pick_auto_load_topic(
        ["/robot_description", "/g1d/robot_description"],
        prefer_namespaced_robots=False,
    ) == "/robot_description"


def test_pick_empty_and_none():
    assert pick_auto_load_topic([]) is None
    assert pick_auto_load_topic(None) is None


def test_config_defaults_enable_periodic_discovery():
    config = ROS2ViserConfig()
    assert config.auto_discover_interval > 0
    assert config.auto_load_discovered_robot is True


def _visualizer(**overrides) -> ROS2ViserVisualizer:
    viz = object.__new__(ROS2ViserVisualizer)
    viz.config = ROS2ViserConfig()
    viz._running = True
    viz._auto_load_suppressed = False
    viz._switching_robot = False
    viz._robot_sessions = {}
    viz._auto_discover_snapshot = None
    viz._last_auto_discover_topics = frozenset()
    viz._discovered_robot_topics = []
    viz._refresh_calls = 0
    viz._refresh_robot_pickers = lambda: setattr(
        viz, "_refresh_calls", viz._refresh_calls + 1
    )
    for key, value in overrides.items():
        setattr(viz, key, value)
    return viz


def test_tick_discovers_root_robot_once():
    viz = _visualizer()
    scans = iter([([], []), ([], ["/robot_description"]), ([], ["/robot_description"])])
    viz._auto_discover_scan = lambda: next(scans)

    assert viz._auto_discover_tick() is None
    assert viz._auto_discover_tick() == "/robot_description"
    assert viz._discovered_robot_topics == ["/robot_description"]
    assert viz._refresh_calls == 1
    # Same topic set again: no duplicate picker refresh.
    assert viz._auto_discover_tick() == "/robot_description"
    assert viz._refresh_calls == 1


def test_tick_respects_suppression_and_loaded_sessions():
    suppressed = _visualizer(_auto_load_suppressed=True)
    suppressed._auto_discover_scan = lambda: ([], ["/robot_description"])
    assert suppressed._auto_discover_tick() is None

    loaded = _visualizer(_robot_sessions={"/robot_description": object()})
    loaded._auto_discover_scan = lambda: ([], ["/robot_description"])
    assert loaded._auto_discover_tick() is None

    switching = _visualizer(_switching_robot=True)
    switching._auto_discover_scan = lambda: ([], ["/robot_description"])
    assert switching._auto_discover_tick() is None


def test_tick_ignores_multiple_namespaced_robots():
    viz = _visualizer()
    viz._auto_discover_scan = lambda: (
        [],
        ["/a/robot_description", "/b/robot_description"],
    )
    assert viz._auto_discover_tick() is None
    assert viz._refresh_calls == 1  # picker still learns the new candidates


def test_graph_mode_signature_detects_scoped_and_global_wbc():
    namespaced = [
        "/g1d/ocs2_wbc_controller/target_joint_position",
        "/g1d/ocs2_wbc_controller/target_joint_position/body",
        "/g1d/ocs2_wbc_controller/target_joint_position/head",
    ]
    assert graph_mode_signature(namespaced, "/g1d") == (True, True, True)
    global_names = [
        "/ocs2_wbc_controller/target_joint_position",
        "/ocs2_wbc_controller/target_joint_position/body",
    ]
    assert graph_mode_signature(global_names, "") == (True, True, False)
    assert graph_mode_signature(global_names, "/g1d")[0] is False
    assert graph_mode_signature(global_names, "/g1d", allow_global_fallback=True)[0] is True
    assert graph_mode_signature(["/joint_states"]) == (False, False, False)


class _FakeInterface:
    def __init__(self, is_wbc=False):
        self.is_wbc = is_wbc
        self.config = SimpleNamespace(wbc_allow_global_fallback=False)


class _FakeSession:
    def __init__(self, topic, is_wbc=False):
        self.robot_description_topic = topic
        self.topic_prefix = ""
        self.created_ts = time.time()
        self.interface = _FakeInterface(is_wbc=is_wbc)
        self.is_wbc = is_wbc
        self.wbc_body_topic = False
        self.wbc_head_topic = False
        self.mode_reload_scheduled = False


def test_mode_watch_schedules_reload_for_late_wbc():
    viz = _visualizer(
        _robot_sessions={},
        _wbc_reload_timeout=lambda: 30.0,
        _wbc_watch_interval=lambda: 2.0,
        _auto_discover_scan=lambda: (
            [
                "/ocs2_wbc_controller/target_joint_position",
                "/ocs2_wbc_controller/target_joint_position/body",
            ],
            ["/robot_description"],
        ),
    )
    session = _FakeSession("/robot_description")
    viz._robot_sessions = {"/robot_description": session}
    reloads: list[str] = []
    viz._schedule_session_reload = lambda topic: reloads.append(topic)

    viz._watch_session_modes()

    assert reloads == ["/robot_description"]
    assert session.mode_reload_scheduled is True
    assert session.is_wbc is False  # session object unchanged; caller reloads it


def test_mode_watch_ignores_already_wbc_sessions():
    viz = _visualizer(
        _robot_sessions={},
        _wbc_reload_timeout=lambda: 30.0,
        _auto_discover_scan=lambda: (
            ["/ocs2_wbc_controller/target_joint_position"],
            ["/robot_description"],
        ),
    )
    session = _FakeSession("/robot_description", is_wbc=True)
    viz._robot_sessions = {"/robot_description": session}
    reloads: list[str] = []
    viz._schedule_session_reload = lambda topic: reloads.append(topic)

    viz._watch_session_modes()

    assert reloads == []


def test_graph_has_right_arm_cartesian():
    assert graph_has_right_arm_cartesian(["/right_current_pose"], "") is True
    assert graph_has_right_arm_cartesian(["/right_target"], "") is True
    assert graph_has_right_arm_cartesian(["/g2/right_current_pose"], "/g2") is True
    assert graph_has_right_arm_cartesian(["/right_current_pose"], "/g2") is False
    assert (
        graph_has_right_arm_cartesian(
            ["/right_current_pose"], "/g2", allow_global_fallback=True
        )
        is True
    )
    assert graph_has_right_arm_cartesian(["/left_current_pose"], "") is False


def test_mode_watch_reloads_when_right_arm_appears_late():
    for is_wbc in (True, False):
        viz = _visualizer(
            _robot_sessions={},
            _wbc_reload_timeout=lambda: 30.0,
            _auto_discover_scan=lambda: (
                [
                    "/ocs2_wbc_controller/target_joint_position",
                    "/ocs2_wbc_controller/target_joint_position/body",
                    "/ocs2_wbc_controller/target_joint_position/head",
                    "/right_current_pose",
                ],
                ["/robot_description"],
            ),
        )
        session = _FakeSession("/robot_description", is_wbc=is_wbc)
        session.wbc_body_topic = is_wbc
        session.wbc_head_topic = is_wbc
        session.has_right_arm = False
        viz._robot_sessions = {"/robot_description": session}
        reloads: list[str] = []
        viz._schedule_session_reload = lambda topic: reloads.append(topic)

        viz._watch_session_modes()

        assert reloads == ["/robot_description"]
        assert session.mode_reload_scheduled is True


def test_schedule_session_reload_invalidates_graph_snapshot():
    destroyed: list[str] = []
    switched: list[str] = []
    viz = _visualizer(
        _robot_sessions={"/robot_description": _FakeSession("/robot_description")},
        _last_graph_scan_ts=time.monotonic(),
        _last_graph_topics=["/robot_description"],
        _last_graph_actions=["/act"],
        _destroy_session=lambda topic: destroyed.append(topic),
        _request_robot_switch=lambda topic: switched.append(topic),
    )

    viz._schedule_session_reload("/robot_description")

    assert destroyed == ["/robot_description"]
    assert switched == ["/robot_description"]
    assert viz._last_graph_scan_ts == 0.0
    assert viz._last_graph_topics is None
    assert viz._last_graph_actions is None


def test_graph_has_right_arm_cartesian_checks_publisher_presence():
    assert (
        graph_has_right_arm_cartesian(
            ["/right_current_pose"],
            "",
            has_publisher=lambda t: False,
        )
        is False
    )
    assert (
        graph_has_right_arm_cartesian(
            ["/right_current_pose"],
            "",
            has_publisher=lambda t: t == "/right_current_pose",
        )
        is True
    )


def test_mode_watch_ignores_subscriber_only_right_arm_and_breaks_reload_loops():
    snapshot = SimpleNamespace(
        node=SimpleNamespace(count_publishers=lambda topic: 0)
    )
    viz = _visualizer(
        _robot_sessions={},
        _wbc_reload_timeout=lambda: 30.0,
        _auto_discover_snapshot=snapshot,
        _auto_discover_scan=lambda: (
            ["/right_current_pose", "/right_current_target"],
            ["/robot_description"],
        ),
    )
    session1 = _FakeSession("/robot_description", is_wbc=False)
    session1.has_right_arm = False
    viz._robot_sessions = {"/robot_description": session1}
    reloads: list[str] = []
    viz._schedule_session_reload = lambda topic: reloads.append(topic)

    viz._watch_session_modes()
    assert reloads == []

    # Even if a publisher check is absent or transient, a second session created
    # without right_arm must not trigger an infinite reload loop for the same key.
    viz._auto_discover_snapshot = None
    viz._attempted_mode_upgrades = {}
    viz._watch_session_modes()
    assert reloads == ["/robot_description"]

    # Recreated session still has has_right_arm=False and mode_reload_scheduled=False.
    session2 = _FakeSession("/robot_description", is_wbc=False)
    session2.has_right_arm = False
    viz._robot_sessions = {"/robot_description": session2}
    viz._watch_session_modes()
    assert reloads == ["/robot_description"]
