"""ROS2 Viser Visualizer - Visualize ROS2 robots using Viser."""

import contextlib
import hashlib
import logging
import os
import threading
import time
import warnings
from dataclasses import dataclass, field
from io import StringIO
from typing import Callable, Dict, Optional

import numpy as np
import viser
import yourdfpy
from viser.extras import ViserUrdf

from ros2_robot_interface import ROS2RobotInterface, ROS2RobotInterfaceConfig
from ros2_robot_interface.utils.discovery import GraphSnapshot, discover_robot_description_topics
from ros2_robot_interface.utils.rclpy_context import shutdown_rclpy_if_owned
from ros2_robot_interface.utils.topic_namespace import topic_prefix_from_robot_description
from .config import ROS2ViserConfig
from .hud import SessionHud
from .render_sync import FastUrdfUpdater, RenderClockSync, joint_cfgs_close, poses_close
from .scene_utils import safe_remove
from .end_effector_marker import EndEffectorMarkerManager
from .i18n import get_translator, set_global_language
from .network_utils import get_local_ip, get_viser_server_port, display_server_info
from .panels import FSMPanel, GripperPanel, JointPanel, HardwarePanel, ControllerPanel

logger = logging.getLogger(__name__)

# Dropdown sentinel; display text comes from i18n ("empty_workspace").
_EMPTY_WORKSPACE_VALUE = ""
# Rewriting picker options can make the browser echo the first entry back after
# the load already finished. Ignore a pick equal to that first label for this long;
# empty picks while a robot is bound are rejected regardless of timing.
_ROBOT_DROPDOWN_SNAP_GUARD_S = 3.0
# Visualization-frame sentinel: keep URDF root fixed at the scene origin.
_VIZ_FRAME_FIXED = "__fixed__"
_PREFERRED_VIZ_FRAMES = ("world", "map", "odom", "base_footprint", "base_link")
# How long a robot switch may hold its flag before it is assumed stuck (the
# worker never started or died): the update loop then clears it so panels and
# stale-robot cleanup resume.
_SWITCH_STUCK_AFTER_S = 60.0
_ROOT_ROBOT_DESCRIPTION = "/robot_description"
_WBC_MODE_TOPIC = "/ocs2_wbc_controller/target_joint_position"


def graph_mode_signature(
    topics: Optional[list[str]],
    topic_prefix: str = "",
    *,
    allow_global_fallback: bool = False,
) -> tuple[bool, bool, bool]:
    """(is_wbc, has_body_joint_topic, has_head_joint_topic) from graph topic names.

    Accepts both the robot-scoped names (``/{prefix}/ocs2_wbc_controller/...``)
    and the global fallback used by single-robot deployments.
    """
    available = set(topics or [])
    prefix = (topic_prefix or "").rstrip("/")

    def present(name: str) -> bool:
        scoped = f"{prefix}{name}" if prefix else name
        if scoped in available:
            return True
        return bool(allow_global_fallback and name in available)

    is_wbc = present(_WBC_MODE_TOPIC)
    return (
        is_wbc,
        is_wbc and present(_WBC_MODE_TOPIC + "/body"),
        is_wbc and present(_WBC_MODE_TOPIC + "/head"),
    )


def graph_has_right_arm_cartesian(
    topics: Optional[list[str]],
    topic_prefix: str = "",
    *,
    allow_global_fallback: bool = False,
    has_publisher: Optional[Callable[[str], bool]] = None,
) -> bool:
    """True when right-arm Cartesian pose/target topics exist for this robot."""
    available = set(topics or [])
    prefix = (topic_prefix or "").rstrip("/")

    def present(name: str) -> bool:
        scoped = f"{prefix}{name}" if prefix else name
        if scoped in available and (has_publisher is None or has_publisher(scoped)):
            return True
        if allow_global_fallback and name in available:
            return has_publisher is None or has_publisher(name)
        return False

    return present("/right_current_pose") or present("/right_target")


def pick_auto_load_topic(
    topics: Optional[list[str]],
    *,
    prefer_namespaced_robots: bool = True,
) -> Optional[str]:
    """Choose which discovered robot to auto-load while none is loaded.

    Priority: the default (root) workspace when it is the only candidate group;
    a single namespaced robot; otherwise wait for the user (multiple choices).
    Returns None when no unambiguous candidate exists.
    """
    topics = [topic for topic in (topics or []) if topic]
    if not topics:
        return None
    namespaced = [topic for topic in topics if topic != _ROOT_ROBOT_DESCRIPTION]
    root_present = _ROOT_ROBOT_DESCRIPTION in topics
    if namespaced:
        if root_present and not prefer_namespaced_robots:
            return _ROOT_ROBOT_DESCRIPTION
        if len(namespaced) == 1:
            return namespaced[0]
        return None
    return _ROOT_ROBOT_DESCRIPTION if root_present else None


@dataclass
class RobotSession:
    """Cached per-robot ROS interface + Viser scene state."""

    robot_description_topic: str
    topic_prefix: str
    root_node_name: str
    interface: ROS2RobotInterface
    urdf: yourdfpy.URDF
    urdf_vis: ViserUrdf
    robot_base_frame: viser.FrameHandle
    urdf_root_link: Optional[str]
    urdf_hash: str
    urdf_string: str = ""
    urdf_all_joint_names: list[str] = field(default_factory=list)
    urdf_actuated_joint_names: list[str] = field(default_factory=list)
    mimic_joint_info: dict = field(default_factory=dict)
    joint_name_to_urdf_index: dict[str, int] = field(default_factory=dict)
    visible: bool = True
    # Whether the last update tick saw joint_states / base TF. Used to log a single
    # warning when a source disappears (e.g. the simulation stopped) instead of
    # repeating it every few seconds for the whole outage.
    joint_state_ok: bool = True
    base_tf_ok: bool = True
    # Freshness bookkeeping for pruning robots left over from a previous run.
    # Wall-clock time, matching ``interface.tf_last_msg_time`` /
    # ``get_last_joint_state_time()``.
    created_ts: float = field(default_factory=time.time)
    # Last time a browser activated this session: a freshly (re)activated robot
    # is not hidden by the stale prune before its replacement data arrives.
    last_activation_ts: float = 0.0
    # WBC mode detected when this session was created; a late WBC upgrade
    # triggers one session reload (mode watch).
    is_wbc: bool = False
    wbc_body_topic: bool = False
    wbc_head_topic: bool = False
    has_right_arm: bool = False
    mode_reload_scheduled: bool = False
    hud: Optional[SessionHud] = None
    last_data_ts: float = 0.0
    # Hidden because it stopped publishing data (publisher may still exist).
    stale_hidden: bool = False
    render_sync: RenderClockSync = field(default_factory=RenderClockSync)
    last_base_pose: Optional[tuple] = None
    last_joint_cfg: Optional[Dict[str, float]] = None
    last_render_stamp_ns: Optional[int] = None
    clock_mismatch_warned: bool = False
    fast_urdf_updater: Optional[FastUrdfUpdater] = None
    _fast_urdf_checked_vis: Optional[object] = None


@dataclass
class ClientView:
    """Per-browser GUI / control binding (shared scene, private panels)."""

    client_id: int
    client: object  # viser.ClientHandle
    selected_robot_topic: Optional[str] = None
    display_folder: Optional[object] = None
    robot_dropdown: Optional[object] = None
    refresh_robots_button: Optional[object] = None
    viz_frame_dropdown: Optional[object] = None
    refresh_viz_frames_button: Optional[object] = None
    language_dropdown: Optional[object] = None
    show_visual_checkbox: Optional[object] = None
    show_collision_checkbox: Optional[object] = None
    show_current_target_checkbox: Optional[object] = None
    fsm_panel: Optional[FSMPanel] = None
    gripper_panel: Optional[GripperPanel] = None
    joint_panel: Optional[JointPanel] = None
    hardware_panel: Optional[HardwarePanel] = None
    controller_panel: Optional[ControllerPanel] = None
    marker_manager: Optional[EndEffectorMarkerManager] = None
    # RViz-parity HUD cards (tracking error / MPC + teleop); one markdown block
    # per browser, refreshed from the session's shared telemetry.
    hud_handle: Optional[object] = None
    hud_panel: Optional[object] = None
    hud_last_update: float = 0.0
    hud_last_markdown: str = ""
    hud_last_visible: bool = False
    panel_last_update: float = 0.0
    switching: bool = False
    controls_bound: bool = False
    # Ignore a browser echo of the picker's first entry until this monotonic time.
    snap_guard_label: Optional[str] = None
    snap_guard_until: float = 0.0
    # When the picker was last written programmatically (for diagnostics).
    last_dropdown_write_ts: float = 0.0
    # Programmatic reset to the empty entry: ignore the browser echo for a short
    # time so clearing a destroyed session does not count as a user "unload"
    # (which would suppress auto-discovery).
    empty_echo_guard_until: float = 0.0
    restoring_dropdown: bool = False
    queued_robot_topic: Optional[str] = None
    has_queued_robot: bool = False


class ROS2ViserVisualizer:
    """Visualize ROS2 robot using Viser.
    
    This class subscribes to ROS2 topics to get robot description (URDF) and
    joint states, then visualizes the robot model in Viser.
    
    Example:
        ```python
        from ros2_viser import ROS2ViserVisualizer, ROS2ViserConfig
        
        config = ROS2ViserConfig(
            robot_description_topic="/robot_description",
            joint_states_topic="/joint_states"
        )
        
        visualizer = ROS2ViserVisualizer(config)
        visualizer.start()
        
        # Keep running
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            visualizer.stop()
        ```
    """
    
    def __init__(self, config: ROS2ViserConfig, *, server: Optional[viser.ViserServer] = None):
        """Initialize the ROS2 Viser visualizer.

        Args:
            config: Configuration for the visualizer.
            server: Optional already-created Viser server. When given (the
                launch entry creates it before importing the heavy
                dependencies), ``start()`` reuses it so the browser page can
                open earlier; the visualizer registers its hooks on it.
        """
        self.config = config
        self._preset_server = server
        
        # Initialize translator with config language
        set_global_language(config.language)
        self.translator = get_translator()
        self.server: Optional[viser.ViserServer] = None
        self.urdf_vis: Optional[ViserUrdf] = None
        self.urdf: Optional[yourdfpy.URDF] = None
        
        self.ros2_interface: Optional[ROS2RobotInterface] = None

        # Per-robot cache: robot_description topic -> session (interfaces stay connected).
        self._robot_sessions: Dict[str, RobotSession] = {}
        self._active_session_key: Optional[str] = None
        self._active_root_node_name: str = config.root_node_name
        # Per-browser views (client.gui panels); scene robots are shared and always shown.
        self._client_views: Dict[int, ClientView] = {}
        
        # State
        self._running = False
        self._urdf_received = False
        self._update_thread: Optional[threading.Thread] = None
        
        
        # URDF reloading
        self._last_urdf_hash: Optional[str] = None  # Hash of last URDF to detect changes
        
        # Joint name mapping (from joint_states to URDF joint order)
        self.joint_name_to_index: dict[str, int] = {}
        self.urdf_joint_names: list[str] = []
        self.urdf_all_joint_names: list[str] = []
        self.urdf_actuated_joint_names: list[str] = []
        self.mimic_joint_info: dict = {}
        
        # Precomputed mapping for performance optimization
        self._joint_name_to_urdf_index: dict[str, int] = {}  # Maps joint name to URDF index (computed once)
        
        # Cache last joint positions to avoid unnecessary updates
        self._last_joint_positions: Optional[np.ndarray] = None
        
        # GUI panels
        self._fsm_panel: Optional[FSMPanel] = None
        self._gripper_panel: Optional[GripperPanel] = None
        self._joint_panel: Optional[JointPanel] = None
        self._hardware_panel: Optional[HardwarePanel] = None
        self._controller_panel: Optional[ControllerPanel] = None
        
        # Display control panel
        self._display_folder_handle: Optional[viser.GuiFolderHandle] = None
        self._show_visual_checkbox: Optional[viser.GuiCheckboxHandle] = None
        self._show_collision_checkbox: Optional[viser.GuiCheckboxHandle] = None
        self._show_current_target_checkbox: Optional[viser.GuiCheckboxHandle] = None
        self._language_dropdown: Optional[viser.GuiDropdownHandle] = None
        self._show_visual: bool = True
        self._show_collision: bool = False
        self._show_current_target: bool = bool(
            getattr(config, "show_current_target_axes", True)
        )

        # Robot namespace picker
        self._discovered_robot_topics: list[str] = []
        # Full graph snapshot from the latest scan. Passed to interface.connect()
        # so each interface does not repeat the graph settle (P1).
        self._last_graph_topics: Optional[list[str]] = None
        self._last_graph_actions: Optional[list[str]] = None
        self._last_graph_scan_ts: float = 0.0
        # Periodic "nothing is loaded yet → look for a robot" watcher.
        self._auto_discover_thread: Optional[threading.Thread] = None
        self._auto_discover_stop = threading.Event()
        self._auto_discover_snapshot: Optional[GraphSnapshot] = None
        self._auto_load_suppressed: bool = False
        self._pending_mode_reloads: set[str] = set()
        self._attempted_mode_upgrades: dict[str, set[str]] = {}
        self._last_auto_discover_topics: frozenset[str] = frozenset()
        self._selected_robot_topic: Optional[str] = None
        self._robot_dropdown: Optional[viser.GuiDropdownHandle] = None
        self._refresh_robots_button: Optional[viser.GuiButtonHandle] = None
        self._switching_robot = False
        self._robot_switch_lock = threading.Lock()
        # Serializes browser view add/remove with the update loop and switches.
        self._client_views_lock = threading.RLock()
        # Serializes session creation/activation/destruction with stale-prune so
        # a switch never activates a session a concurrent prune just destroyed.
        self._session_lock = threading.RLock()
        # Serialize scene graph mutations (switch thread vs update loop).
        self._scene_lock = threading.Lock()
        # After an intentional connect/switch, skip the update-loop "reconnected" path once.
        self._skip_reconnect_detection = False

        # Visualization TF frame (scene world). Empty / fixed => URDF root at origin.
        self._viz_frame_dropdown: Optional[viser.GuiDropdownHandle] = None
        self._refresh_viz_frames_button: Optional[viser.GuiButtonHandle] = None
        self._selected_viz_frame: str = (
            config.visualization_frame.strip()
            if config.visualization_frame and config.visualization_frame.strip()
            else _VIZ_FRAME_FIXED
        )
        self._discovered_viz_frames: list[str] = []
        self._urdf_root_link: Optional[str] = None
        self._robot_base_frame: Optional[viser.FrameHandle] = None
        # Next time the update loop may check for robots whose publishers vanished.
        self._next_stale_check: float = 0.0
        # When the current switch claimed the flag (0.0 = idle).
        self._switching_since: float = 0.0
        
        # End-effector marker manager
        self._marker_manager: Optional[EndEffectorMarkerManager] = None
        
        # Note: No direct subscription - use ros2_interface.get_robot_description() instead

    @staticmethod
    def _session_ros_node_name(topic_prefix: str) -> str:
        if not topic_prefix:
            return "ros2_viser_node"
        suffix = topic_prefix.strip("/").replace("/", "_")
        return f"ros2_viser_{suffix}"

    def _session_root_node_name(self, robot_description_topic: str) -> str:
        prefix = topic_prefix_from_robot_description(robot_description_topic)
        base = self.config.root_node_name.rstrip("/") or "/robot"
        if not prefix:
            return base
        suffix = prefix.strip("/").replace("/", "_")
        return f"{base}_{suffix}"

    def _bind_session(self, session: Optional[RobotSession]) -> None:
        """Point convenience attributes at the active session (or clear them)."""
        if session is None:
            self._active_session_key = None
            self.ros2_interface = None
            self.urdf = None
            self.urdf_vis = None
            self._robot_base_frame = None
            self._urdf_root_link = None
            self._urdf_received = False
            self._last_urdf_hash = None
            self.urdf_all_joint_names = []
            self.urdf_actuated_joint_names = []
            self.mimic_joint_info = {}
            self._joint_name_to_urdf_index = {}
            self._active_root_node_name = self.config.root_node_name
            return

        self._active_session_key = session.robot_description_topic
        self.ros2_interface = session.interface
        self.urdf = session.urdf
        self.urdf_vis = session.urdf_vis
        self._robot_base_frame = session.robot_base_frame
        self._urdf_root_link = session.urdf_root_link
        self._urdf_received = True
        self._last_urdf_hash = session.urdf_hash
        self.urdf_all_joint_names = session.urdf_all_joint_names
        self.urdf_actuated_joint_names = session.urdf_actuated_joint_names
        self.mimic_joint_info = session.mimic_joint_info
        self._joint_name_to_urdf_index = session.joint_name_to_urdf_index
        self._active_root_node_name = session.root_node_name

    def _set_session_scene_visible(self, session: RobotSession, visible: bool) -> None:
        session.visible = visible
        try:
            session.robot_base_frame.visible = visible
        except Exception as e:
            logger.debug(f"Failed to set session visibility: {e}")

    def _cleanup_control_ui(self) -> None:
        """Tear down panels/markers without touching cached ROS interfaces or scenes."""
        if self._marker_manager is not None:
            try:
                self._marker_manager.cleanup()
            except Exception as e:
                logger.warning(f"Error cleaning up marker manager: {e}")
            self._marker_manager = None

        for attr in (
            "_fsm_panel",
            "_gripper_panel",
            "_joint_panel",
            "_hardware_panel",
            "_controller_panel",
        ):
            panel = getattr(self, attr)
            if panel is not None:
                try:
                    panel.cleanup()
                except Exception as e:
                    logger.warning(f"Error cleaning up {attr}: {e}")
                setattr(self, attr, None)

    def _deactivate_current_session(self) -> None:
        """Unbind global convenience pointers; keep all robots visible in the scene."""
        # Shared-scene multi-client mode: never hide other robots on switch.
        self._cleanup_control_ui()
        self._bind_session(None)

    def _ensure_scene_environment(self) -> None:
        """Re-apply ground + default lighting after heavy scene mutations.

        Switching robots rebuilds large ViserUrdf meshes from a worker thread;
        that message flood can leave the browser without default lights / HDRI.
        """
        if self.server is None:
            return
        try:
            # Keep a mild studio HDRI so meshes stay lit even if default lights glitch.
            self.server.scene.configure_environment_map(
                "warehouse",
                background=False,
                environment_intensity=0.85,
            )
            self.server.scene.configure_default_lights(enabled=True, cast_shadow=False)
            self.server.scene.add_grid("/ground", width=2, height=2)
        except Exception as e:
            logger.debug(f"Failed to restore scene environment: {e}")

    def _destroy_session(self, topic: str) -> None:
        """Fully remove one cached session (scene + disconnect).

        Every browser panel bound to this robot is detached first; otherwise a
        later panel update would call into a destroyed interface (rclpy reports
        an invalid context) or show a stale robot.
        """
        with self._require_session_lock():
            session = self._robot_sessions.pop(topic, None)
        if session is None:
            return
        if getattr(session, "hud", None) is not None:
            try:
                session.hud.close()
            except Exception as e:
                logger.debug(f"HUD telemetry close failed: {e}")
            session.hud = None
        for view in list(self._client_views.values()):
            if view.selected_robot_topic != topic:
                continue
            # Arm before touching the GUI: viser dispatches browser picker
            # updates on a worker thread, so the echo can race the options/value
            # write and arrive before the guard set at the end of the setter.
            prev_switching = bool(getattr(view, "switching", False))
            view.switching = True
            try:
                now = time.monotonic()
                view.empty_echo_guard_until = max(
                    getattr(view, "empty_echo_guard_until", 0.0),
                    now + _ROBOT_DROPDOWN_SNAP_GUARD_S,
                )
                self._cleanup_client_control_ui(view)
                view.selected_robot_topic = None
                view.controls_bound = False
                view.has_queued_robot = False
                view.queued_robot_topic = None
                try:
                    self._set_client_robot_dropdown(view, None)
                except Exception as e:
                    logger.debug(f"Client {view.client_id} picker reset failed: {e}")
            finally:
                view.switching = prev_switching
        if self._selected_robot_topic == topic:
            self._selected_robot_topic = None
        if self._active_session_key == topic:
            self._cleanup_control_ui()
            self._bind_session(None)
        with self._scene_lock:
            safe_remove(session.urdf_vis, label="session URDF")
            safe_remove(session.robot_base_frame, label="session base frame")
            self._ensure_scene_environment()
        try:
            if session.interface.is_connected:
                session.interface.disconnect()
        except Exception as e:
            logger.debug(f"Error disconnecting session interface: {e}")

    def _destroy_all_sessions(self) -> None:
        for topic in list(self._robot_sessions.keys()):
            self._destroy_session(topic)
    
    def _parse_urdf_string(self, urdf_string: str, urdf_hash: Optional[str] = None):
        """Reload the active session's URDF visualization after a description change."""
        if not urdf_string or not urdf_string.strip():
            logger.warning("URDF string is empty, skipping parse")
            return
        if not self._active_session_key or self._active_session_key not in self._robot_sessions:
            logger.warning("No active robot session; cannot reload URDF visualization")
            return

        session = self._robot_sessions[self._active_session_key]
        try:
            logger.info("URDF changed for active session, rebuilding visualization...")
            self._cleanup_control_ui()
            with self._scene_lock:
                safe_remove(session.urdf_vis, label="old URDF visualization")
                safe_remove(session.robot_base_frame, label="old robot base frame")

            (
                urdf,
                urdf_all_joint_names,
                urdf_actuated_joint_names,
                mimic_joint_info,
                joint_name_to_urdf_index,
            ) = self._load_urdf_model(urdf_string, load_collision_meshes=True)
            robot_base_frame, urdf_vis, urdf_root_link = self._create_urdf_scene(
                urdf, session.root_node_name
            )

            session.urdf = urdf
            session.urdf_string = urdf_string
            session.urdf_vis = urdf_vis
            session.robot_base_frame = robot_base_frame
            session.urdf_root_link = urdf_root_link
            session.urdf_hash = urdf_hash or session.urdf_hash
            session.urdf_all_joint_names = urdf_all_joint_names
            session.urdf_actuated_joint_names = urdf_actuated_joint_names
            session.mimic_joint_info = mimic_joint_info
            session.joint_name_to_urdf_index = joint_name_to_urdf_index
            session.visible = True

            self._bind_session(session)
            logger.info("✅ URDF parsed successfully")
            self._update_urdf_display()
            self._refresh_viz_frame_dropdown(keep_selection=True)
            for view in self._client_views.values():
                if view.selected_robot_topic == session.robot_description_topic:
                    self._reinitialize_client_panels(view)
        except Exception as e:
            logger.error(f"Failed to parse URDF: {e}", exc_info=True)
            logger.error(f"URDF data length: {len(urdf_string) if urdf_string else 0}")
            if urdf_string:
                logger.error(f"URDF data preview (first 500 chars): {urdf_string[:500]}")
            return
    
    def _create_ros2_interface(
        self,
        *,
        topic_prefix: str = "",
        robot_description_topic: str = "/robot_description",
        joint_states_topic: Optional[str] = None,
    ) -> ROS2RobotInterface:
        """Create and connect a ROS2RobotInterface for one robot namespace."""
        # Put the node in the robot namespace so TransformListener can remap
        # /tf -> /{ns}/tf (see ROS2RobotInterface.connect).
        node_namespace = topic_prefix.strip("/") if topic_prefix else ""
        interface_config = ROS2RobotInterfaceConfig(
            joint_states_topic=joint_states_topic or self.config.joint_states_topic,
            node_name=self._session_ros_node_name(topic_prefix),
            namespace=node_namespace,
            gripper_enabled=self.config.enable_gripper_panel,
            # Keep `is_connected` about the ROS connection, not about a brief
            # joint-state gap: stale data is tracked separately via message
            # timestamps (session pruning), and a transient timeout must not
            # make panels believe the interface is dead.
            joint_state_timeout=0.0,
            topic_prefix=topic_prefix,
            robot_description_topic=robot_description_topic,
            nav_enabled=False,
            # Reuse the startup/refresh graph snapshot instead of re-settling.
            prefetched_topics=self._last_graph_topics,
            prefetched_actions=self._last_graph_actions,
            # Visualization never needs controller joint order to block connect.
            sync_controller_params=False,
        )
        interface = ROS2RobotInterface(interface_config)
        if self.config.auto_connect:
            interface.connect()
            logger.info(
                "Connected to ROS2 Robot Interface "
                f"(node={interface_config.node_name!r}, topic_prefix={topic_prefix!r}, "
                f"description={robot_description_topic})"
            )
        return interface

    def _init_ros2_interface(
        self,
        *,
        topic_prefix: str = "",
        robot_description_topic: str = "/robot_description",
        joint_states_topic: Optional[str] = None,
    ):
        """Initialize ROS2 Robot Interface and bind it as the active interface."""
        self.ros2_interface = self._create_ros2_interface(
            topic_prefix=topic_prefix,
            robot_description_topic=robot_description_topic,
            joint_states_topic=joint_states_topic,
        )

    def _empty_workspace_label(self) -> str:
        return self.translator("empty_workspace")

    def _default_workspace_label(self) -> str:
        """Label for a robot published at the root, with no namespace."""
        return self.translator("default_workspace")

    def _namespace_label_for_topic(self, topic: str) -> str:
        """Dropdown label: namespace only (``/g1d``), not ``.../robot_description``."""
        try:
            prefix = topic_prefix_from_robot_description(topic)
        except ValueError:
            prefix = topic.rsplit("/", 1)[0] if topic.endswith("/robot_description") else topic
        if not prefix:
            return self._default_workspace_label()
        return prefix if prefix.startswith("/") else f"/{prefix}"

    def _topic_prefix_of(self, topic: str) -> str:
        """Namespace of a robot_description topic ("" for the root workspace)."""
        try:
            return topic_prefix_from_robot_description(topic)
        except ValueError:
            return ""

    def _robot_picker_topics(self) -> list[str]:
        """Robot topics offered by both pickers (discovered + cached sessions)."""
        topics = list(self._discovered_robot_topics)
        for topic in self._robot_sessions:
            if topic not in topics:
                topics.append(topic)
        if getattr(self.config, "prefer_namespaced_robots", True):
            namespaced = [t for t in topics if self._topic_prefix_of(t)]
            if namespaced:
                # A root-level /robot_description next to namespaced robots is
                # usually the simulator's default publisher, not the robot being
                # driven; offering it adds an unrelated robot to the scene.
                topics = namespaced
        return topics

    def _prune_root_robot_sessions(self) -> None:
        """Drop a cached root-workspace robot once namespaced robots are known."""
        if not getattr(self.config, "prefer_namespaced_robots", True):
            return
        if not any(self._topic_prefix_of(t) for t in self._discovered_robot_topics):
            return
        removed_any = False
        for topic in list(self._robot_sessions):
            if self._topic_prefix_of(topic):
                continue
            logger.info(
                "Removing default-workspace robot %s: namespaced robots are "
                "published (prefer_namespaced_robots=True)",
                topic,
            )
            self._destroy_session(topic)
            removed_any = True
            if topic in self._discovered_robot_topics:
                self._discovered_robot_topics.remove(topic)
            if topic == self._selected_robot_topic:
                self._selected_robot_topic = None
            for view in list(self._client_views.values()):
                if view.switching or view.selected_robot_topic != topic:
                    continue
                self._cleanup_client_control_ui(view)
                view.selected_robot_topic = None
        if removed_any:
            self._refresh_robot_pickers()

    def _robot_dropdown_options(self) -> list[str]:
        """Labels for the server-level picker; always offers the empty entry."""
        labels = [self._empty_workspace_label()]
        for topic in self._robot_picker_topics():
            label = self._namespace_label_for_topic(topic)
            if label not in labels:
                labels.append(label)
        return labels

    def _client_robot_dropdown_options(self, view: ClientView) -> list[str]:
        """Labels for one browser's picker.

        The empty entry is only offered while nothing is bound. Keeping it around
        after a load means a browser-side echo of ``options[0]`` looks like a
        deliberate "unload" and tears the freshly loaded robot down again.
        """
        labels: list[str] = []
        for topic in self._robot_picker_topics():
            label = self._namespace_label_for_topic(topic)
            if label not in labels:
                labels.append(label)
        if not labels or view.selected_robot_topic is None:
            labels.insert(0, self._empty_workspace_label())
        return labels

    def _dropdown_value_for_topic(self, topic: Optional[str]) -> str:
        if not topic:
            return self._empty_workspace_label()
        return self._namespace_label_for_topic(topic)

    def _topic_from_dropdown_value(self, value: str) -> Optional[str]:
        if value == self._empty_workspace_label() or value == _EMPTY_WORKSPACE_VALUE:
            return None
        # Cached sessions may outlive graph discovery; mirror the picker options.
        candidates = self._robot_picker_topics()
        for topic in candidates:
            if self._namespace_label_for_topic(topic) == value:
                return topic
        # Back-compat if an old full topic string is still selected.
        if value in candidates:
            return value
        if value in ("/", self._default_workspace_label()):
            # Only honour the root workspace while it is actually offered.
            return "/robot_description" if "/robot_description" in candidates else None
        ns = value if value.startswith("/") else f"/{value}"
        return f"{ns}/robot_description"

    def _scan_robot_description_topics(self) -> list[str]:
        """Scan the ROS graph once and keep the snapshot for interface connects."""
        try:
            with GraphSnapshot("ros2_vis_graph_scan") as snapshot:
                graph_topics = snapshot.topic_names(
                    settle_s=0.05, deadline_s=0.3
                )
                graph_actions = snapshot.actions()
                topics = snapshot.robot_description_topics()
            self._last_graph_topics = graph_topics
            self._last_graph_actions = graph_actions
            self._last_graph_scan_ts = time.monotonic()
            logger.info(
                "Discovered %d robot_description topic(s): %s "
                "(graph snapshot: %d topics, %d actions)",
                len(topics), topics, len(graph_topics), len(graph_actions),
            )
            return topics
        except Exception as e:
            logger.warning(f"Failed to discover robot_description topics: {e}")
            self._last_graph_topics = None
            self._last_graph_actions = None
            return []

    def _set_robot_picker_enabled(self, enabled: bool) -> None:
        for handle in (
            self._robot_dropdown,
            self._refresh_robots_button,
            self._viz_frame_dropdown,
            self._refresh_viz_frames_button,
        ):
            if handle is None:
                continue
            try:
                handle.disabled = not enabled
            except Exception:
                pass

    def _fixed_viz_frame_label(self) -> str:
        return self.translator("viz_frame_fixed")

    def _viz_frame_dropdown_options(self) -> list[str]:
        """Build dropdown options: fixed label + preferred + discovered TF frames."""
        options: list[str] = [self._fixed_viz_frame_label()]
        seen = {_VIZ_FRAME_FIXED, self._fixed_viz_frame_label()}
        for name in list(_PREFERRED_VIZ_FRAMES) + list(self._discovered_viz_frames):
            if not name or name in seen:
                continue
            options.append(name)
            seen.add(name)
        if (
            self._urdf_root_link
            and self._urdf_root_link not in seen
            and self._urdf_root_link != self._fixed_viz_frame_label()
        ):
            options.append(self._urdf_root_link)
        return options

    def _dropdown_value_for_viz_frame(self, frame: str) -> str:
        if not frame or frame == _VIZ_FRAME_FIXED:
            return self._fixed_viz_frame_label()
        return frame

    def _viz_frame_from_dropdown_value(self, value: str) -> str:
        if value == self._fixed_viz_frame_label() or value == _VIZ_FRAME_FIXED:
            return _VIZ_FRAME_FIXED
        return value

    def _list_tf_frame_names(self) -> list[str]:
        """Union of TF frame ids across every cached robot's namespaced TF tree."""
        frames: set[str] = set()

        def _collect(iface: Optional[ROS2RobotInterface]) -> None:
            if iface is None or not iface.is_connected:
                return
            tf_buffer = getattr(iface, "tf_buffer", None)
            if tf_buffer is None:
                return
            try:
                import yaml

                raw = tf_buffer.all_frames_as_yaml()
                data = yaml.safe_load(raw) if raw else None
                if isinstance(data, dict):
                    frames.update(str(k) for k in data.keys())
            except Exception as e:
                logger.debug(f"Failed to list TF frames: {e}")

        for session in self._robot_sessions.values():
            _collect(session.interface)
        if not self._robot_sessions:
            _collect(self.ros2_interface)
        return sorted(frames)

    def _sync_client_viz_frame_dropdowns(self, options: list[str], selected_display: str) -> None:
        for view in self._client_views.values():
            if view.viz_frame_dropdown is None:
                continue
            try:
                view.viz_frame_dropdown.options = options
                view.viz_frame_dropdown.value = selected_display
            except Exception as e:
                logger.debug(f"Failed to sync client viz-frame dropdown: {e}")

    def _prefer_mobile_viz_frame(self) -> Optional[str]:
        """Pick world/map/odom when present so mobile bases share the marker frame."""
        frames = set(self._discovered_viz_frames) or set(self._list_tf_frame_names())
        for name in ("world", "map", "odom"):
            if name in frames:
                return name
        return None

    def _refresh_viz_frame_dropdown(self, *, keep_selection: bool = True) -> None:
        previous = self._selected_viz_frame if keep_selection else _VIZ_FRAME_FIXED
        self._discovered_viz_frames = self._list_tf_frame_names()
        # If still on FIXED with no explicit config, auto-promote to world/map/odom
        # so multi-robot meshes and OCS2 markers share the same ground plane.
        if (
            previous == _VIZ_FRAME_FIXED
            and not (self.config.visualization_frame or "").strip()
        ):
            preferred = self._prefer_mobile_viz_frame()
            if preferred:
                previous = preferred
                self._selected_viz_frame = preferred
                self.config.visualization_frame = preferred
                logger.info(
                    "Auto-selected visualization frame %r (mobile base / OCS2 height align)",
                    preferred,
                )
                self._update_robot_base_from_tf()
                self._sync_marker_scene_context()
        options = self._viz_frame_dropdown_options()
        selected_display = self._dropdown_value_for_viz_frame(previous)
        if selected_display not in options:
            # Keep an explicitly configured / previously chosen TF frame even if
            # it is not in the graph yet (e.g. world before localization starts).
            if previous and previous != _VIZ_FRAME_FIXED and previous not in options:
                options = options + [previous]
                selected_display = previous
            else:
                selected_display = self._fixed_viz_frame_label()
                previous = _VIZ_FRAME_FIXED
        self._selected_viz_frame = (
            _VIZ_FRAME_FIXED
            if selected_display == self._fixed_viz_frame_label()
            else selected_display
        )
        self.config.visualization_frame = (
            "" if self._selected_viz_frame == _VIZ_FRAME_FIXED else self._selected_viz_frame
        )
        if self._viz_frame_dropdown is not None:
            try:
                self._viz_frame_dropdown.options = options
                self._viz_frame_dropdown.value = selected_display
            except Exception as e:
                logger.warning(f"Failed to update visualization frame dropdown: {e}")
        self._sync_client_viz_frame_dropdowns(options, selected_display)

    def _on_refresh_viz_frames_clicked(self) -> None:
        self._refresh_viz_frame_dropdown(keep_selection=True)
        logger.info(
            "Visualization frames refreshed (%d TF frame(s))",
            len(self._discovered_viz_frames),
        )

    def _sync_marker_scene_context(self) -> None:
        """Push current viz-frame / URDF-root into every marker manager."""
        viz = (
            ""
            if self._selected_viz_frame == _VIZ_FRAME_FIXED
            else self._selected_viz_frame
        )
        for view in self._client_views.values():
            if view.marker_manager is None:
                continue
            root = None
            if view.selected_robot_topic and view.selected_robot_topic in self._robot_sessions:
                root = self._robot_sessions[view.selected_robot_topic].urdf_root_link
            else:
                root = self._urdf_root_link
            view.marker_manager.set_scene_context(
                visualization_frame=viz,
                urdf_root_link=root,
            )
        if self._marker_manager is not None:
            self._marker_manager.set_scene_context(
                visualization_frame=viz,
                urdf_root_link=self._urdf_root_link,
            )

    def _on_viz_frame_dropdown_changed(self, value: str) -> None:
        frame = self._viz_frame_from_dropdown_value(value)
        if frame == self._selected_viz_frame:
            return
        self._selected_viz_frame = frame
        self.config.visualization_frame = (
            "" if frame == _VIZ_FRAME_FIXED else frame
        )
        logger.info(
            "Visualization frame set to %s",
            "URDF root (fixed)" if frame == _VIZ_FRAME_FIXED else frame,
        )
        if frame == _VIZ_FRAME_FIXED:
            self._reset_robot_base_pose()
        else:
            self._update_robot_base_from_tf()
        self._sync_marker_scene_context()
        # Keep every browser's viz-frame picker in sync (shared scene pose).
        selected_display = self._dropdown_value_for_viz_frame(frame)
        options = self._viz_frame_dropdown_options()
        if selected_display not in options:
            options = options + [selected_display]
        self._sync_client_viz_frame_dropdowns(options, selected_display)

    def _resolve_urdf_root_link(self) -> Optional[str]:
        if self.urdf is None:
            return None
        try:
            if hasattr(self.urdf, "base_link") and self.urdf.base_link:
                return str(self.urdf.base_link)
        except Exception:
            pass
        try:
            scene = getattr(self.urdf, "scene", None)
            if scene is not None and hasattr(scene, "graph"):
                base = scene.graph.base_frame
                if base:
                    return str(base)
        except Exception:
            pass
        return None

    def _reset_robot_base_pose(self) -> None:
        """Reset every session URDF root to the scene origin."""
        for session in self._robot_sessions.values():
            try:
                session.robot_base_frame.position = (0.0, 0.0, 0.0)
                session.robot_base_frame.wxyz = (1.0, 0.0, 0.0, 0.0)
                session.last_base_pose = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
                if hasattr(session, "render_sync"):
                    session.render_sync.reset()
            except Exception as e:
                logger.debug(f"Failed to reset robot base pose: {e}")
        if self._robot_base_frame is not None and not self._robot_sessions:
            try:
                self._robot_base_frame.position = (0.0, 0.0, 0.0)
                self._robot_base_frame.wxyz = (1.0, 0.0, 0.0, 0.0)
            except Exception as e:
                logger.debug(f"Failed to reset robot base pose: {e}")

    @staticmethod
    def _atomic_context(handle: object):
        atomic_fn = getattr(handle, "atomic", None)
        if callable(atomic_fn):
            return atomic_fn()
        return contextlib.nullcontext()

    @staticmethod
    def _flush_handle(handle: object) -> None:
        flush_fn = getattr(handle, "flush", None)
        if callable(flush_fn):
            try:
                flush_fn()
            except Exception as e:
                logger.debug("Viser flush failed: %s", e)

    @staticmethod
    def _get_fast_urdf_updater(session: RobotSession) -> Optional[FastUrdfUpdater]:
        urdf_vis = getattr(session, "urdf_vis", None)
        if urdf_vis is None:
            return None
        if getattr(session, "_fast_urdf_checked_vis", None) is not urdf_vis:
            session.fast_urdf_updater = FastUrdfUpdater.from_viser_urdf(urdf_vis)
            session._fast_urdf_checked_vis = urdf_vis
        return getattr(session, "fast_urdf_updater", None)

    @staticmethod
    def _transform_stamp_ns(transform: object) -> int:
        header = getattr(transform, "header", None)
        stamp = getattr(header, "stamp", None)
        if stamp is None:
            return 0
        sec = int(getattr(stamp, "sec", 0))
        nsec = int(getattr(stamp, "nanosec", 0))
        if sec <= 0 and nsec <= 0:
            return 0
        return sec * 1_000_000_000 + nsec

    def _lookup_transform_quiet(
        self,
        target_frame: str,
        source_frame: str,
        interface: Optional[ROS2RobotInterface] = None,
        *,
        stamp_ns: Optional[int] = None,
    ):
        """TF lookup without spamming warnings on missing transforms."""
        iface = interface if interface is not None else self.ros2_interface
        if iface is None or not iface.is_connected:
            return None
        tf_buffer = getattr(iface, "tf_buffer", None)
        if tf_buffer is None:
            return None
        try:
            from rclpy.time import Time

            if stamp_ns is not None and stamp_ns > 0:
                try:
                    return tf_buffer.lookup_transform(
                        target_frame, source_frame, Time(nanoseconds=int(stamp_ns))
                    )
                except Exception:
                    pass
            return tf_buffer.lookup_transform(target_frame, source_frame, Time())
        except Exception:
            return None

    def _apply_session_base_from_tf(self, session: RobotSession) -> None:
        """Place one session's URDF root in the selected visualization frame via TF."""
        frame = self._selected_viz_frame
        if not frame or frame == _VIZ_FRAME_FIXED:
            return
        root_link = session.urdf_root_link
        if not root_link:
            return
        if frame == root_link:
            try:
                session.robot_base_frame.position = (0.0, 0.0, 0.0)
                session.robot_base_frame.wxyz = (1.0, 0.0, 0.0, 0.0)
            except Exception:
                pass
            return

        transform = self._lookup_transform_quiet(
            frame, root_link, interface=session.interface
        )
        if transform is None:
            if session.base_tf_ok:
                session.base_tf_ok = False
                logger.warning(
                    "No TF %s <- %s for %s (simulation stopped?); robot root stays "
                    "at its last pose until TF returns",
                    frame,
                    root_link,
                    session.robot_description_topic,
                )
            return

        if not session.base_tf_ok:
            session.base_tf_ok = True
            logger.info(
                "TF %s <- %s is back for %s",
                frame,
                root_link,
                session.robot_description_topic,
            )
        session.last_data_ts = time.monotonic()
        if getattr(session, "stale_hidden", False):
            self._set_session_stale_hidden(session, False)

        t = transform.transform.translation
        r = transform.transform.rotation
        try:
            session.robot_base_frame.position = (float(t.x), float(t.y), float(t.z))
            session.robot_base_frame.wxyz = (
                float(r.w),
                float(r.x),
                float(r.y),
                float(r.z),
            )
        except Exception as e:
            logger.debug(f"Failed to apply robot base TF pose: {e}")

    def _update_robot_base_from_tf(self) -> None:
        """Update every cached robot root from TF (shared scene)."""
        for session in self._robot_sessions.values():
            self._apply_session_base_from_tf(session)

    def _refresh_robot_dropdown(self, *, select_topic: Optional[str] = None) -> None:
        """Refresh discovered robots and update the dropdown options."""
        attempted = getattr(self, "_attempted_mode_upgrades", None)
        if attempted is not None:
            attempted.clear()
        self._discovered_robot_topics = self._scan_robot_description_topics()
        self._prune_root_robot_sessions()
        if select_topic is not None:
            self._selected_robot_topic = select_topic
        options = self._robot_dropdown_options()
        initial = self._dropdown_value_for_topic(self._selected_robot_topic)
        if initial not in options:
            initial = self._empty_workspace_label()
            self._selected_robot_topic = None
        if self._robot_dropdown is not None:
            try:
                self._robot_dropdown.options = options
                self._robot_dropdown.value = initial
            except Exception as e:
                logger.warning(f"Failed to update robot dropdown: {e}")

    def _on_refresh_robots_clicked(self) -> None:
        if self._switching_robot:
            return
        self._auto_load_suppressed = False
        previous = self._selected_robot_topic
        self._refresh_robot_dropdown(select_topic=previous)
        self._next_stale_check = 0.0
        self._maybe_prune_stale_sessions()
        self._refresh_viz_frame_dropdown(keep_selection=True)
        logger.info("Robot list refreshed")

    def _on_robot_dropdown_changed(self, value: str) -> None:
        if self._switching_robot:
            return
        topic = self._topic_from_dropdown_value(value)
        if topic == self._selected_robot_topic:
            return
        # Explicit user action: picking a robot enables auto-discovery again;
        # explicitly selecting the empty workspace suppresses it.
        self._auto_load_suppressed = topic is None
        self._request_robot_switch(topic)

    def _on_client_robot_dropdown_changed(self, view: ClientView, value: str) -> None:
        if view.restoring_dropdown:
            return
        topic = self._topic_from_dropdown_value(value)
        if view.switching or self._switching_robot:
            # Keep the load already in progress. A snap to the empty option
            # is not a request to unload; another namespace can be queued.
            if topic is not None:
                view.queued_robot_topic = topic
                view.has_queued_robot = True
            return
        if topic is None and time.monotonic() < getattr(view, "empty_echo_guard_until", 0.0):
            # Echo of a programmatic reset after a session was destroyed. This is
            # not the user choosing the empty workspace, so it must not suppress
            # auto-discovery or request an extra empty-workspace switch.
            logger.info(
                "Ignoring programmatic empty-workspace echo for client %s",
                view.client_id,
            )
            return
        if topic is None and view.controls_bound:
            # The empty entry is not offered while a robot is bound, so this is a
            # browser echo (empty string or an options[0] snap), never a user pick.
            logger.info(
                "Ignoring empty-workspace picker echo for client %s (keeping %s)",
                view.client_id,
                view.selected_robot_topic,
            )
            self._restore_client_robot_dropdown(view)
            return
        if (
            view.snap_guard_label is not None
            and value == view.snap_guard_label
            and time.monotonic() < view.snap_guard_until
        ):
            # Echo of the first option we just wrote; treat it as a no-op.
            logger.info(
                "Ignoring picker echo %r for client %s (%.1fs left in guard)",
                value,
                view.client_id,
                view.snap_guard_until - time.monotonic(),
            )
            self._restore_client_robot_dropdown(view)
            return
        if topic == view.selected_robot_topic and view.controls_bound:
            return
        if topic is None:
            logger.info(
                "Client %s requested empty workspace (nothing bound before)",
                view.client_id,
            )
            self._auto_load_suppressed = True
        else:
            self._auto_load_suppressed = False
        self._request_robot_switch(topic, client_view=view)

    def _restore_client_robot_dropdown(self, view: ClientView) -> None:
        """Put the picker back on the bound robot without treating it as a click."""
        view.restoring_dropdown = True
        try:
            self._set_client_robot_dropdown(view, view.selected_robot_topic)
        finally:
            view.restoring_dropdown = False

    def _set_client_robot_dropdown(
        self, view: ClientView, topic: Optional[str]
    ) -> None:
        """Show ``topic`` on this browser's picker without treating it as a click."""
        dropdown = view.robot_dropdown
        if dropdown is None:
            return
        if topic is None:
            # A reset to the empty entry is programmatic; arm the echo guard
            # before mutating options/value (the browser can echo mid-write).
            view.empty_echo_guard_until = max(
                getattr(view, "empty_echo_guard_until", 0.0),
                time.monotonic() + _ROBOT_DROPDOWN_SNAP_GUARD_S,
            )
        label = self._dropdown_value_for_topic(topic)
        options = self._client_robot_dropdown_options(view)
        if label not in options:
            options = options + [label]
        wrote = False
        try:
            if list(dropdown.options) != options:
                dropdown.options = options
                wrote = True
        except Exception as e:
            logger.warning(f"Failed to extend client robot dropdown: {e}")
            return
        try:
            if dropdown.value != label:
                dropdown.value = label
                wrote = True
        except Exception as e:
            logger.warning(f"Failed to set client robot dropdown: {e}")
        now = time.monotonic()
        if wrote:
            view.last_dropdown_write_ts = now
        if wrote and topic:
            view.snap_guard_label = options[0] if options else None
            view.snap_guard_until = now + _ROBOT_DROPDOWN_SNAP_GUARD_S
        if topic is None:
            # Reset after a destroyed/stale session: the browser will echo the
            # empty value; that must not look like a deliberate unload.
            view.empty_echo_guard_until = now + _ROBOT_DROPDOWN_SNAP_GUARD_S

    def _request_robot_switch(
        self,
        robot_description_topic: Optional[str],
        *,
        client_view: Optional[ClientView] = None,
    ) -> None:
        """Switch robot on a background thread (connect may take several seconds)."""
        with self._robot_switch_lock:
            if self._switching_robot:
                if client_view is not None and robot_description_topic is not None:
                    client_view.queued_robot_topic = robot_description_topic
                    client_view.has_queued_robot = True
                return
            self._switching_robot = True
            self._switching_since = time.monotonic()
            if client_view is not None:
                client_view.switching = True
        if client_view is not None:
            self._set_client_picker_enabled(client_view, False)
        else:
            self._set_robot_picker_enabled(False)
        thread = threading.Thread(
            target=self._switch_robot,
            kwargs={
                "robot_description_topic": robot_description_topic,
                "client_view": client_view,
                "switch_claimed": True,
            },
            daemon=True,
            name="ros2-viser-robot-switch",
        )
        thread.start()

    def _unload_current_robot(self) -> None:
        """Deprecated path: deactivate UI only and keep sessions cached."""
        self._deactivate_current_session()

    def _wait_for_robot_description(
        self,
        timeout: Optional[float] = None,
        interface: Optional[ROS2RobotInterface] = None,
    ) -> Optional[str]:
        """Poll interface for a non-empty robot description string."""
        iface = interface if interface is not None else self.ros2_interface
        max_wait_time = self.config.robot_description_timeout if timeout is None else timeout
        wait_indefinitely = max_wait_time == 0.0
        start_time = time.time()
        last_status_time = start_time
        check_interval = 2.0

        while self._running:
            if not wait_indefinitely and (time.time() - start_time) >= max_wait_time:
                break
            if iface is not None and iface.is_connected:
                try:
                    description = iface.get_robot_description()
                    if description and description.strip():
                        return description
                except Exception as e:
                    logger.debug(f"Error getting robot description: {e}")
            elapsed = time.time() - start_time
            if time.time() - last_status_time >= check_interval:
                if wait_indefinitely:
                    logger.info(
                        f"Still waiting for robot description... ({elapsed:.1f}s, waiting indefinitely)"
                    )
                else:
                    logger.info(
                        f"Still waiting for robot description... ({elapsed:.1f}s / {max_wait_time:.1f}s)"
                    )
                last_status_time = time.time()
            time.sleep(0.1)
        return None

    def _load_urdf_model(
        self,
        urdf_string: str,
        *,
        load_collision_meshes: Optional[bool] = None,
    ) -> tuple[
        yourdfpy.URDF,
        list[str],
        list[str],
        dict,
        dict[str, int],
    ]:
        """Parse a URDF string into a model and joint metadata (no scene side effects)."""
        urdf_io = StringIO(urdf_string)
        if load_collision_meshes is None:
            load_collision_meshes = bool(
                getattr(self.config, "load_collision_meshes", False)
            )
        try:
            urdf = yourdfpy.URDF.load(
                urdf_io,
                build_scene_graph=True,
                load_collision_meshes=load_collision_meshes,
                build_collision_scene_graph=load_collision_meshes,
            )
        except (AttributeError, TypeError) as e:
            if "build_scene_graph" in str(e) or "unexpected keyword" in str(e) or "load_collision_meshes" in str(e):
                urdf_io.seek(0)
                try:
                    urdf = yourdfpy.URDF.load(
                        urdf_io,
                        build_scene_graph=True,
                        load_collision_meshes=load_collision_meshes,
                        build_collision_scene_graph=load_collision_meshes,
                    )
                except (AttributeError, TypeError):
                    urdf_io.seek(0)
                    urdf = yourdfpy.URDF.load(urdf_io)
            else:
                raise

        # Prefer yourdfpy's actuated order: ViserUrdf.update_cfg() expects either
        # that sequence or a name->value dict (NOT joint_map iteration order).
        urdf_actuated_joint_names = list(getattr(urdf, "actuated_joint_names", []) or [])
        if not urdf_actuated_joint_names:
            urdf_actuated_joint_names = [
                name
                for name, joint in urdf.joint_map.items()
                if joint.type in ("revolute", "prismatic", "continuous")
                and joint.mimic is None
            ]
        urdf_all_joint_names = [j.name for j in urdf.robot.joints]
        mimic_joint_info: dict = {}
        for joint_name, joint in urdf.joint_map.items():
            if joint.mimic is not None:
                mimicked_joint = joint.mimic.joint
                multiplier = joint.mimic.multiplier if joint.mimic.multiplier is not None else 1.0
                offset = joint.mimic.offset if joint.mimic.offset is not None else 0.0
                if mimicked_joint in urdf.joint_map:
                    mimic_joint_info[joint_name] = (mimicked_joint, multiplier, offset)
        # Index into actuated configuration vector (what update_cfg consumes).
        joint_name_to_urdf_index = {
            name: i for i, name in enumerate(urdf_actuated_joint_names)
        }
        return (
            urdf,
            urdf_all_joint_names,
            urdf_actuated_joint_names,
            mimic_joint_info,
            joint_name_to_urdf_index,
        )

    @staticmethod
    def _urdf_has_collision_geometry(urdf: yourdfpy.URDF) -> bool:
        """True when the URDF declares collision geometry (meshes may be unloaded)."""
        try:
            return any(
                bool(getattr(link, "collisions", None))
                for link in urdf.robot.links
            )
        except Exception:
            return False

    def _create_urdf_scene(
        self,
        urdf: yourdfpy.URDF,
        root_node_name: str,
    ) -> tuple[viser.FrameHandle, ViserUrdf, Optional[str]]:
        """Create parent frame + ViserUrdf under ``root_node_name``."""
        self._ensure_viser_server()
        assert self.server is not None

        has_collision_scene = (
            hasattr(urdf, "collision_scene") and urdf.collision_scene is not None
        )
        has_collision_geometry = has_collision_scene or self._urdf_has_collision_geometry(urdf)
        # Resolve root link from a temporary bind of urdf for helper reuse.
        previous_urdf = self.urdf
        self.urdf = urdf
        urdf_root_link = self._resolve_urdf_root_link()
        self.urdf = previous_urdf

        # Only load collision meshes when the user asked to show them — loading
        # both visual+collision GLBs on every namespace switch floods the client
        # and can drop default lights.
        load_collision = bool(has_collision_scene and self._show_collision)

        with self._scene_lock:
            robot_base_frame = self.server.scene.add_frame(root_node_name, show_axes=False)
            robot_base_frame.position = (0.0, 0.0, 0.0)
            robot_base_frame.wxyz = (1.0, 0.0, 0.0, 0.0)

            urdf_vis = ViserUrdf(
                self.server,
                urdf,
                root_node_name=root_node_name,
                load_meshes=True,
                load_collision_meshes=load_collision,
            )
            # Joint frames start at identity until the first update_cfg(); push a
            # zero configuration so the skeleton is assembled before joint_states.
            try:
                n_actuated = len(getattr(urdf, "actuated_joint_names", []) or [])
                if n_actuated:
                    urdf_vis.update_cfg(np.zeros(n_actuated, dtype=np.float64))
            except Exception as e:
                logger.warning(f"Initial URDF configuration failed for {root_node_name}: {e}")

            if load_collision:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    try:
                        urdf_vis.show_collision = True
                    except Exception:
                        pass
            try:
                urdf_vis.show_visual = self._show_visual
            except Exception:
                pass

            self._ensure_scene_environment()

        if self._show_collision_checkbox is not None:
            # The toggle stays available even when meshes are loaded lazily.
            self._show_collision_checkbox.visible = has_collision_geometry
        return robot_base_frame, urdf_vis, urdf_root_link

    def _activate_session(
        self,
        robot_description_topic: str,
        *,
        client_view: Optional[ClientView] = None,
    ) -> None:
        """Ensure session is visible; bind panels only for the requesting browser."""
        session = self._robot_sessions.get(robot_description_topic)
        if session is None:
            raise KeyError(f"No cached session for {robot_description_topic}")
        if not self._ensure_session_connected(
            session, reason="activating session"
        ):
            raise RuntimeError(
                f"ROS interface for {robot_description_topic} is not connected"
            )

        self._set_session_scene_visible(session, True)
        session.last_activation_ts = time.time()
        self._bind_session(session)
        self._selected_robot_topic = robot_description_topic
        self._update_urdf_display()
        self._update_robot_base_from_tf()
        self._refresh_viz_frame_dropdown(keep_selection=True)

        if client_view is not None:
            client_view.selected_robot_topic = robot_description_topic
            client_view.controls_bound = self._reinitialize_client_panels(client_view)
        # No shared server.gui panels in multi-client mode (option B).
        logger.info("Activated robot session: %s", robot_description_topic)

    def _create_session(self, robot_description_topic: str) -> RobotSession:
        """Connect, parse URDF, build scene, and cache a new robot session."""
        session_t0 = time.perf_counter()
        # Take a fresh graph snapshot before connecting when the cached one is
        # old or does not know this robot. The startup/refresh snapshot may
        # predate a simulation restart (topics/controllers can change); using a
        # stale snapshot made new sessions subscribe to a stale graph and appear
        # "connected but silent". A snapshot taken moments ago (startup/manual
        # refresh) is reused instead of paying for a second scan.
        stale_scan = (
            time.monotonic() - getattr(self, "_last_graph_scan_ts", 0.0) > 2.0
        )
        if (
            stale_scan
            or robot_description_topic not in self._discovered_robot_topics
            or self._last_graph_topics is None
        ):
            try:
                self._discovered_robot_topics = self._scan_robot_description_topics()
            except Exception as e:
                logger.warning(f"Graph rescan before session creation failed: {e}")
        topic_prefix = topic_prefix_from_robot_description(robot_description_topic)
        root_node_name = self._session_root_node_name(robot_description_topic)
        # joint_states resolved in connect(): prefer /{prefix}/joint_states;
        # with node namespace set, no global /joint_states fallback.
        interface = self._create_ros2_interface(
            topic_prefix=topic_prefix,
            robot_description_topic=robot_description_topic,
            joint_states_topic=None,
        )
        robot_base_frame = None
        urdf_vis = None
        t_connect = time.perf_counter()
        try:
            description = self._wait_for_robot_description(interface=interface)
            t_wait = time.perf_counter()
            if not description:
                raise TimeoutError(
                    f"Failed to receive robot description from {robot_description_topic}"
                )

            urdf_hash = hashlib.md5(description.encode()).hexdigest()
            logger.info(
                f"✅ Received robot description (length: {len(description)} characters)"
            )
            (
                urdf,
                urdf_all_joint_names,
                urdf_actuated_joint_names,
                mimic_joint_info,
                joint_name_to_urdf_index,
            ) = self._load_urdf_model(description)
            t_parse = time.perf_counter()
            logger.info("✅ URDF parsed successfully")

            robot_base_frame, urdf_vis, urdf_root_link = self._create_urdf_scene(
                urdf, root_node_name
            )
            t_scene = time.perf_counter()
            session = RobotSession(
                robot_description_topic=robot_description_topic,
                topic_prefix=topic_prefix,
                root_node_name=root_node_name,
                interface=interface,
                urdf=urdf,
                urdf_vis=urdf_vis,
                robot_base_frame=robot_base_frame,
                urdf_root_link=urdf_root_link,
                urdf_hash=urdf_hash,
                urdf_string=description,
                urdf_all_joint_names=urdf_all_joint_names,
                urdf_actuated_joint_names=urdf_actuated_joint_names,
                mimic_joint_info=mimic_joint_info,
                joint_name_to_urdf_index=joint_name_to_urdf_index,
                visible=True,
                render_sync=RenderClockSync(
                    render_delay_sec=float(
                        getattr(self.config, "render_delay_sec", 0.03) or 0.0
                    )
                ),
            )
            session.is_wbc = bool(getattr(interface, "is_wbc", False))
            session.wbc_body_topic = bool(
                getattr(interface, "_wbc_has_body_joint_topic", False)
            )
            session.wbc_head_topic = bool(
                getattr(interface, "_wbc_has_head_joint_topic", False)
            )
            session.has_right_arm = getattr(interface, "right_arm_handler", None) is not None
            try:
                session.hud = SessionHud(
                    interface,
                    enable_error=bool(getattr(self.config, "enable_error_hud", True)),
                    enable_teleop=bool(getattr(self.config, "enable_teleop_hud", True)),
                    transparent=bool(getattr(self.config, "hud_transparent", True)),
                )
                session.hud.start()
            except Exception as e:
                logger.warning(f"HUD telemetry unavailable for {robot_description_topic}: {e}")
                session.hud = None
            self._robot_sessions[robot_description_topic] = session
            if os.environ.get("ROS2_VISER_STARTUP_LOG"):
                logger.info(
                    "[startup] session %s: connect=%.3fs wait_description=%.3fs "
                    "urdf_parse=%.3fs scene_build=%.3fs total=%.3fs",
                    robot_description_topic,
                    t_connect - session_t0,
                    t_wait - t_connect,
                    t_parse - t_wait,
                    t_scene - t_parse,
                    time.perf_counter() - session_t0,
                )
            return session
        except Exception:
            safe_remove(urdf_vis, label="partial URDF visualization")
            safe_remove(robot_base_frame, label="partial robot base frame")
            try:
                if interface.is_connected:
                    interface.disconnect()
            except Exception:
                pass
            raise

    def _cleanup_client_control_ui(self, view: ClientView) -> None:
        """Tear down one browser's panels/markers/HUD."""
        hud_panel = getattr(view, "hud_panel", None)
        if hud_panel is not None:
            try:
                hud_panel.remove()
            except Exception as e:
                logger.debug(f"Error removing client HUD panel: {e}")
            view.hud_panel = None
            view.hud_handle = None
        else:
            hud_handle = getattr(view, "hud_handle", None)
            if hud_handle is not None:
                try:
                    hud_handle.remove()
                except Exception as e:
                    logger.debug(f"Error removing client HUD: {e}")
                view.hud_handle = None
        view.hud_last_markdown = ""
        view.hud_last_visible = False
        if view.marker_manager is not None:
            try:
                view.marker_manager.cleanup()
            except Exception as e:
                logger.warning(f"Error cleaning up client marker manager: {e}")
            view.marker_manager = None
        for attr in (
            "fsm_panel",
            "gripper_panel",
            "joint_panel",
            "hardware_panel",
            "controller_panel",
        ):
            panel = getattr(view, attr)
            if panel is not None:
                try:
                    panel.cleanup()
                except Exception as e:
                    logger.warning(f"Error cleaning up client {attr}: {e}")
                setattr(view, attr, None)
        view.controls_bound = False

    def _reinitialize_client_panels(self, view: ClientView) -> bool:
        """Bind control panels on this client to its selected robot session.

        Returns True when panels were bound; False when the session is gone or
        its interface is unusable (caller must not mark the view as bound).
        """
        prev_switching = bool(getattr(view, "switching", False))
        view.switching = True
        try:
            self._cleanup_client_control_ui(view)
            topic = view.selected_robot_topic
            if not topic or topic not in self._robot_sessions:
                return False
            session = self._robot_sessions[topic]
            if not self._ensure_session_connected(session, reason="panel bind"):
                logger.warning(
                    "Skipping panel bind for %s: ROS interface is not connected",
                    topic,
                )
                return False
            client = view.client
            # Temporarily expose session via convenience attrs for helpers that read self.*
            self._bind_session(session)

            if self.config.enable_fsm_panel:
                view.fsm_panel = FSMPanel(
                    client,
                    session.interface,
                    self.config.fsm_command_topic,
                    self.config,
                )
                view.fsm_panel.initialize()

            if self.config.enable_gripper_panel:
                view.gripper_panel = GripperPanel(client, session.interface)
                view.gripper_panel.initialize()

            if self.config.enable_joint_panel:
                view.joint_panel = JointPanel(client, session.interface, urdf=session.urdf)
                view.joint_panel.initialize()

            if self.config.enable_end_effector_marker:
                marker_manager = EndEffectorMarkerManager(
                    client,
                    session.interface,
                    self.config,
                    self.translator,
                    session.urdf,
                    session.root_node_name,
                    attach_to_urdf_frames=False,
                    marker_path_prefix=f"/client_{view.client_id}/ee",
                )
                marker_manager.set_scene_context(
                    visualization_frame=(
                        ""
                        if self._selected_viz_frame == _VIZ_FRAME_FIXED
                        else self._selected_viz_frame
                    ),
                    urdf_root_link=session.urdf_root_link,
                )
                marker_manager.set_show_current_target_axes(self._show_current_target)
                if view.fsm_panel is not None:
                    marker_dropdown, marker_button = view.fsm_panel.get_marker_controls()
                    if marker_dropdown is not None and marker_button is not None:
                        marker_manager.set_gui_controls(marker_dropdown, marker_button)
                        view.fsm_panel.set_marker_callbacks(
                            lambda _: marker_manager.on_publish_mode_changed(
                                marker_dropdown.value
                            ),
                            lambda _: marker_manager.on_send_button_clicked(),
                        )
                marker_manager.initialize()
                view.marker_manager = marker_manager

            enable_controller = (
                self.config.enable_controller_panel
                if hasattr(self.config, "enable_controller_panel")
                else True
            )
            if enable_controller:
                view.controller_panel = ControllerPanel(client, session.interface)
                view.controller_panel.initialize()

            # Hardware panel still uses shared node discovery via the session interface.
            try:
                nodes = session.interface.list_nodes()
                has_system = any("system" in n["name"].lower() for n in nodes)
                has_m6 = any("m6_ccs_system" in n["name"].lower() for n in nodes)
                if has_system:
                    view.hardware_panel = HardwarePanel(
                        client, session.interface, has_m6_ccs_system=has_m6
                    )
                    view.hardware_panel.initialize()
            except Exception as e:
                logger.debug(f"Client hardware panel skipped: {e}")

            self._init_client_hud(view, session)
            return True
        finally:
            view.switching = prev_switching

    def _init_client_hud(self, view: ClientView, session: RobotSession) -> None:
        """Create this browser's HUD.

        viser >= 1.1 exposes standalone panels (dockable / floating windows), so
        the HUD lives in its own window instead of sharing the control panel.
        Older viser versions fall back to an inline markdown block.
        """
        if getattr(session, "hud", None) is None:
            return
        if not (
            getattr(self.config, "enable_error_hud", True)
            or getattr(self.config, "enable_teleop_hud", True)
        ):
            return
        gui = view.client.gui
        try:
            if hasattr(gui, "add_panel"):
                panel = gui.add_panel(order=-100)
                tab = panel.add_tab("HUD")
                with tab:
                    view.hud_handle = gui.add_markdown("")
                dock = str(getattr(self.config, "hud_panel_dock", "float") or "").lower()
                if dock == "left":
                    panel.dock_left()
                elif dock == "right":
                    panel.dock_right()
                elif dock == "float":
                    panel.float(
                        x=float(getattr(self.config, "hud_panel_float_x", 16.0) or 0.0),
                        y=float(getattr(self.config, "hud_panel_float_y", 16.0) or 0.0),
                    )
                width = float(getattr(self.config, "hud_panel_width", 300.0) or 0.0)
                if width > 0:
                    panel.set_width(width)
                panel.visible = False  # only shown while servo/teleop HUD is active
                view.hud_panel = panel
            else:
                view.hud_handle = gui.add_markdown("", order=-100)
            view.hud_last_update = 0.0
            view.hud_last_markdown = ""
            view.hud_last_visible = False
        except Exception as e:
            logger.warning(f"Client HUD creation failed: {e}")
            view.hud_handle = None
            view.hud_panel = None

    def _update_client_hud(self, view: ClientView) -> None:
        """Refresh one browser's HUD from the shared per-session telemetry."""
        handle = getattr(view, "hud_handle", None)
        if handle is None:
            return
        topic = view.selected_robot_topic
        session = self._robot_sessions.get(topic) if topic else None
        if session is None or getattr(session, "hud", None) is None:
            if view.hud_last_markdown or view.hud_last_visible:
                try:
                    handle.content = ""
                    if getattr(view, "hud_panel", None) is not None:
                        view.hud_panel.visible = False
                    else:
                        handle.visible = False
                except Exception:
                    pass
                view.hud_last_markdown = ""
                view.hud_last_visible = False
            return
        rate = max(1.0, float(getattr(self.config, "hud_rate", 10.0) or 10.0))
        now = time.monotonic()
        if now - view.hud_last_update < 1.0 / rate:
            return
        view.hud_last_update = now
        try:
            markdown, visible = session.hud.render()
        except Exception as e:
            logger.debug(f"HUD render failed for {topic}: {e}")
            return
        try:
            if markdown != view.hud_last_markdown:
                handle.content = markdown
                view.hud_last_markdown = markdown
            if visible != view.hud_last_visible:
                panel = getattr(view, "hud_panel", None)
                if panel is not None:
                    panel.visible = visible
                else:
                    handle.visible = visible
                view.hud_last_visible = visible
        except Exception as e:
            logger.debug(f"HUD update failed: {e}")

    def _set_client_picker_enabled(self, view: ClientView, enabled: bool) -> None:
        for handle in (view.robot_dropdown, view.refresh_robots_button):
            if handle is None:
                continue
            try:
                handle.disabled = not enabled
            except Exception:
                pass

    def _refresh_client_robot_dropdown(self, view: ClientView) -> None:
        if view.robot_dropdown is None:
            return
        options = self._client_robot_dropdown_options(view)
        initial = self._dropdown_value_for_topic(view.selected_robot_topic)
        if initial not in options:
            options = options + [initial]
        try:
            if list(view.robot_dropdown.options) != options:
                view.robot_dropdown.options = options
                now = time.monotonic()
                view.last_dropdown_write_ts = now
                view.snap_guard_label = options[0] if options else None
                view.snap_guard_until = now + _ROBOT_DROPDOWN_SNAP_GUARD_S
            if view.robot_dropdown.value != initial:
                view.robot_dropdown.value = initial
        except Exception as e:
            logger.warning(f"Failed to refresh client robot dropdown: {e}")

    def _switch_robot(
        self,
        robot_description_topic: Optional[str],
        *,
        client_view: Optional[ClientView] = None,
        switch_claimed: bool = False,
    ) -> None:
        """Load/activate a robot session; bind panels for one browser when provided."""
        if not switch_claimed:
            with self._robot_switch_lock:
                if self._switching_robot:
                    return
                self._switching_robot = True
            self._switching_since = time.monotonic()
            if client_view is not None:
                client_view.switching = True
                self._set_client_picker_enabled(client_view, False)
            else:
                self._set_robot_picker_enabled(False)
        bound_topic: Optional[str] = None
        try:
            logger.info(
                "Switching robot to %s (client=%s)",
                robot_description_topic or "empty workspace",
                None if client_view is None else client_view.client_id,
            )

            if robot_description_topic is None:
                if client_view is not None:
                    self._cleanup_client_control_ui(client_view)
                    client_view.selected_robot_topic = None
                else:
                    self._deactivate_current_session()
                    self._selected_robot_topic = None
                logger.info("Empty workspace selected (sessions kept visible/cached)")
                return

            if (
                client_view is not None
                and robot_description_topic == client_view.selected_robot_topic
                and robot_description_topic in self._robot_sessions
                and client_view.controls_bound
            ):
                logger.info("Client already controlling %s", robot_description_topic)
                bound_topic = robot_description_topic
                return

            # Serialize session resolution with _destroy_session (stale prune /
            # root-prune run on other threads). Without this, a prune could
            # destroy the session between the lookup and the activation, leaving
            # panels bound to a freed rcl node ("context is invalid").
            with self._require_session_lock():
                if robot_description_topic in self._robot_sessions:
                    session = self._robot_sessions[robot_description_topic]
                    if not self._ensure_session_connected(
                        session, reason="before robot switch"
                    ):
                        logger.warning(
                            "Dropping unusable session for %s and reloading it",
                            robot_description_topic,
                        )
                        self._destroy_session(robot_description_topic)

                if robot_description_topic not in self._robot_sessions:
                    self._create_session(robot_description_topic)
                    # A root-workspace robot loaded earlier (simulator default) must
                    # not linger next to the namespaced robot we just added.
                    self._prune_root_robot_sessions()
                    # New robot appears for every browser; refresh their pickers.
                    for other in self._client_views.values():
                        if other is not client_view:
                            self._refresh_client_robot_dropdown(other)

                self._activate_session(robot_description_topic, client_view=client_view)
            # Namespace switch rebuilds meshes off the GUI thread; re-assert lights.
            self._ensure_scene_environment()
            bound_topic = robot_description_topic
            if client_view is not None:
                self._set_client_robot_dropdown(client_view, robot_description_topic)
        except Exception as e:
            logger.error(f"Failed to switch robot: {e}", exc_info=True)
            self._ensure_scene_environment()
            if (
                client_view is not None
                and robot_description_topic
                and robot_description_topic in self._robot_sessions
            ):
                # Scene is already up. Bind panels again instead of jumping
                # the picker back to the empty workspace.
                try:
                    self._activate_session(
                        robot_description_topic, client_view=client_view
                    )
                except Exception as retry_error:
                    logger.error(
                        "Panel bind failed for %s: %s",
                        robot_description_topic,
                        retry_error,
                        exc_info=True,
                    )
                    self._cleanup_client_control_ui(client_view)
                client_view.selected_robot_topic = robot_description_topic
                self._set_client_robot_dropdown(client_view, robot_description_topic)
                bound_topic = robot_description_topic
            elif client_view is not None:
                self._cleanup_client_control_ui(client_view)
                client_view.selected_robot_topic = None
                self._set_client_robot_dropdown(client_view, None)
            else:
                self._selected_robot_topic = None
                if self._robot_dropdown is not None:
                    try:
                        self._robot_dropdown.value = self._empty_workspace_label()
                    except Exception:
                        pass
        finally:
            self._skip_reconnect_detection = True
            queued_topic: Optional[str] = None
            # Finalize under the switch lock so a picker click arriving now cannot
            # claim the flag mid-teardown and start a second switch thread.
            with self._robot_switch_lock:
                if client_view is not None and client_view.has_queued_robot:
                    queued_topic = client_view.queued_robot_topic
                    client_view.has_queued_robot = False
                    client_view.queued_robot_topic = None
                if client_view is not None:
                    client_view.switching = False
                    self._set_client_picker_enabled(client_view, True)
                else:
                    self._set_robot_picker_enabled(True)
                self._switching_robot = False
                self._switching_since = 0.0
            if queued_topic and queued_topic != bound_topic:
                # Re-acquires the lock; must run outside the block above.
                self._request_robot_switch(queued_topic, client_view=client_view)
            elif client_view is not None:
                if queued_topic and not client_view.controls_bound:
                    # The queued pick matched what just loaded: bind it rather than
                    # dropping the request silently.
                    self._bind_client_view(client_view, queued_topic)
                else:
                    # A queued pick that lost to the finished switch: make the
                    # picker agree with what is actually bound.
                    self._set_client_robot_dropdown(client_view, bound_topic)
            if bound_topic:
                # A browser may have connected while this load was still running; it
                # would otherwise stay panel-less until the page was refreshed.
                self._bind_waiting_clients(bound_topic)

            pending_reloads: set[str] = set()
            with self._robot_switch_lock:
                if getattr(self, "_pending_mode_reloads", None):
                    pending_reloads = set(self._pending_mode_reloads)
                    self._pending_mode_reloads.clear()
            if pending_reloads:
                for topic in pending_reloads:
                    if topic in self._robot_sessions:
                        self._destroy_session(topic)
                self._invalidate_graph_snapshot()
                next_topic = sorted(pending_reloads)[0]
                logger.info(
                    "Applying queued WBC mode reload for %s", next_topic
                )
                self._request_robot_switch(next_topic)

    def _require_session_lock(self) -> threading.RLock:
        lock = getattr(self, "_session_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._session_lock = lock
        return lock

    def _ensure_session_connected(self, session: RobotSession, *, reason: str = "") -> bool:
        """Return True when the session's ROS interface is usable.

        If a cached session's interface was disconnected (e.g. it was torn down
        while a robot switch was racing), try one reconnect before giving up.
        Callers treat a False result as "session unusable" and recreate it.
        """
        iface = getattr(session, "interface", None)
        if iface is None:
            return False
        try:
            if iface.is_connected:
                return True
        except Exception:
            return False
        if not getattr(self.config, "auto_connect", True):
            return False
        logger.info(
            "Reconnecting cached interface for %s%s",
            session.robot_description_topic,
            f" ({reason})" if reason else "",
        )
        try:
            iface.connect()
        except Exception as e:
            logger.warning(
                "Reconnect failed for %s: %s", session.robot_description_topic, e
            )
            return False
        try:
            return bool(iface.is_connected)
        except Exception:
            return False

    def _bind_client_view(
        self, view: ClientView, robot_description_topic: str
    ) -> None:
        """Attach one browser's panels to an already-loaded session."""
        if not robot_description_topic:
            return
        try:
            self._activate_session(robot_description_topic, client_view=view)
        except Exception as e:
            logger.error(
                "Panel bind failed for %s (client %s): %s",
                robot_description_topic,
                view.client_id,
                e,
                exc_info=True,
            )
            self._cleanup_client_control_ui(view)
            view.selected_robot_topic = None
        self._set_client_robot_dropdown(view, view.selected_robot_topic)

    def _bind_waiting_clients(self, robot_description_topic: str) -> None:
        """Bind every connected browser that has no panels yet.

        A browser can connect before the auto-detected robot finishes loading; it
        used to stay panel-less until the page was refreshed.
        """
        for view in list(self._client_views.values()):
            if view.switching or view.controls_bound:
                continue
            queued_topic = view.queued_robot_topic if view.has_queued_robot else None
            view.has_queued_robot = False
            view.queued_robot_topic = None
            logger.info(
                "Binding panels for client %s to %s (connected before load finished)",
                view.client_id,
                robot_description_topic,
            )
            self._bind_client_view(view, robot_description_topic)
            if queued_topic and queued_topic != robot_description_topic:
                logger.info(
                    "Client %s had queued %s; ask again once panels are up",
                    view.client_id,
                    queued_topic,
                )

    def _check_hardware_nodes(self):
        """Check for hardware system nodes and initialize hardware panel if needed.
        
        This method is called after connecting to ROS2 interface to detect
        any node whose name contains "system" (case-insensitive) and show
        the hardware panel accordingly. If "m6_ccs_system" is detected,
        a configuration button will be shown in the panel.
        """
        if self.ros2_interface is None or not self.ros2_interface.is_connected:
            return
        
        if self.server is None:
            return
        
        try:
            # Query node list
            nodes = self.ros2_interface.list_nodes()
            
            # Check for any node whose name contains "system" (case-insensitive)
            has_system_node = False
            has_m6_ccs_system = False
            detected_system_nodes = []
            
            for node in nodes:
                node_name_lower = node['name'].lower()
                # Check if node name contains "system" (any node with "system" in its name)
                if 'system' in node_name_lower:
                    has_system_node = True
                    detected_system_nodes.append(node['full_name'])
                    logger.debug(f"Hardware system node detected: {node['full_name']}")
                
                # Specifically check for m6_ccs_system
                if 'm6_ccs_system' in node_name_lower:
                    has_m6_ccs_system = True
                    logger.info(f"M6 CCS System node detected: {node['full_name']}")
            
            # Initialize hardware panel if any system node is detected
            if has_system_node:
                logger.debug(f"Found {len(detected_system_nodes)} system node(s): {', '.join(detected_system_nodes)}")
                
                # Cleanup existing hardware panel if any
                if self._hardware_panel is not None:
                    try:
                        self._hardware_panel.cleanup()
                    except Exception as e:
                        logger.warning(f"Error cleaning up Hardware panel: {e}")
                    self._hardware_panel = None
                
                # Create and initialize hardware panel
                self._hardware_panel = HardwarePanel(
                    self.server,
                    self.ros2_interface,
                    has_m6_ccs_system=has_m6_ccs_system
                )
                self._hardware_panel.initialize()
                logger.debug("✅ Hardware panel initialized")
            else:
                logger.debug("No system node detected (no node name contains 'system'), hardware panel not shown")
                
        except Exception as e:
            logger.warning(f"Failed to check hardware nodes: {e}")
            # Don't raise - this is not critical
    
    def _check_robot_description_from_interface(self):
        """Check robot description from ros2_interface (called from update loop, not callback).
        
        This method checks if robot description has been received or changed,
        and triggers URDF parsing if needed.
        """
        if self.ros2_interface is None or not self.ros2_interface.is_connected:
            return
        
        try:
            # Get robot description from interface
            robot_description = self.ros2_interface.get_robot_description()
            # Check if message data is None or empty (including whitespace-only strings)
            if not robot_description or not robot_description.strip():
                return
            
            # Compute hash to detect changes
            urdf_hash = hashlib.md5(robot_description.encode()).hexdigest()
            if self._last_urdf_hash is not None and urdf_hash == self._last_urdf_hash:
                return
            
            if not self._urdf_received:
                logger.info(f"✅ Received robot description (length: {len(robot_description)} characters)")
            else:
                logger.info("URDF changed, reloading visualization...")
            
            self._parse_urdf_string(robot_description, urdf_hash)
        except Exception as e:
            logger.error(f"Error checking robot description from interface: {e}", exc_info=True)
    
    def _reinitialize_panels(self):
        """Reinitialize panels after ROS2 interface reconnection.
        
        This is called when URDF changes and ROS2 interface is reconnected.
        Panels need to be reinitialized to pick up new controller/topic configurations.
        """
        try:
            # Cleanup existing panels
            if self._fsm_panel is not None:
                try:
                    self._fsm_panel.cleanup()
                except Exception as e:
                    logger.warning(f"Error cleaning up FSM panel during reinit: {e}")
                self._fsm_panel = None
            
            if self._gripper_panel is not None:
                try:
                    self._gripper_panel.cleanup()
                except Exception as e:
                    logger.warning(f"Error cleaning up Gripper panel during reinit: {e}")
                self._gripper_panel = None
            
            if self._joint_panel is not None:
                try:
                    self._joint_panel.cleanup()
                except Exception as e:
                    logger.warning(f"Error cleaning up Joint panel during reinit: {e}")
                self._joint_panel = None
            
            if self._hardware_panel is not None:
                try:
                    self._hardware_panel.cleanup()
                except Exception as e:
                    logger.warning(f"Error cleaning up Hardware panel during reinit: {e}")
                self._hardware_panel = None
            
            if self._controller_panel is not None:
                try:
                    self._controller_panel.cleanup()
                except Exception as e:
                    logger.warning(f"Error cleaning up Controller panel during reinit: {e}")
                self._controller_panel = None
            
            # Reinitialize panels if enabled
            if self.config.enable_fsm_panel:
                self._fsm_panel = FSMPanel(
                    self.server,
                    self.ros2_interface,
                    self.config.fsm_command_topic,
                    self.config
                )
                self._fsm_panel.initialize()
                # Connect marker controls to marker manager if available
                if self._marker_manager is not None and self.config.enable_end_effector_marker:
                    marker_dropdown, marker_button = self._fsm_panel.get_marker_controls()
                    if marker_dropdown is not None and marker_button is not None:
                        self._marker_manager.set_gui_controls(marker_dropdown, marker_button)
                        # Set up callbacks
                        marker_dropdown.on_update(
                            lambda _: self._on_marker_publish_mode_changed(marker_dropdown.value)
                        )
                        marker_button.on_click(
                            lambda _: self._on_send_marker_pose_clicked()
                        )
                logger.info("✅ FSM panel reinitialized")
            
            if self.config.enable_gripper_panel:
                self._gripper_panel = GripperPanel(
                    self.server,
                    self.ros2_interface
                )
                self._gripper_panel.initialize()
                logger.info("✅ Gripper panel reinitialized")
            
            if self.config.enable_joint_panel:
                self._joint_panel = JointPanel(
                    self.server,
                    self.ros2_interface,
                    urdf=self.urdf  # Pass pre-parsed URDF to avoid re-parsing
                )
                self._joint_panel.initialize()
                logger.info("✅ Joint panel reinitialized")
            
            # Reinitialize marker manager if enabled
            if self.config.enable_end_effector_marker:
                if self._marker_manager is not None:
                    try:
                        self._marker_manager.cleanup()
                    except Exception as e:
                        logger.warning(f"Error cleaning up marker manager during reinit: {e}")
                    self._marker_manager = None
                
                # Recreate marker manager
                if self.server is not None and self.ros2_interface is not None:
                    self._marker_manager = EndEffectorMarkerManager(
                        self.server,
                        self.ros2_interface,
                        self.config,
                        self.translator,
                        self.urdf,
                        self._active_root_node_name,
                    )
                    self._marker_manager.set_show_current_target_axes(self._show_current_target)
                    # Connect GUI controls from FSM panel if available
                    if self._fsm_panel is not None and self.config.enable_end_effector_marker:
                        marker_dropdown, marker_button = self._fsm_panel.get_marker_controls()
                        if marker_dropdown is not None and marker_button is not None:
                            self._marker_manager.set_gui_controls(marker_dropdown, marker_button)
                            # Set up callbacks via FSM panel
                            self._fsm_panel.set_marker_callbacks(
                                lambda _: self._on_marker_publish_mode_changed(marker_dropdown.value),
                                lambda _: self._on_send_marker_pose_clicked()
                            )
                    # Initialize markers (will be done when interface is ready)
                    self._marker_manager.initialize()
                    logger.info("✅ Marker manager reinitialized")
            
            # Recheck hardware nodes and reinitialize hardware panel if needed
            if self.ros2_interface is not None and self.ros2_interface.is_connected:
                self._check_hardware_nodes()
            
            # Initialize controller panel if enabled
            if self.config.enable_controller_panel if hasattr(self.config, 'enable_controller_panel') else True:
                self._controller_panel = ControllerPanel(
                    self.server,
                    self.ros2_interface
                )
                self._controller_panel.initialize()
                logger.info("✅ Controller panel reinitialized")
                
        except Exception as e:
            logger.error(f"Failed to reinitialize panels: {e}", exc_info=True)
    
    def _reconnect_marker_gui_controls(self):
        """Reconnect marker manager to FSM panel GUI after controls were recreated."""
        if (
            not self.config.enable_end_effector_marker
            or self._marker_manager is None
            or self._fsm_panel is None
        ):
            return

        marker_dropdown, marker_button = self._fsm_panel.get_marker_controls()
        if marker_dropdown is None or marker_button is None:
            return

        self._marker_manager.set_gui_controls(marker_dropdown, marker_button)
        self._fsm_panel.set_marker_callbacks(
            lambda _: self._on_marker_publish_mode_changed(marker_dropdown.value),
            lambda _: self._on_send_marker_pose_clicked(),
        )

    def _reinitialize_panels_with_language(self):
        """Refresh per-client panel labels after a language change."""
        try:
            for view in list(self._client_views.values()):
                for panel in (
                    view.fsm_panel,
                    view.gripper_panel,
                    view.joint_panel,
                    view.hardware_panel,
                    view.controller_panel,
                ):
                    if panel is None:
                        continue
                    try:
                        panel.update_gui_labels()
                    except Exception as e:
                        logger.debug(f"Client panel label update failed: {e}")
            # Shared server.gui path (legacy); keep if still present.
            if self._fsm_panel is not None:
                self._fsm_panel.update_gui_labels()
                self._reconnect_marker_gui_controls()
            if self._gripper_panel is not None:
                self._gripper_panel.update_gui_labels()
            if self._joint_panel is not None:
                self._joint_panel.update_gui_labels()
            if self._hardware_panel is not None:
                self._hardware_panel.update_gui_labels()
            if self._controller_panel is not None:
                self._controller_panel.update_gui_labels()
        except Exception as e:
            logger.error(f"Failed to update panels with new language: {e}", exc_info=True)
    
    def _init_display_control_panel(self):
        """Initialize display control panel with checkboxes for visual and collision."""
        if self.server is None:
            return
        
        try:
            # Create folder for display controls
            self._display_folder_handle = self.server.gui.add_folder(self.translator("display_control"))
            with self._display_folder_handle:
                options = self._robot_dropdown_options()
                initial = self._dropdown_value_for_topic(self._selected_robot_topic)
                if initial not in options:
                    initial = self._empty_workspace_label()
                self._robot_dropdown = self.server.gui.add_dropdown(
                    self.translator("select_robot"),
                    options=options,
                    initial_value=initial,
                )
                self._robot_dropdown.on_update(
                    lambda _: self._on_robot_dropdown_changed(self._robot_dropdown.value)
                )
                self._refresh_robots_button = self.server.gui.add_button(
                    self.translator("refresh_robots")
                )
                self._refresh_robots_button.on_click(
                    lambda _: self._on_refresh_robots_clicked()
                )

                viz_options = self._viz_frame_dropdown_options()
                viz_initial = self._dropdown_value_for_viz_frame(self._selected_viz_frame)
                if viz_initial not in viz_options:
                    viz_options = viz_options + [viz_initial]
                self._viz_frame_dropdown = self.server.gui.add_dropdown(
                    self.translator("select_viz_frame"),
                    options=viz_options,
                    initial_value=viz_initial,
                )
                self._viz_frame_dropdown.on_update(
                    lambda _: self._on_viz_frame_dropdown_changed(
                        self._viz_frame_dropdown.value
                    )
                )
                self._refresh_viz_frames_button = self.server.gui.add_button(
                    self.translator("refresh_viz_frames")
                )
                self._refresh_viz_frames_button.on_click(
                    lambda _: self._on_refresh_viz_frames_clicked()
                )

                # Language selection dropdown
                self._language_dropdown = self.server.gui.add_dropdown(
                    self.translator("select_language"),
                    options=["中文", "English"],
                    initial_value="中文" if self.translator.language == "zh" else "English"
                )
                self._language_dropdown.on_update(
                    lambda _: self._on_language_changed(self._language_dropdown.value)
                )
                
                # Checkbox for showing visual
                self._show_visual_checkbox = self.server.gui.add_checkbox(
                    self.translator("show_visual"),
                    initial_value=self._show_visual
                )
                self._show_visual_checkbox.on_update(
                    lambda _: self._on_show_visual_changed(self._show_visual_checkbox.value)
                )
                
                # Checkbox for showing collision
                self._show_collision_checkbox = self.server.gui.add_checkbox(
                    self.translator("show_collision"),
                    initial_value=self._show_collision
                )
                self._show_collision_checkbox.on_update(
                    lambda _: self._on_show_collision_changed(self._show_collision_checkbox.value)
                )

                self._show_current_target_checkbox = self.server.gui.add_checkbox(
                    self.translator("show_current_target"),
                    initial_value=self._show_current_target,
                )
                self._show_current_target_checkbox.on_update(
                    lambda _: self._on_show_current_target_changed(
                        self._show_current_target_checkbox.value
                    )
                )
            
            logger.debug("Display control panel initialized")
        except Exception as e:
            logger.error(f"Failed to initialize display control panel: {e}", exc_info=True)
    
    def _on_show_visual_changed(self, value: bool):
        """Callback when show visual checkbox is toggled."""
        self._show_visual = value
        self._update_urdf_display()
        logger.debug(f"Show visual changed to: {value}")
    
    def _reload_session_scene(
        self,
        session: RobotSession,
        *,
        load_collision_meshes: bool = False,
    ) -> None:
        """Rebuild one session's ViserUrdf (e.g. to load collision meshes on demand)."""
        if load_collision_meshes and session.urdf.collision_scene is None:
            if not session.urdf_string:
                logger.warning("Cannot load collision meshes: URDF text not cached")
                return
            logger.info(
                "Parsing collision meshes on demand for %s",
                session.robot_description_topic,
            )
            (
                urdf,
                urdf_all_joint_names,
                urdf_actuated_joint_names,
                mimic_joint_info,
                joint_name_to_urdf_index,
            ) = self._load_urdf_model(
                session.urdf_string, load_collision_meshes=True
            )
            session.urdf = urdf
            session.urdf_all_joint_names = urdf_all_joint_names
            session.urdf_actuated_joint_names = urdf_actuated_joint_names
            session.mimic_joint_info = mimic_joint_info
            session.joint_name_to_urdf_index = joint_name_to_urdf_index
        with self._scene_lock:
            safe_remove(session.urdf_vis, label="URDF before reload")
            safe_remove(session.robot_base_frame, label="base frame before reload")
        robot_base_frame, urdf_vis, urdf_root_link = self._create_urdf_scene(
            session.urdf, session.root_node_name
        )
        session.robot_base_frame = robot_base_frame
        session.urdf_vis = urdf_vis
        session.urdf_root_link = urdf_root_link
        session.last_base_pose = None
        session.last_joint_cfg = None
        session.fast_urdf_updater = None
        session._fast_urdf_checked_vis = None
        if self._active_session_key == session.robot_description_topic:
            self._bind_session(session)

    def _on_show_current_target_changed(self, value: bool):
        """Toggle RViz-style dual-arm current-target axes (``*_current_target``)."""
        self._show_current_target = bool(value)
        self.config.show_current_target_axes = self._show_current_target
        if self._marker_manager is not None:
            self._marker_manager.set_show_current_target_axes(self._show_current_target)
        for view in self._client_views.values():
            if view.marker_manager is not None:
                view.marker_manager.set_show_current_target_axes(self._show_current_target)
            if view.show_current_target_checkbox is not None:
                try:
                    if view.show_current_target_checkbox.value != self._show_current_target:
                        view.show_current_target_checkbox.value = self._show_current_target
                except Exception:
                    pass
        if self._show_current_target_checkbox is not None:
            try:
                if self._show_current_target_checkbox.value != self._show_current_target:
                    self._show_current_target_checkbox.value = self._show_current_target
            except Exception:
                pass
        logger.debug(f"Show current target axes changed to: {value}")

    def _on_show_collision_changed(self, value: bool):
        """Callback when show collision checkbox is toggled."""
        self._show_collision = value
        if value:
            for session in list(self._robot_sessions.values()):
                has_collision = (
                    hasattr(session.urdf, "collision_scene")
                    and session.urdf.collision_scene is not None
                )
                loaded = getattr(session.urdf_vis, "_collision_root_frame", None) is not None
                if not loaded:
                    logger.info(
                        "Loading collision meshes on demand for %s",
                        session.robot_description_topic,
                    )
                    try:
                        self._reload_session_scene(session, load_collision_meshes=True)
                    except Exception as e:
                        logger.warning(f"Failed to load collision meshes: {e}")
        self._update_urdf_display()
        self._ensure_scene_environment()
        logger.debug(f"Show collision changed to: {value}")
    
    def _on_marker_publish_mode_changed(self, mode_display: str):
        """Callback when marker publish mode dropdown is changed.
        
        Args:
            mode_display: Display name of selected mode.
        """
        if self._marker_manager is not None:
            self._marker_manager.on_publish_mode_changed(mode_display)
    
    def _on_send_marker_pose_clicked(self):
        """Callback when send marker pose button is clicked (single-shot mode)."""
        if self._marker_manager  is not None:
            self._marker_manager.on_send_button_clicked()
    
    def _on_language_changed(self, language_display: str):
        """Callback when language dropdown is changed.
        
        Args:
            language_display: Display name of selected language ("中文" or "English").
        """
        language_map = {
            "中文": "zh",
            "English": "en"
        }
        
        new_language = language_map.get(language_display, "zh")
        if new_language == self.translator.language:
            return
        
        logger.info(f"Language changed to: {new_language}")
        
        set_global_language(new_language)
        self.config.language = new_language
        # Display panel recreate keeps _selected_robot_topic and translates empty label.
        self._reinitialize_panels_with_language()
    
    def _update_urdf_display(self):
        """Update URDF visualization based on display settings for all sessions."""
        if self.server is None:
            return
        for session in self._robot_sessions.values():
            urdf_vis = session.urdf_vis
            try:
                if hasattr(urdf_vis, "show_visual"):
                    try:
                        urdf_vis.show_visual = self._show_visual
                    except Exception:
                        pass
                if hasattr(urdf_vis, "show_collision"):
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=UserWarning)
                        try:
                            urdf_vis.show_collision = self._show_collision
                        except Exception:
                            pass
                self._set_session_scene_visible(session, True)
            except Exception as e:
                logger.debug(f"Failed to update URDF display for {session.robot_description_topic}: {e}")

    def _setup_client_view(self, client) -> None:
        """Create per-browser display + robot picker GUI on ``client.gui``."""
        client_id = int(getattr(client, "client_id", id(client)))
        if client_id in self._client_views:
            return

        view = ClientView(client_id=client_id, client=client)
        preload_topic: Optional[str] = None
        try:
            view.display_folder = client.gui.add_folder(self.translator("display_control"))
            with view.display_folder:
                options = self._client_robot_dropdown_options(view)
                initial = self._empty_workspace_label()
                # Prefer the robot the server already loaded (auto-detect or another
                # tab), so this browser is bound without a manual pick.
                # Dropdown options are namespace labels ("默认工作空间" or "/g1d"), not topic paths.
                if self._selected_robot_topic:
                    preload_topic = self._selected_robot_topic
                elif len(self._robot_sessions) == 1:
                    preload_topic = next(iter(self._robot_sessions.keys()))
                if preload_topic:
                    initial = self._dropdown_value_for_topic(preload_topic)
                view.robot_dropdown = client.gui.add_dropdown(
                    self.translator("select_robot"),
                    options=options,
                    initial_value=initial if initial in options else self._empty_workspace_label(),
                )
                view.robot_dropdown.on_update(
                    # Use the event value: a refresh may already have rewritten
                    # ``.value`` before this callback runs (it is dispatched on a
                    # thread pool for browser-originated updates).
                    lambda event: self._on_client_robot_dropdown_changed(
                        view, event.target.value
                    )
                )
                view.refresh_robots_button = client.gui.add_button(
                    self.translator("refresh_robots")
                )
                view.refresh_robots_button.on_click(
                    lambda _: self._on_client_refresh_robots(view)
                )

                viz_options = self._viz_frame_dropdown_options()
                viz_initial = self._dropdown_value_for_viz_frame(self._selected_viz_frame)
                if viz_initial not in viz_options:
                    viz_options = viz_options + [viz_initial]
                view.viz_frame_dropdown = client.gui.add_dropdown(
                    self.translator("select_viz_frame"),
                    options=viz_options,
                    initial_value=viz_initial,
                )
                view.viz_frame_dropdown.on_update(
                    lambda _: self._on_viz_frame_dropdown_changed(
                        view.viz_frame_dropdown.value
                    )
                )
                view.refresh_viz_frames_button = client.gui.add_button(
                    self.translator("refresh_viz_frames")
                )
                view.refresh_viz_frames_button.on_click(
                    lambda _: self._on_refresh_viz_frames_clicked()
                )

                view.language_dropdown = client.gui.add_dropdown(
                    self.translator("select_language"),
                    options=["中文", "English"],
                    initial_value="中文" if self.translator.language == "zh" else "English",
                )
                view.language_dropdown.on_update(
                    lambda _: self._on_language_changed(view.language_dropdown.value)
                )
                view.show_visual_checkbox = client.gui.add_checkbox(
                    self.translator("show_visual"),
                    initial_value=self._show_visual,
                )
                view.show_visual_checkbox.on_update(
                    lambda _: self._on_show_visual_changed(view.show_visual_checkbox.value)
                )
                view.show_collision_checkbox = client.gui.add_checkbox(
                    self.translator("show_collision"),
                    initial_value=self._show_collision,
                )
                view.show_collision_checkbox.on_update(
                    lambda _: self._on_show_collision_changed(
                        view.show_collision_checkbox.value
                    )
                )
                view.show_current_target_checkbox = client.gui.add_checkbox(
                    self.translator("show_current_target"),
                    initial_value=self._show_current_target,
                )
                view.show_current_target_checkbox.on_update(
                    lambda _: self._on_show_current_target_changed(
                        view.show_current_target_checkbox.value
                    )
                )
        except Exception as e:
            logger.error(f"Failed to create client GUI: {e}", exc_info=True)
            return

        with self._client_views_lock:
            self._client_views[client_id] = view
        logger.info("Client %s connected (per-client robot picker ready)", client_id)
        if preload_topic:
            # If the robot is already loaded and healthy, bind this browser
            # directly instead of triggering another global switch (which used
            # to re-activate the session while another thread was still
            # finishing the auto-load).
            session = self._robot_sessions.get(preload_topic)
            if (
                session is not None
                and not getattr(self, "_switching_robot", False)
                and self._ensure_session_connected(session, reason="client connected")
            ):
                try:
                    view.selected_robot_topic = None
                    self._bind_client_view(view, preload_topic)
                    logger.info(
                        "Client %s bound directly to already-loaded %s",
                        client_id,
                        preload_topic,
                    )
                    return
                except Exception as e:
                    logger.warning(
                        "Direct bind for client %s failed (%s); switching instead",
                        client_id,
                        e,
                    )
                    self._cleanup_client_control_ui(view)
                    view.selected_robot_topic = None
            # Bind panels after the switch completes. selected_robot_topic stays
            # unset until activation, so this is not treated as "already controlling".
            self._request_robot_switch(preload_topic, client_view=view)

    def _on_client_refresh_robots(self, view: ClientView) -> None:
        self._auto_load_suppressed = False
        attempted = getattr(self, "_attempted_mode_upgrades", None)
        if attempted is not None:
            attempted.clear()
        self._discovered_robot_topics = self._scan_robot_description_topics()
        self._prune_root_robot_sessions()
        # Explicit refresh also releases/hides robots whose publisher is gone.
        self._next_stale_check = 0.0
        self._maybe_prune_stale_sessions()
        self._refresh_client_robot_dropdown(view)
        for other in self._client_views.values():
            if other is not view:
                self._refresh_client_robot_dropdown(other)

    def _teardown_client_view(self, client) -> None:
        client_id = int(getattr(client, "client_id", id(client)))
        with self._client_views_lock:
            view = self._client_views.pop(client_id, None)
        if view is None:
            return
        self._cleanup_client_control_ui(view)
        logger.info("Client %s disconnected", client_id)

    def _ensure_viser_server(self):
        """Create Viser server, ground grid, and per-client GUI hooks."""
        if self.server is not None:
            return

        preset_server = self._preset_server
        self._preset_server = None
        try:
            self.server = preset_server if preset_server is not None else viser.ViserServer()
        except Exception as e:
            logger.error(f"Failed to create Viser server: {e}", exc_info=True)
            raise

        if preset_server is None:
            # The launch entry announces the URL itself when it creates the
            # server early; avoid printing it twice.
            try:
                server_port = get_viser_server_port(self.server)
                local_ip, interface_name, is_wifi = get_local_ip()
                server_url = f"http://{local_ip}:{server_port}"
                display_server_info(server_url, local_ip, interface_name, is_wifi, server_port)
            except Exception as e:
                logger.warning(f"⚠️ 无法显示服务器信息: {e}")

        logger.debug("Adding ground grid and default lighting...")
        self._ensure_scene_environment()

        @self.server.on_client_connect
        def _on_connect(client) -> None:
            # New browsers sometimes miss the initial light/env messages.
            self._ensure_scene_environment()
            self._setup_client_view(client)

        @self.server.on_client_disconnect
        def _on_disconnect(client) -> None:
            self._teardown_client_view(client)

        if self._update_thread is None or not self._update_thread.is_alive():
            self._update_thread = threading.Thread(
                target=self._update_loop,
                daemon=True,
            )
            self._update_thread.start()
            logger.debug("Update loop started")

        # A browser can connect while the heavy imports / startup scan are still
        # running (the server is created first by the launch entry). Bind those
        # already-connected clients now so they don't need a page refresh.
        try:
            for client in list(self.server.get_clients().values()):
                try:
                    self._setup_client_view(client)
                except Exception as e:
                    logger.debug(f"Late client bind skipped for {client}: {e}")
        except Exception as e:
            logger.debug(f"Late client bind skipped: {e}")

    def _init_control_panels(self):
        """Create FSM / gripper / joint / hardware / controller panels after ROS connect."""
        if self.server is None or self.ros2_interface is None:
            return

        if self.config.enable_fsm_panel and self._fsm_panel is None:
            self._fsm_panel = FSMPanel(
                self.server,
                self.ros2_interface,
                self.config.fsm_command_topic,
                self.config,
            )
            self._fsm_panel.initialize()

        if self.config.enable_gripper_panel and self._gripper_panel is None:
            self._gripper_panel = GripperPanel(
                self.server,
                self.ros2_interface,
            )
            self._gripper_panel.initialize()

        if self.config.enable_joint_panel and self._joint_panel is None:
            self._joint_panel = JointPanel(
                self.server,
                self.ros2_interface,
                urdf=self.urdf,
            )
            self._joint_panel.initialize()

        if self.ros2_interface.is_connected:
            self._check_hardware_nodes()
            enable_controller = (
                self.config.enable_controller_panel
                if hasattr(self.config, "enable_controller_panel")
                else True
            )
            if enable_controller and self._controller_panel is None:
                self._controller_panel = ControllerPanel(
                    self.server,
                    self.ros2_interface,
                )
                self._controller_panel.initialize()
                logger.debug("✅ Controller panel initialized")

    def _init_viser(self):
        """Initialize Viser server and URDF visualization."""
        self._ensure_viser_server()

        if self.urdf is None:
            logger.debug("URDF not available yet; empty Viser scene is ready")
            return
        
        try:
            # Control panels need a connected interface + URDF
            if self.ros2_interface is not None:
                self._init_control_panels()
            
            # Create URDF visualization
            logger.debug(f"Creating ViserUrdf with {len(self.urdf_all_joint_names)} joints...")
            try:
                # Check if collision scene is available in URDF
                has_collision_scene = (
                    hasattr(self.urdf, 'collision_scene') and 
                    self.urdf.collision_scene is not None
                )

                self._urdf_root_link = self._resolve_urdf_root_link()
                # Parent frame owns the whole robot pose in the selected viz TF frame.
                if self._robot_base_frame is not None:
                    safe_remove(self._robot_base_frame, label="robot base frame")
                    self._robot_base_frame = None
                self._robot_base_frame = self.server.scene.add_frame(
                    self._active_root_node_name,
                    show_axes=False,
                )
                self._reset_robot_base_pose()
                
                # Create ViserUrdf with collision meshes enabled
                self.urdf_vis = ViserUrdf(
                    self.server,
                    self.urdf,
                    root_node_name=self._active_root_node_name,
                    load_meshes=True,
                    load_collision_meshes=has_collision_scene, 
                )
                logger.debug(f"✅ URDF visualization initialized at {self._active_root_node_name}")
                if has_collision_scene:
                    logger.debug(f"✅ {self.translator('collision_meshes_loaded')}")
                else:
                    logger.info(f"ℹ️  {self.translator('no_collision_meshes')}")
                
                # Update checkbox visibility based on what's actually loaded
                if self._show_collision_checkbox is not None:
                    self._show_collision_checkbox.visible = has_collision_scene
                
                # Apply initial display settings
                self._update_urdf_display()
                self._refresh_viz_frame_dropdown(keep_selection=True)
                self._update_robot_base_from_tf()
            except Exception as e:
                logger.error(f"Failed to create ViserUrdf: {e}", exc_info=True)
                raise
            
            # Initialize end-effector marker manager if enabled
            if self.config.enable_end_effector_marker and self._marker_manager is None:
                if self.server is not None and self.ros2_interface is not None:
                    self._marker_manager = EndEffectorMarkerManager(
                        self.server,
                        self.ros2_interface,
                        self.config,
                        self.translator,
                        self.urdf,
                        self._active_root_node_name,
                    )
                    self._marker_manager.set_show_current_target_axes(self._show_current_target)
                    # Connect GUI controls from FSM panel if available
                    if self._fsm_panel is not None:
                        marker_dropdown, marker_button = self._fsm_panel.get_marker_controls()
                        if marker_dropdown is not None and marker_button is not None:
                            self._marker_manager.set_gui_controls(marker_dropdown, marker_button)
                            # Set up callbacks via FSM panel
                            self._fsm_panel.set_marker_callbacks(
                                lambda _: self._on_marker_publish_mode_changed(marker_dropdown.value),
                                lambda _: self._on_send_marker_pose_clicked()
                            )
                    # Initialize markers (will be done when interface is ready)
                    self._marker_manager.initialize()
                
        except Exception as e:
            logger.error(f"Failed to initialize Viser: {e}", exc_info=True)
            raise
    
    def _map_joint_states_for_session(
        self,
        session: RobotSession,
        joint_names: list[str],
        positions: list[float],
    ) -> dict[str, float]:
        """Build name→position map for yourdfpy ``update_cfg`` (order-safe)."""
        actuated = set(session.urdf_actuated_joint_names)
        cfg: dict[str, float] = {}
        for joint_name, position in zip(joint_names, positions):
            if joint_name in actuated:
                cfg[joint_name] = float(position)
        if not cfg and joint_names:
            now = time.time()
            last = getattr(session, "_last_joint_map_warn_time", 0.0)
            if now - last > 5.0:
                sample = list(joint_names)[:5]
                logger.warning(
                    "No joint_states names matched URDF actuated joints for %s "
                    "(got %d names, e.g. %s; urdf has %d actuated)",
                    session.robot_description_topic,
                    len(joint_names),
                    sample,
                    len(session.urdf_actuated_joint_names),
                )
                session._last_joint_map_warn_time = now  # type: ignore[attr-defined]
        return cfg

    def _update_session_joint_state(self, session: RobotSession) -> bool:
        """Push one session's joint_states into its URDF.

        Outages (e.g. the simulation was stopped) are logged once on the
        transition and once when data returns, instead of every few seconds.
        """
        joint_state = session.interface.get_joint_state()
        if joint_state is None:
            if session.joint_state_ok:
                session.joint_state_ok = False
                config = session.interface.config
                topic = getattr(config, "joint_states_topic", "?")
                ns = (getattr(config, "namespace", "") or "").strip("/")
                effective = (
                    f"/{ns}/{str(topic).lstrip('/')}"
                    if ns and isinstance(topic, str) and not topic.startswith("/")
                    else topic
                )
                logger.warning(
                    "No joint_states for %s (subscribed to %s → %s); robot pose "
                    "stays frozen until they return",
                    session.robot_description_topic,
                    topic,
                    effective,
                )
            return False
        if not session.joint_state_ok:
            session.joint_state_ok = True
            logger.info(
                "joint_states is back for %s", session.robot_description_topic
            )
        session.last_data_ts = time.monotonic()
        if getattr(session, "stale_hidden", False):
            self._set_session_stale_hidden(session, False)
        joint_cfg = self._map_joint_states_for_session(
            session,
            joint_state["names"],
            joint_state["positions"],
        )
        if joint_cfg:
            session.urdf_vis.update_cfg(joint_cfg)
        return True

    def _update_session_scene(
        self, session: RobotSession, wall_now: Optional[float] = None
    ) -> None:
        """Synchronize base TF and joint_states and commit scene changes atomically."""
        now_mono = time.monotonic() if wall_now is None else wall_now
        frame = self._selected_viz_frame
        root_link = session.urdf_root_link
        has_dynamic_tf = bool(
            frame
            and frame != _VIZ_FRAME_FIXED
            and root_link
            and frame != root_link
            and session.interface.robot_node is not None
        )

        probed_tf = None
        tf_stamp_ns: Optional[int] = None
        if has_dynamic_tf:
            probed_tf = self._lookup_transform_quiet(
                frame, root_link, interface=session.interface
            )
            if probed_tf is None:
                if session.base_tf_ok:
                    session.base_tf_ok = False
                    logger.warning(
                        "No TF %s <- %s for %s (simulation stopped?); robot root stays "
                        "at its last pose until TF returns",
                        frame,
                        root_link,
                        session.robot_description_topic,
                    )
            else:
                if not session.base_tf_ok:
                    session.base_tf_ok = True
                    logger.info(
                        "TF %s <- %s is back for %s",
                        frame,
                        root_link,
                        session.robot_description_topic,
                    )
                session.last_data_ts = now_mono
                if getattr(session, "stale_hidden", False):
                    self._set_session_stale_hidden(session, False)
                tf_stamp_ns = self._transform_stamp_ns(probed_tf)

        joint_stamp_fn = getattr(
            session.interface, "get_latest_joint_state_stamp_ns", None
        )
        joint_stamp_ns = int(joint_stamp_fn()) if callable(joint_stamp_fn) else 0

        render_sync = getattr(session, "render_sync", None)
        if render_sync is None:
            render_sync = RenderClockSync(
                render_delay_sec=float(
                    getattr(self.config, "render_delay_sec", 0.03) or 0.0
                )
            )
            session.render_sync = render_sync
        decision = render_sync.step(
            wall_now=now_mono,
            tf_stamp_ns=tf_stamp_ns,
            joint_stamp_ns=joint_stamp_ns,
            has_dynamic_base_tf=has_dynamic_tf,
        )
        if decision.clock_mismatch and not getattr(session, "clock_mismatch_warned", False):
            session.clock_mismatch_warned = True
            logger.warning(
                "Clock domain mismatch between TF (%s) and /joint_states (%s) for %s; "
                "falling back to unaligned latest frames with atomic commits",
                tf_stamp_ns,
                joint_stamp_ns,
                session.robot_description_topic,
            )
        session.last_render_stamp_ns = decision.query_stamp_ns

        base_pose = None
        if frame and frame != _VIZ_FRAME_FIXED and root_link:
            if frame == root_link:
                base_pose = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
            elif has_dynamic_tf:
                tf_to_apply = probed_tf
                if (
                    decision.query_stamp_ns is not None
                    and decision.query_stamp_ns != tf_stamp_ns
                ):
                    looked_up = self._lookup_transform_quiet(
                        frame,
                        root_link,
                        interface=session.interface,
                        stamp_ns=decision.query_stamp_ns,
                    )
                    if looked_up is not None:
                        tf_to_apply = looked_up
                if tf_to_apply is not None:
                    t = tf_to_apply.transform.translation
                    r = tf_to_apply.transform.rotation
                    base_pose = (
                        (float(t.x), float(t.y), float(t.z)),
                        (float(r.w), float(r.x), float(r.y), float(r.z)),
                    )

        joint_cfg: Dict[str, float] = {}
        joint_state = session.interface.get_joint_state()
        if joint_state is None:
            if session.joint_state_ok:
                session.joint_state_ok = False
                config = session.interface.config
                topic = getattr(config, "joint_states_topic", "?")
                ns = (getattr(config, "namespace", "") or "").strip("/")
                effective = (
                    f"/{ns}/{str(topic).lstrip('/')}"
                    if ns and isinstance(topic, str) and not topic.startswith("/")
                    else topic
                )
                logger.warning(
                    "No joint_states for %s (subscribed to %s → %s); robot pose "
                    "stays frozen until they return",
                    session.robot_description_topic,
                    topic,
                    effective,
                )
        else:
            if not session.joint_state_ok:
                session.joint_state_ok = True
                logger.info(
                    "joint_states is back for %s", session.robot_description_topic
                )
            session.last_data_ts = now_mono
            if getattr(session, "stale_hidden", False):
                self._set_session_stale_hidden(session, False)
            sampler = getattr(session.interface, "sample_joint_positions", None)
            if callable(sampler):
                sampled = sampler(
                    decision.query_stamp_ns,
                    joint_names=session.urdf_actuated_joint_names,
                )
                if sampled:
                    joint_cfg = sampled
            if not joint_cfg:
                joint_cfg = self._map_joint_states_for_session(
                    session,
                    joint_state["names"],
                    joint_state["positions"],
                )

        base_dirty = base_pose is not None and not poses_close(
            getattr(session, "last_base_pose", None), base_pose
        )
        joints_dirty = bool(joint_cfg) and not joint_cfgs_close(
            getattr(session, "last_joint_cfg", None), joint_cfg
        )
        if not (base_dirty or joints_dirty):
            return

        updater: Optional[FastUrdfUpdater] = None
        prepared = None
        if joints_dirty:
            updater = self._get_fast_urdf_updater(session)
            if updater is not None:
                prepared = updater.prepare(joint_cfg)
                if not base_dirty and not prepared[0] and not prepared[1]:
                    session.last_joint_cfg = dict(joint_cfg)
                    return

        server = getattr(self, "server", None)
        with self._atomic_context(server):
            if base_dirty and base_pose is not None:
                try:
                    session.robot_base_frame.position = base_pose[0]
                    session.robot_base_frame.wxyz = base_pose[1]
                    session.last_base_pose = base_pose
                except Exception as e:
                    logger.debug(f"Failed to apply robot base TF pose: {e}")
            if joints_dirty:
                if updater is not None and prepared is not None:
                    updater.apply(prepared)
                else:
                    session.urdf_vis.update_cfg(joint_cfg)
                session.last_joint_cfg = dict(joint_cfg)
        self._flush_handle(server)

    def _update_loop(self):
        """Update all shared robot scenes and each browser's control panels."""
        update_period = 1.0 / max(1.0, float(self.config.update_rate))
        panel_rate = max(1.0, float(getattr(self.config, "panel_rate", 15.0) or 15.0))
        panel_period = 1.0 / panel_rate
        last_joint_warn: dict[str, float] = {}
        next_tick = time.monotonic()

        while self._running:
            loop_now = time.monotonic()
            # Keep driving shared robot meshes even while a client is switching
            # panels; only panel rebind needs to wait on _switching_robot.
            try:
                self._recover_stuck_switch()
                for session in list(self._robot_sessions.values()):
                    try:
                        self._update_session_scene(session, wall_now=loop_now)
                    except Exception as e:
                        key = session.robot_description_topic
                        now = time.time()
                        if now - last_joint_warn.get(key + ":err", 0.0) > 5.0:
                            logger.warning(
                                "Session update failed for %s: %s",
                                key,
                                e,
                            )
                            last_joint_warn[key + ":err"] = now

                if not self._switching_robot:
                    # Per-client panels / markers (each browser picks its own robot).
                    for view in list(self._client_views.values()):
                        if view.switching:
                            continue
                        try:
                            if loop_now - getattr(view, "panel_last_update", 0.0) >= panel_period:
                                view.panel_last_update = loop_now
                                if view.fsm_panel is not None:
                                    view.fsm_panel.update()
                                if view.gripper_panel is not None:
                                    view.gripper_panel.update()
                                if view.joint_panel is not None:
                                    view.joint_panel.update()
                            if view.marker_manager is not None:
                                topic = view.selected_robot_topic
                                view_session = (
                                    self._robot_sessions.get(topic) if topic else None
                                )
                                set_stamp = getattr(
                                    view.marker_manager, "set_render_stamp_ns", None
                                )
                                if callable(set_stamp):
                                    set_stamp(
                                        getattr(
                                            view_session, "last_render_stamp_ns", None
                                        )
                                        if view_session is not None
                                        else None
                                    )
                                with self._atomic_context(view.client):
                                    view.marker_manager.update()
                                if getattr(
                                    view.marker_manager, "last_update_mutated", False
                                ):
                                    self._flush_handle(view.client)
                            self._update_client_hud(view)
                        except Exception as e:
                            logger.debug(
                                f"Client {view.client_id} panel update failed: {e}"
                            )

                    self._maybe_prune_stale_sessions()
            except Exception as e:
                # Never let one bad iteration kill the loop: robots would freeze
                # and stale sessions would never be released.
                logger.error("Update loop iteration failed: %s", e, exc_info=True)

            next_tick += update_period
            now_after = time.monotonic()
            sleep_for = next_tick - now_after
            if sleep_for > 0.0:
                time.sleep(sleep_for)
            elif now_after - next_tick > update_period:
                next_tick = now_after

    def _recover_stuck_switch(self) -> None:
        """Clear a switch flag left set by a worker thread that never ran.

        ``_request_robot_switch`` claims ``_switching_robot`` before starting the
        worker. If the thread cannot be started (or dies unexpectedly) the flag
        would stay set forever, freezing panel updates and stale-robot cleanup.
        """
        if not self._switching_robot or not self._switching_since:
            return
        elapsed = time.monotonic() - self._switching_since
        if elapsed < _SWITCH_STUCK_AFTER_S:
            return
        logger.error(
            "Robot switch stuck for %.0fs; clearing the flag (panels and stale "
            "cleanup resume)",
            elapsed,
        )
        self._switching_robot = False
        self._switching_since = 0.0
        for view in list(self._client_views.values()):
            view.switching = False

    def _session_has_publisher(self, session: RobotSession) -> bool:
        """Whether the robot_description topic still has a publisher.

        Conservative on failure: a query error keeps the session instead of
        deleting a robot that may still be alive.
        """
        try:
            node = session.interface.robot_node
            if node is None:
                return False
            return int(node.count_publishers(session.robot_description_topic)) > 0
        except Exception as e:
            logger.debug(f"Publisher check failed for {session.robot_description_topic}: {e}")
            return True

    def _set_session_stale_hidden(self, session: RobotSession, hidden: bool) -> None:
        """Hide/show one robot in the scene without dropping its session."""
        if getattr(session, "stale_hidden", False) == hidden:
            return
        session.stale_hidden = hidden
        try:
            session.robot_base_frame.visible = not hidden
        except Exception as e:
            logger.debug(f"Failed to toggle visibility for {session.robot_description_topic}: {e}")
            return
        if hidden:
            logger.info(
                "Hiding %s: no joint_states/TF for a while (publisher alive but "
                "silent — leftover simulation?)",
                session.robot_description_topic,
            )
        else:
            logger.info(
                "Showing %s again: data is flowing", session.robot_description_topic
            )

    def _session_last_msg_time(self, session: RobotSession) -> float:
        """Wall-clock time of the last joint_states/TF message for this session.

        A successful TF *lookup* is not a liveness signal: tf2 answers from its
        cache long after the simulator stopped, which kept stale sessions looking
        fresh forever. Only real message arrivals count.
        """
        latest = 0.0
        try:
            joint_ts = session.interface.get_last_joint_state_time()
            if joint_ts:
                latest = max(latest, float(joint_ts))
        except Exception as e:
            logger.debug(f"joint-state liveness query failed: {e}")
        try:
            # Scope TF liveness to this robot: a shared /tf graph with other
            # robots must not keep a stopped robot looking alive.
            frames = set(getattr(getattr(session, "urdf", None), "link_map", {}) or {})
            root_link = getattr(session, "urdf_root_link", None)
            if root_link:
                frames.add(str(root_link))
            getter = getattr(session.interface, "get_last_tf_time", None)
            if callable(getter):
                tf_ts = float(getter(frames) or 0.0)
                if tf_ts <= 0.0 and not frames:
                    # URDF-less session: fall back to the global timestamp.
                    tf_ts = float(getattr(session.interface, "tf_last_msg_time", 0.0) or 0.0)
            else:
                tf_ts = float(getattr(session.interface, "tf_last_msg_time", 0.0) or 0.0)
            latest = max(latest, tf_ts)
        except Exception as e:
            logger.debug(f"TF liveness query failed: {e}")
        return latest

    def _maybe_prune_stale_sessions(self) -> None:
        """Drop or hide robots left over from a previous simulation run.

        Two independent timeouts keep cleanup fast without hiding a live robot:

        * ``prune_remove_missing_after`` (default 1.5 s): the robot_description
          publisher is gone -> release the session (a stopped simulation is
          cleaned up within a couple of seconds);
        * ``prune_stale_robots_after`` (default 5 s): the publisher is still alive
          but no joint_states/TF arrive -> keep the session but hide the robot,
          so leftover simulator nodes do not leave a frozen robot in the scene.

        Checks run every ``prune_check_interval`` (default 0.5 s), independent
        from the grace periods.
        """
        hide_after = float(getattr(self.config, "prune_stale_robots_after", 5.0) or 0.0)
        if hasattr(self.config, "prune_remove_missing_after"):
            remove_after = float(
                getattr(self.config, "prune_remove_missing_after", 1.5) or 0.0
            )
        else:
            # Legacy/mocked config with only prune_stale_robots_after: keep the
            # old "one grace period" semantics.
            remove_after = hide_after
        if (hide_after <= 0.0 and remove_after <= 0.0) or not self._robot_sessions:
            return
        now = time.time()
        if now < getattr(self, "_next_stale_check", 0.0):
            return
        check_interval = float(
            getattr(self.config, "prune_check_interval", 0.5) or 0.5
        )
        self._next_stale_check = now + max(0.1, check_interval)
        removed_any = False
        for topic, session in list(self._robot_sessions.items()):
            try:
                last_seen = max(
                    self._session_last_msg_time(session) or 0.0,
                    session.created_ts,
                    getattr(session, "last_activation_ts", 0.0) or 0.0,
                )
                silent_for = (now - last_seen) if last_seen else float("inf")
                # Fresh data: no need to query the graph at all (keeps the 100 Hz
                # update loop cheap).
                wait_before_check = [
                    value
                    for value in (remove_after, hide_after if hide_after > 0 else None)
                    if value is not None
                ]
                if wait_before_check and silent_for < min(wait_before_check):
                    continue
                has_publisher = self._session_has_publisher(session)
                if not has_publisher:
                    if silent_for < remove_after:
                        continue
                    logger.warning(
                        "Removing robot %s: no publisher on %s (simulation stopped?)",
                        topic,
                        topic,
                    )
                    self._destroy_session(topic)
                    attempted = getattr(self, "_attempted_mode_upgrades", None)
                    if attempted is not None:
                        attempted.pop(topic, None)
                    removed_any = True
                    if topic in self._discovered_robot_topics:
                        self._discovered_robot_topics.remove(topic)
                    if topic == self._selected_robot_topic:
                        self._selected_robot_topic = None
                    for view in list(self._client_views.values()):
                        if view.switching or view.selected_robot_topic != topic:
                            continue
                        self._cleanup_client_control_ui(view)
                        view.selected_robot_topic = None
                    continue
                if hide_after > 0.0 and silent_for >= hide_after:
                    self._set_session_stale_hidden(session, True)
            except Exception as e:
                # Keep checking the remaining sessions.
                logger.error(
                    "Stale-robot cleanup failed for %s: %s", topic, e, exc_info=True
                )
        if removed_any:
            # Drop the removed namespaces from every picker too, otherwise the
            # labels stay listed until the next graph scan.
            self._refresh_robot_pickers()

    def _refresh_robot_pickers(self) -> None:
        """Rewrite picker options/values without re-scanning the graph."""
        for view in list(self._client_views.values()):
            if view.switching:
                continue
            try:
                self._refresh_client_robot_dropdown(view)
            except Exception as e:
                logger.debug(f"Failed to refresh picker for client {view.client_id}: {e}")
        dropdown = getattr(self, "_robot_dropdown", None)
        if dropdown is not None:
            try:
                options = self._robot_dropdown_options()
                initial = self._dropdown_value_for_topic(self._selected_robot_topic)
                if initial not in options:
                    initial = self._empty_workspace_label()
                    self._selected_robot_topic = None
                dropdown.options = options
                dropdown.value = initial
            except Exception as e:
                logger.debug(f"Failed to refresh server robot picker: {e}")
    def _map_joint_states(self, joint_names: list[str], positions: list[float]) -> dict[str, float]:
        """Map joint states from ROS2 topic to URDF actuated name→position dict."""
        if len(self.urdf_actuated_joint_names) == 0:
            raise ValueError("URDF actuated joint names are not initialized")

        actuated = set(self.urdf_actuated_joint_names)
        return {
            name: float(pos)
            for name, pos in zip(joint_names, positions)
            if name in actuated
        }
    
    # ------------------------------------------------------------------
    # Periodic discovery while nothing is loaded
    # ------------------------------------------------------------------
    def _auto_discover_config_interval(self) -> float:
        try:
            return max(0.0, float(getattr(self.config, "auto_discover_interval", 0.0) or 0.0))
        except (TypeError, ValueError):
            return 0.0

    def _wbc_watch_interval(self) -> float:
        try:
            return max(
                0.0, float(getattr(self.config, "wbc_mode_watch_interval", 0.0) or 0.0)
            )
        except (TypeError, ValueError):
            return 0.0

    def _wbc_reload_timeout(self) -> float:
        try:
            return max(
                0.0, float(getattr(self.config, "wbc_mode_reload_timeout", 0.0) or 0.0)
            )
        except (TypeError, ValueError):
            return 0.0

    def _auto_discover_scan(self) -> tuple[list[str], list[str]]:
        """Scan the graph through one persistent dashboard node.

        Returns ``(all_topic_names, robot_description_topics)``. The node is
        reused across scans so the periodic watch does not churn DDS
        participants.
        """
        snapshot = self._auto_discover_snapshot
        if snapshot is None:
            snapshot = GraphSnapshot("ros2_vis_auto_discover").open()
            self._auto_discover_snapshot = snapshot
        # Spin briefly so the graph cache sees topics that appeared since the
        # previous scan, then reuse the same participant for publisher filtering.
        snapshot.topics(settle_s=0.02, deadline_s=0.1)
        return snapshot.cached_topic_names(), snapshot.robot_description_topics()

    def _drop_auto_discover_snapshot(self) -> None:
        snapshot = getattr(self, "_auto_discover_snapshot", None)
        self._auto_discover_snapshot = None
        if snapshot is not None:
            try:
                snapshot.close()
            except Exception as e:
                logger.debug(f"Auto-discovery snapshot close failed: {e}")

    def _auto_discover_tick(self) -> Optional[str]:
        """One discovery pass; returns the robot topic that should be auto-loaded."""
        if (
            not self._running
            or self._auto_load_suppressed
            or getattr(self, "_switching_robot", False)
            or self._robot_sessions
            or not getattr(self.config, "auto_load_discovered_robot", True)
        ):
            return None
        try:
            _all_topics, topics = self._auto_discover_scan()
        except Exception as e:
            logger.debug(f"Auto-discovery scan failed: {e}")
            self._drop_auto_discover_snapshot()
            return None

        current = frozenset(topics)
        if current != self._last_auto_discover_topics:
            self._last_auto_discover_topics = current
            self._discovered_robot_topics = list(topics)
            logger.info(
                "Auto-discovery: %d robot_description topic(s): %s",
                len(topics),
                topics,
            )
            try:
                self._refresh_robot_pickers()
            except Exception as e:
                logger.debug(f"Auto-discovery picker refresh failed: {e}")

        return pick_auto_load_topic(
            topics,
            prefer_namespaced_robots=bool(
                getattr(self.config, "prefer_namespaced_robots", True)
            ),
        )

    def _auto_discover_once(self) -> None:
        """Discovery tick + settle + auto-load request (runs on the watcher thread)."""
        topic = self._auto_discover_tick()
        if not topic:
            return
        settle = 0.0
        try:
            settle = max(0.0, float(getattr(self.config, "auto_load_settle", 0.0) or 0.0))
        except (TypeError, ValueError):
            settle = 0.0
        if settle > 0.0:
            self._auto_discover_stop.wait(settle)
        if not self._running or self._auto_discover_stop.is_set():
            return
        # Force the session creation below to use a fresh snapshot: controller
        # topics (WBC/actions/body/head) usually appear shortly after
        # /robot_description, and an early snapshot made the session non-WBC.
        self._last_graph_scan_ts = 0.0
        try:
            self._discovered_robot_topics = self._scan_robot_description_topics()
        except Exception as e:
            logger.debug(f"Auto-load graph refresh failed: {e}")
        logger.info(
            "Auto-loading discovered robot %s (no robot was loaded)", topic
        )
        try:
            self._request_robot_switch(topic)
        except Exception as e:
            logger.warning(f"Auto-load request failed: {e}")

    def _session_mode_signature(self, session: RobotSession) -> tuple[bool, bool, bool]:
        return (
            bool(getattr(session, "is_wbc", False)),
            bool(getattr(session, "wbc_body_topic", False)),
            bool(getattr(session, "wbc_head_topic", False)),
        )

    def _watch_session_modes(self) -> None:
        """Upgrade a session when WBC topics appear after it was loaded."""
        timeout = self._wbc_reload_timeout()
        if timeout <= 0.0 or not self._robot_sessions:
            return
        now = time.time()
        candidates = [
            session
            for session in list(self._robot_sessions.values())
            if now - session.created_ts <= timeout
            and not getattr(session, "mode_reload_scheduled", False)
        ]
        if not candidates:
            return
        try:
            all_topics, _robots = self._auto_discover_scan()
        except Exception as e:
            logger.debug(f"WBC mode watch scan failed: {e}")
            self._drop_auto_discover_snapshot()
            return

        snapshot = getattr(self, "_auto_discover_snapshot", None)
        snap_node = getattr(snapshot, "node", None) if snapshot is not None else None
        count_pubs = getattr(snap_node, "count_publishers", None)
        if callable(count_pubs):
            def _has_pub(topic_name: str) -> bool:
                try:
                    return int(count_pubs(topic_name)) > 0
                except Exception:
                    return False

            has_publisher: Optional[Callable[[str], bool]] = _has_pub
        else:
            has_publisher = None

        attempted_map = getattr(self, "_attempted_mode_upgrades", None)
        if attempted_map is None:
            attempted_map = {}
            self._attempted_mode_upgrades = attempted_map

        for session in candidates:
            allow_global = bool(
                getattr(getattr(session.interface, "config", None), "wbc_allow_global_fallback", False)
            )
            graph = graph_mode_signature(
                all_topics,
                getattr(session, "topic_prefix", ""),
                allow_global_fallback=allow_global,
            )
            current = self._session_mode_signature(session)
            upgrades = [
                name
                for name, graph_flag, session_flag in zip(
                    ("wbc", "body_joint_topic", "head_joint_topic"), graph, current
                )
                if graph_flag and not session_flag
            ]
            graph_right_arm = graph_has_right_arm_cartesian(
                all_topics,
                getattr(session, "topic_prefix", ""),
                allow_global_fallback=allow_global,
                has_publisher=has_publisher,
            )
            session_has_right_arm = bool(
                getattr(
                    session,
                    "has_right_arm",
                    getattr(session.interface, "right_arm_handler", None) is not None,
                )
            )
            if graph_right_arm and not session_has_right_arm:
                upgrades.append("right_arm")
            attempted = attempted_map.get(session.robot_description_topic, set())
            upgrades = [u for u in upgrades if u not in attempted]
            if not upgrades:
                continue
            attempted_map.setdefault(session.robot_description_topic, set()).update(upgrades)
            session.mode_reload_scheduled = True
            logger.info(
                "Late robot mode/dual-arm detected for %s (%s); reloading session",
                session.robot_description_topic,
                ", ".join(upgrades),
            )
            self._schedule_session_reload(session.robot_description_topic)

    def _invalidate_graph_snapshot(self) -> None:
        """Force the next session creation to take a fresh ROS graph snapshot."""
        self._last_graph_scan_ts = 0.0
        self._last_graph_topics = None
        self._last_graph_actions = None

    def _schedule_session_reload(self, topic: str) -> None:
        self._invalidate_graph_snapshot()
        if getattr(self, "_switching_robot", False):
            self._pending_mode_reloads.add(topic)
            return
        if topic not in self._robot_sessions:
            return
        self._destroy_session(topic)
        try:
            self._request_robot_switch(topic)
        except Exception as e:
            logger.warning(f"WBC mode reload request failed for {topic}: {e}")

    def _auto_discover_loop(self) -> None:
        auto_interval = self._auto_discover_config_interval()
        watch_interval = self._wbc_watch_interval()
        watch_enabled = self._wbc_reload_timeout() > 0.0 and watch_interval > 0.0
        if auto_interval <= 0.0 and not watch_enabled:
            return
        logger.info(
            "Graph watcher enabled (auto-load every %.1fs; WBC mode watch every "
            "%.1fs for %.0fs after load)",
            auto_interval if auto_interval > 0 else 0.0,
            watch_interval if watch_enabled else 0.0,
            self._wbc_reload_timeout() if watch_enabled else 0.0,
        )
        while self._running and not self._auto_discover_stop.is_set():
            has_sessions = bool(self._robot_sessions)
            interval = watch_interval if has_sessions else auto_interval
            if interval <= 0.0:
                self._auto_discover_stop.wait(0.5)
                continue
            self._auto_discover_stop.wait(interval)
            if not self._running or self._auto_discover_stop.is_set():
                break
            try:
                if self._robot_sessions:
                    self._watch_session_modes()
                else:
                    self._auto_discover_once()
            except Exception as e:
                logger.debug(f"Graph watcher iteration failed: {e}")

    def _start_auto_discovery(self) -> None:
        watch_enabled = (
            self._wbc_reload_timeout() > 0.0 and self._wbc_watch_interval() > 0.0
        )
        if self._auto_discover_config_interval() <= 0.0 and not watch_enabled:
            return
        if self._auto_discover_thread is not None and self._auto_discover_thread.is_alive():
            return
        self._auto_discover_stop.clear()
        self._auto_discover_thread = threading.Thread(
            target=self._auto_discover_loop,
            name="ros2-viser-graph-watch",
            daemon=True,
        )
        self._auto_discover_thread.start()

    def _stop_auto_discovery(self) -> None:
        event = getattr(self, "_auto_discover_stop", None)
        if event is not None:
            event.set()
        thread = getattr(self, "_auto_discover_thread", None)
        if thread is not None:
            thread.join(timeout=2.0)
            if thread.is_alive():
                logger.warning("Graph watcher thread did not stop within 2s")
            self._auto_discover_thread = None
        self._drop_auto_discover_snapshot()

    def start(self):
        """Start the visualizer with an empty shared scene and optional auto robot load."""
        if self._running:
            logger.warning("Visualizer is already running")
            return
        
        self._running = True
        startup_t0 = time.perf_counter()

        logger.info(
            "Stale-robot policy: publisher gone → release after %.1fs; publisher "
            "alive but silent → hide after %.1fs (checked every %.1fs)",
            float(getattr(self.config, "prune_remove_missing_after", 1.5) or 0.0),
            float(getattr(self.config, "prune_stale_robots_after", 5.0) or 0.0),
            float(getattr(self.config, "prune_check_interval", 0.5) or 0.5),
        )

        # Shared scene only (grid + client connect hooks + update loop).
        # Per-browser GUI is created in on_client_connect. Start the server
        # first: the browser page can open while the ROS graph is scanned.
        self._ensure_viser_server()

        # Discover robots before browsers connect so pickers are populated.
        self._discovered_robot_topics = self._scan_robot_description_topics()
        self._prune_root_robot_sessions()

        # Non-default robot_description_topic from caller pre-selects that topic.
        configured = self.config.robot_description_topic
        candidates = self._robot_picker_topics()
        if (
            configured
            and configured != "/robot_description"
            and configured in candidates
        ):
            self._selected_robot_topic = configured
        elif len(candidates) == 1:
            self._selected_robot_topic = candidates[0]
        else:
            self._selected_robot_topic = None

        if self._selected_robot_topic:
            logger.info(
                "Auto-loading robot into shared scene in background: %s",
                self._selected_robot_topic,
            )
            # Interface connect + URDF parse + mesh build happen on a worker
            # thread; the browser page is already served by ViserServer and
            # panels bind when the session finishes (see _switch_robot's
            # _bind_waiting_clients).
            self._request_robot_switch(self._selected_robot_topic)
        else:
            logger.info(
                "Empty workspace ready. Open the Viser page and select a robot "
                f"({len(self._discovered_robot_topics)} candidate(s) found)."
            )

        # A browser may have connected while the startup scan was running; its
        # picker/panels were built from an empty snapshot. Refresh them now.
        self._refresh_client_views_after_startup()
        self._start_auto_discovery()

        if os.environ.get("ROS2_VISER_STARTUP_LOG"):
            logger.info(
                "[startup] viser.start() took %.3fs (server+scan+schedule; "
                "robot loads asynchronously)",
                time.perf_counter() - startup_t0,
            )

        logger.info("✅ Visualizer started successfully")

    def _refresh_client_views_after_startup(self) -> None:
        for view in list(self._client_views.values()):
            if view.switching:
                continue
            try:
                self._refresh_client_robot_dropdown(view)
                session = self._robot_sessions.get(self._selected_robot_topic or "")
                if session is not None and self._ensure_session_connected(session):
                    view.selected_robot_topic = self._selected_robot_topic
                    self._reinitialize_client_panels(view)
            except Exception as e:
                logger.debug(f"Client view refresh after startup failed: {e}")
    
    def stop(self):
        """Stop the visualizer and release every resource it created."""
        if not self._running and not self._robot_sessions and not self._client_views:
            logger.debug("Visualizer already stopped")
            return

        self._running = False

        # Stop the periodic "no robot loaded" scanner before tearing down the
        # ROS context / sessions.
        self._stop_auto_discovery()

        # Let an in-flight background auto-load observe _running=False and exit
        # before sessions/scene handles are destroyed.
        switch_deadline = time.monotonic() + 10.0
        while getattr(self, "_switching_robot", False) and time.monotonic() < switch_deadline:
            time.sleep(0.02)

        # Stop the update loop first: it drives the panels we are about to remove.
        if self._update_thread is not None:
            self._update_thread.join(timeout=2.0)
            if self._update_thread.is_alive():
                logger.warning("Update loop did not stop within 2s; continuing teardown")
            self._update_thread = None

        # Tear down every browser's panels/markers.
        for client_id in list(self._client_views.keys()):
            view = self._client_views.pop(client_id, None)
            if view is not None:
                self._cleanup_client_control_ui(view)
        self._cleanup_control_ui()

        # Let any in-flight ROS2 callback finish before destroying interfaces.
        time.sleep(0.1)

        # Disconnect and remove every cached robot session.
        self._destroy_all_sessions()
        self._selected_robot_topic = None

        if self._display_folder_handle is not None:
            safe_remove(self._display_folder_handle, label="display control panel")
            self._display_folder_handle = None

        # Release the rclpy context we created; no-op when the caller owns one.
        try:
            shutdown_rclpy_if_owned()
        except Exception as e:
            logger.debug(f"Failed to shut down rclpy context: {e}")

        # Close the websocket server / share tunnel so the process can exit.
        if self.server is not None:
            try:
                self.server.stop()
            except Exception as e:
                logger.debug(f"Error stopping viser server: {e}")
            self.server = None
        logger.info("Visualizer stopped")
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
