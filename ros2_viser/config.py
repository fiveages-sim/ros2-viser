"""Configuration for ROS2 Viser visualizer."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ROS2ViserConfig:
    """Configuration for ROS2 Viser visualizer.
    
    Args:
        robot_description_topic: ROS2 topic for robot description (URDF).
                                  Default: "/robot_description"
        joint_states_topic: ROS2 topic for joint states. 
                           Default: "/joint_states"
        root_node_name: Root node name in Viser scene. Default: "/robot"
        update_rate: Update rate in Hz. Default: 30.0
        auto_connect: Whether to automatically connect to ROS2 interface.
                     Default: True
    """
    
    robot_description_topic: str = "/robot_description"
    """ROS2 topic for robot description (URDF)."""
    
    joint_states_topic: str = "/joint_states"
    """ROS2 topic for joint states."""
    
    root_node_name: str = "/robot"
    """Root node name in Viser scene."""

    prefer_namespaced_robots: bool = True
    """Ignore a root-namespace ``/robot_description`` when namespaced robots exist.

    Simulations often keep a global ``robot_state_publisher`` publishing
    ``/robot_description`` while the robot actually being driven lives under a
    namespace (``/g1d/robot_description``). Loading both puts an extra, unrelated
    robot in the shared scene, so the root entry is dropped from the picker (and
    any cached root session is removed) as soon as a namespaced robot appears.
    Disable this when you really do want the root robot alongside namespaced ones.
    """

    prune_stale_robots_after: float = 5.0
    """Seconds of silence before a robot that still has a publisher is hidden.

    When a simulation stops but leftover nodes keep the ``robot_description``
    publisher alive, the robot is hidden after this time. Set ``0`` to disable.
    """

    prune_remove_missing_after: float = 1.5
    """Seconds of silence before a robot whose ``robot_description`` publisher
    disappeared is released. Kept short so a stopped simulation is cleaned up
    quickly; a starting stack that re-advertises the topic wins the race."""

    prune_check_interval: float = 0.5
    """Seconds between stale-robot checks (independent from the hide grace)."""

    visualization_frame: str = ""
    """TF frame used as the Viser scene / world frame for placing the robot root.

    Empty string keeps the URDF root fixed at the scene origin. For mobile bases
    (e.g. G1D), prefer ``world`` / ``map`` / ``odom`` so the model and OCS2
    markers share the same ground plane via
    ``lookup_transform(visualization_frame, urdf_root_link)``. Leaving this empty
    while multiple namespaced robots are loaded stacks them at the origin and
    makes world-frame markers look height-shifted by the chassis/lift offset.
    """
    
    update_rate: float = 30
    """Update rate in Hz."""

    panel_rate: float = 15.0
    """Sidebar panel refresh rate in Hz (decoupled from 3D scene updates)."""

    render_delay_sec: float = 0.03
    """Playback buffer (s) aligning dynamic base TF and joint_states timestamps."""
    
    auto_connect: bool = True
    """Whether to automatically connect to ROS2 interface."""
    
    enable_fsm_panel: bool = True
    """Whether to enable FSM (Finite State Machine) control panel. Default: True"""
    
    fsm_command_topic: str = "/fsm_command"
    """ROS2 topic for FSM commands. Default: "/fsm_command" """
    
    enable_gripper_panel: bool = True
    """Whether to enable Gripper control panel. Default: True"""
    
    enable_joint_panel: bool = True
    """Whether to enable Joint control panel. Default: True"""
    
    enable_end_effector_marker: bool = True
    """Whether to enable draggable end-effector marker for sending pose commands. Default: True"""
    
    end_effector_link_name: Optional[str] = None
    """Name of the end-effector link. If None, will try to auto-detect from URDF. Default: None"""
    
    marker_scale: float = 0.15
    """Scale of the draggable marker. Default: 0.15"""
    
    marker_continuous_publish: bool = False
    """Whether to use continuous publish mode for end-effector markers.
    If True, marker position is published continuously while dragging.
    If False, marker position is only published when clicking the send button.
    Default: False"""

    show_current_target_axes: bool = True
    """Show axes for the controller's last dual-arm ``*_current_target`` poses
    (RViz Pose display equivalent). Useful for debugging command vs feedback.
    Default: True"""
    
    language: str = "zh"
    """Language for GUI labels. Options: "zh" (Chinese) or "en" (English). Default: "zh" """
    
    load_collision_meshes: bool = False
    auto_discover_interval: float = 1.5
    """Seconds between graph scans while no robot is loaded (0 disables).

    Only runs while no session is loaded and the user did not explicitly select
    the empty workspace; when a robot appears it is auto-configured.
    """

    auto_load_discovered_robot: bool = True
    """Auto-load a newly discovered robot while none is loaded.

    A root-workspace ``/robot_description`` (the default workspace) is preferred;
    a single namespaced robot is loaded too, multiple namespaced robots wait for
    the user to pick one.
    """

    auto_load_settle: float = 0.5
    """Seconds to keep watching the graph after discovering a robot before it is
    connected (lets the controller stack advertise WBC/action topics first)."""

    wbc_mode_reload_timeout: float = 30.0
    """Seconds after loading a robot during which a late WBC mode upgrade reloads
    the session (0 disables the mode watch)."""

    wbc_mode_watch_interval: float = 1.0
    """Seconds between WBC-mode graph checks for freshly loaded robots."""

    enable_error_hud: bool = True
    """Show the tracking-error / MPC HUD (RViz TargetErrorDisplay parity) in the
    per-browser GUI."""

    enable_teleop_hud: bool = True
    """Show the teleop event-bus / control-input HUD (RViz TeleopModeDisplay
    parity) in the per-browser GUI."""

    hud_rate: float = 10.0
    """HUD refresh rate in Hz (RViz HUD uses 10 Hz for text/colors)."""

    hud_panel_dock: str = "float"
    """Where the standalone HUD panel docks: ``float`` (top-left corner, default),
    ``right``, ``left`` or empty (leave it where the user placed it). Requires
    viser >= 1.1; older versions fall back to an inline markdown block."""

    hud_panel_float_x: float = 16.0
    """CSS-pixel X offset when ``hud_panel_dock == "float"`` (from viewport left)."""

    hud_panel_float_y: float = 16.0
    """CSS-pixel Y offset when ``hud_panel_dock == "float"`` (from viewport top)."""

    hud_panel_width: float = 340.0
    """Width in CSS pixels of the standalone HUD panel."""

    hud_transparent: bool = True
    """Make the HUD panel window and cards translucent glass (3D view visible
    behind), instead of opaque white cards."""
    """Load collision meshes while parsing the URDF at startup.

    Collision geometry is only needed for the "show collision" display; loading
    it eagerly costs ~0.2 s of mesh I/O + scene memory per robot. With the
    default False the collision checkbox still appears when the URDF declares
    collision geometry and loads meshes on first toggle.
    """

    robot_description_timeout: float = 30.0
    """Timeout in seconds for waiting for robot description from ROS2 topic.
    Set to 0.0 to wait indefinitely (no timeout).
    Default: 30.0 seconds"""