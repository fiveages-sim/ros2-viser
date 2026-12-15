"""RViz-parity HUDs rendered as per-browser Viser GUI cards.

Viser has no native screen-space overlay like RViz's Ogre overlay system: the
closest equivalent is per-client GUI content (MDX supports colored inline
spans). These classes port the *data and presentation* of the RViz
``TargetErrorDisplay`` (tracking error + MPC) and ``TeleopModeDisplay``
(event-bus / control-input) HUDs into one shared telemetry object per robot and
per-browser markdown handles.

Topics are subscribed with *relative* names on the robot interface node, which
is in the robot namespace, so namespaced robots resolve them the same way as an
RViz display placed in that namespace.

Display-only: RViz's HUD also forwards mouse clicks as ``teleop/controller_state``
events; that interaction is intentionally not emulated here (no screen-space hit
testing in the browser sidebar).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Deque, Dict, List, Optional, Tuple

from collections import deque

logger = logging.getLogger(__name__)

# Colours taken from the RViz HUD implementation (Ogre ColourValue -> hex).
GREEN = "#047857"
RED = "#B91C1C"
YELLOW = "#B45309"
BLUE = "#1D4ED8"
MUTED = "#64748B"
LABEL = "#0F172A"

ERROR_POS_GREEN_MM = 5.0
ERROR_POS_RED_MM = 20.0
ERROR_ANG_GREEN_DEG = 1.0
ERROR_ANG_RED_DEG = 5.0
ERROR_STALE_S = 1.0
MPC_STALE_S = 1.0
HISTORY_S = 5.0

# WbcCurrentState constants (mirrored to avoid importing ROS in unit tests).
_BASE_TRACKING = 2
_BODY_TRACKING = 2
_HEAD_FORWARD = 3
_HEAD_TRACKING = 1
_ARM_ENABLED = 1

# Raw HTML/CSS is the supported markup for viser >= 1.1 markdown panes (MDX
# expression styles were only supported by 1.0.x). A single <style> block is
# prepended by SessionHud.render(); the cards below use these classes.
HUD_STYLE = """<style>
div:has(> .rv-hud-card){max-width:100%!important;padding-inline:10px!important}
.rv-hud-card{background:rgba(255,255,255,.97);border:1px solid rgba(15,23,42,.14);border-radius:12px;padding:10px 12px;margin:0 0 8px 0;color:#0F172A;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;line-height:1.4;box-shadow:0 4px 14px rgba(15,23,42,.10);min-width:300px;width:100%;box-sizing:border-box}
.rv-hud-head{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;flex-wrap:nowrap}
.rv-hud-title{color:#475569;font-size:10px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;white-space:nowrap}
.rv-hud-title-right{display:flex;align-items:center;gap:6px;white-space:nowrap}
.rv-hud-mpc{display:flex;align-items:center;gap:6px;padding:0 0 8px 0;border-bottom:1px solid rgba(15,23,42,.08);margin-bottom:2px;flex-wrap:nowrap}
.rv-hud-pill{display:inline-flex;align-items:center;gap:4px;color:#475569;background:rgba(15,23,42,.06);border:1px solid rgba(15,23,42,.16);border-radius:999px;padding:1px 8px;font-weight:700;font-size:11px;white-space:nowrap}
.rv-hud-green{color:#047857;background:rgba(16,185,129,.14);border-color:rgba(16,185,129,.30)}
.rv-hud-red{color:#B91C1C;background:rgba(239,68,68,.12);border-color:rgba(239,68,68,.28)}
.rv-hud-yellow{color:#B45309;background:rgba(245,158,11,.14);border-color:rgba(245,158,11,.30)}
.rv-hud-blue{color:#1D4ED8;background:rgba(59,130,246,.12);border-color:rgba(59,130,246,.28)}
.rv-hud-muted{color:#64748B;background:rgba(100,116,139,.10);border-color:rgba(100,116,139,.25)}
.rv-hud-colhead{display:grid;grid-template-columns:minmax(0,1fr) 62px 56px 52px;column-gap:8px;padding:0 0 2px 0}
.rv-hud-row{display:grid;grid-template-columns:minmax(0,1fr) 62px 56px 52px;column-gap:8px;align-items:baseline;padding:6px 0;border-top:1px solid rgba(15,23,42,.08)}
.rv-hud-label{color:#1E293B;font-weight:700;font-size:11px;letter-spacing:.04em;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.rv-hud-status{color:#64748B;font-size:9px;font-weight:400;letter-spacing:0}
.rv-hud-val{font-weight:800;font-size:15px;letter-spacing:.01em;white-space:nowrap;text-align:right}
.rv-hud-unit{color:#64748B;font-size:10px;font-weight:400;margin-left:2px}
.rv-hud-num{text-align:right;white-space:nowrap}
.rv-hud-trend{font-size:10px;letter-spacing:-1px;text-align:right;white-space:nowrap}
.rv-hud-line{display:flex;align-items:center;gap:6px;padding:6px 0;border-top:1px solid rgba(15,23,42,.08);flex-wrap:wrap}
.rv-hud-cols{display:grid;grid-template-columns:1fr 1fr;column-gap:12px;align-items:center;padding:6px 0;border-top:1px solid rgba(15,23,42,.08)}
.rv-hud-cell{display:flex;align-items:center;gap:6px;min-width:0;overflow:hidden}
.rv-hud-cols-3{grid-template-columns:1fr 1fr 1fr}
.rv-hud-caption{color:#64748B;font-size:10px;font-weight:700;letter-spacing:.10em;text-transform:uppercase}
</style>"""

# Merged into HUD_STYLE when `transparent=True`. Targets the viser
# standalone-panel window that contains our cards (the Mantine Paper root), so
# only the HUD panel becomes glassy — the main control panel stays opaque.
HUD_GLASS_CSS = """div.mantine-Paper-root:has(.rv-hud-card){background:rgba(255,255,255,.34)!important;backdrop-filter:blur(14px) saturate(1.15);box-shadow:0 10px 32px rgba(15,23,42,.22)!important}
div.mantine-Paper-root:has(.rv-hud-card) .rv-hud-card{background:rgba(255,255,255,.50)!important;border-color:rgba(255,255,255,.66)!important;box-shadow:0 2px 10px rgba(15,23,42,.10)!important}"""


def _el(tag: str, content: str, cls: str = "", style: str = "") -> str:
    attrs = f' class="{cls}"' if cls else ""
    if style:
        attrs += f' style="{style}"'
    return f"<{tag}{attrs}>{content}</{tag}>"


def _esc(text: str) -> str:
    import html as _html

    return _html.escape(str(text), quote=False)


def _color_class(color: str) -> str:
    return {
        GREEN: "rv-hud-green",
        RED: "rv-hud-red",
        YELLOW: "rv-hud-yellow",
        BLUE: "rv-hud-blue",
    }.get(color, "rv-hud-muted")


def _pill(text: str, color: str) -> str:
    return _el("span", _esc(text), "rv-hud-pill " + _color_class(color))


def _title(text: str) -> str:
    return _el("span", _esc(text), "rv-hud-title")


def _cell(caption: str, content: str) -> str:
    return _el(
        "div",
        _el("span", _esc(caption), "rv-hud-caption") + content,
        "rv-hud-cell",
    )


def _unit(text: str) -> str:
    return _el("span", text, "rv-hud-unit")


def _metric(value_text: str, unit: str, color: str) -> str:
    return (
        _el("span", _esc(value_text), "rv-hud-val " + _color_class(color))
        + _unit(unit)
    )


def _fmt(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "--"
    return f"{value:.{digits}f}"


def _value_color(value: Optional[float], green: float, red: float) -> str:
    if value is None or value < 0:
        return MUTED
    if value <= green:
        return GREEN
    if value >= red:
        return RED
    return YELLOW


def _sparkline(
    values: List[Optional[float]], ceiling: float, color: str, max_chars: int = 12
) -> str:
    """Tiny unicode sparkline (robust inside raw HTML markdown, no JS needed)."""
    chars = " ▁▂▃▄▅▆▇█"
    if not values or ceiling <= 0:
        return ""
    if max_chars > 0 and len(values) > max_chars:
        step = len(values) / max_chars
        values = [values[min(len(values) - 1, int(i * step))] for i in range(max_chars)]
    out = []
    for value in values:
        if value is None:
            out.append(" ")
            continue
        ratio = max(0.0, min(1.0, float(value) / ceiling))
        out.append(chars[1 + int(ratio * (len(chars) - 2))])
    return _el("span", "".join(out), "rv-hud-trend " + _color_class(color))


def _quat_angle_deg(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> Optional[float]:
    """Angle between two orientations in degrees (same formula as the RViz HUD)."""
    import math

    try:
        qa = [float(x) for x in a]
        qb = [float(x) for x in b]
        na = math.sqrt(sum(x * x for x in qa))
        nb = math.sqrt(sum(x * x for x in qb))
        if na < 1e-9 or nb < 1e-9:
            return None
        dot = abs(sum(x * y for x, y in zip(qa, qb)) / (na * nb))
        dot = max(-1.0, min(1.0, dot))
        return math.degrees(2.0 * math.acos(dot))
    except (TypeError, ValueError):
        return None


def _pose_position(pose: Any) -> Optional[Tuple[float, float, float]]:
    try:
        p = pose.pose.position if hasattr(pose, "pose") else pose.position
        return (float(p.x), float(p.y), float(p.z))
    except Exception:
        return None


def _pose_orientation(pose: Any) -> Optional[Tuple[float, float, float, float]]:
    try:
        q = pose.pose.orientation if hasattr(pose, "pose") else pose.orientation
        return (float(q.x), float(q.y), float(q.z), float(q.w))
    except Exception:
        return None


def _pose_frame(pose: Any) -> str:
    try:
        return str(pose.header.frame_id or "")
    except Exception:
        return ""


def _position_error_mm(a: Any, b: Any) -> Optional[float]:
    import math

    pa, pb = _pose_position(a), _pose_position(b)
    if pa is None or pb is None:
        return None
    return 1000.0 * math.dist(pa, pb)


def _planar_position_error_mm(a: Any, b: Any) -> Optional[float]:
    import math

    pa, pb = _pose_position(a), _pose_position(b)
    if pa is None or pb is None:
        return None
    return 1000.0 * math.hypot(pa[0] - pb[0], pa[1] - pb[1])


def _yaw_error_deg(
    a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]
) -> Optional[float]:
    import math

    def _yaw(q: Tuple[float, float, float, float]) -> Optional[float]:
        try:
            x, y, z, w = (float(v) for v in q)
        except (TypeError, ValueError):
            return None
        n = math.sqrt(x * x + y * y + z * z + w * w)
        if n < 1e-9:
            return None
        x, y, z, w = x / n, y / n, z / n, w / n
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    ya, yb = _yaw(a), _yaw(b)
    if ya is None or yb is None:
        return None
    dyaw = math.atan2(math.sin(ya - yb), math.cos(ya - yb))
    return abs(math.degrees(dyaw))


@dataclass
class _Sample:
    pose: Any = None
    received: float = 0.0
    valid: bool = False


@dataclass
class _MpcSample:
    solve_ms: float = 0.0
    period_ms: float = 0.0
    received: float = 0.0
    valid: bool = False


@dataclass
class ErrorRow:
    title: str
    pos_mm: Optional[float]
    ang_deg: Optional[float]
    status: str
    spark_pos: str = ""
    spark_ang: str = ""
    enabled: bool = False


@dataclass
class ErrorHudSnapshot:
    active: bool
    rows: List[ErrorRow]
    mpc_ms: Optional[float]
    mpc_status: str
    mpc_spark: str


class ErrorHudTelemetry:
    """Tracking-error + MPC telemetry for one robot (RViz TargetErrorDisplay)."""

    _TOPICS = (
        ("left_current_pose", 0, 0),
        ("left_current_target", 0, 1),
        ("right_current_pose", 1, 0),
        ("right_current_target", 1, 1),
        ("body_current_pose", 2, 0),
        ("body_current_target", 2, 1),
        ("head_current_pose", 3, 0),
        ("head_current_target", 3, 1),
        ("base_current_target", 4, 1),
    )

    def __init__(self, interface: Any) -> None:
        self._interface = interface
        self._subscriptions: List[Any] = []
        self._samples: Dict[Tuple[int, int], _Sample] = {}
        self._mpc = _MpcSample()
        self._history: Dict[Tuple[int, int], Deque[Tuple[float, Optional[float]]]] = {}
        self._mpc_history: Deque[Tuple[float, Optional[float]]] = deque()
        self._last_ocs2: Optional[bool] = None

    # -- lifecycle ------------------------------------------------------
    def start(self) -> None:
        try:
            from geometry_msgs.msg import PoseStamped
            from rclpy.qos import qos_profile_sensor_data
            from arms_ros2_control_msgs.msg import MpcTiming
        except Exception as exc:  # pragma: no cover - requires ROS env
            logger.warning("Error HUD disabled (ROS messages unavailable): %s", exc)
            return
        node = getattr(self._interface, "robot_node", None)
        if node is None:
            return
        has_right_arm = getattr(self._interface, "right_arm_handler", None) is not None
        for topic, row, side in self._TOPICS:
            if row == 1 and not has_right_arm:
                continue
            try:
                sub = node.create_subscription(
                    PoseStamped,
                    topic,
                    lambda msg, r=row, s=side: self._on_pose(msg, r, s),
                    qos_profile_sensor_data,
                )
                self._subscriptions.append(sub)
            except Exception as exc:
                logger.debug("Error HUD subscription %s failed: %s", topic, exc)
        try:
            sub = node.create_subscription(
                MpcTiming, "mpc_timing", self._on_mpc, qos_profile_sensor_data
            )
            self._subscriptions.append(sub)
        except Exception as exc:
            logger.debug("Error HUD mpc_timing subscription failed: %s", exc)

    def close(self) -> None:
        node = getattr(self._interface, "robot_node", None)
        for sub in self._subscriptions:
            try:
                if node is not None:
                    node.destroy_subscription(sub)
            except Exception:
                pass
        self._subscriptions.clear()

    # -- callbacks ------------------------------------------------------
    def _on_pose(self, msg: Any, row: int, side: int) -> None:
        self._samples[(row, side)] = _Sample(pose=msg, received=time.monotonic(), valid=True)

    def _on_mpc(self, msg: Any) -> None:
        try:
            solve_ms = float(msg.solve_us) / 1000.0
            period_ms = float(msg.period_us) / 1000.0
        except Exception:
            return
        self._mpc = _MpcSample(
            solve_ms=solve_ms, period_ms=period_ms,
            received=time.monotonic(), valid=True,
        )

    # -- state ----------------------------------------------------------
    def _active_rows(self) -> List[bool]:
        wbc = getattr(self._interface, "wbc_state", None)
        if wbc is not None:
            try:
                return [
                    wbc.left_arm_state == _ARM_ENABLED,
                    wbc.right_arm_state == _ARM_ENABLED,
                    wbc.body_state == _BODY_TRACKING and wbc.head_state != _HEAD_FORWARD,
                    wbc.head_state == _HEAD_TRACKING,
                    getattr(wbc, "base_state", None) == _BASE_TRACKING,
                ]
            except Exception:
                pass
        # Split / dual / single-arm (no WBC state): show ends that have a target.
        return [
            True,
            self._samples.get((1, 1), _Sample()).valid,
            self._samples.get((2, 1), _Sample()).valid,
            self._samples.get((3, 1), _Sample()).valid,
            self._samples.get((4, 1), _Sample()).valid,
        ]

    def _measured_base_sample(self, target_frame: str, now: float) -> _Sample:
        cached = self._samples.get((4, 0))
        if cached is not None and cached.valid:
            return cached
        if not target_frame:
            return _Sample()
        get_base_pose = getattr(self._interface, "get_base_current_pose", None)
        if not callable(get_base_pose):
            return _Sample()
        pose = get_base_pose(frame_id=target_frame)
        if pose is None:
            return _Sample()
        received = now
        get_last_tf_time = getattr(self._interface, "get_last_tf_time", None)
        if callable(get_last_tf_time):
            cfg = getattr(self._interface, "config", None)
            base_link = (getattr(cfg, "base_marker_link_name", None) or "base_footprint").strip() or "base_footprint"
            tf_wall = float(get_last_tf_time([base_link]))
            if tf_wall > 0.0:
                age = time.time() - tf_wall
                if age > ERROR_STALE_S:
                    received = now - age
        return _Sample(
            pose=SimpleNamespace(
                header=SimpleNamespace(frame_id=target_frame),
                pose=pose,
            ),
            received=received,
            valid=True,
        )

    def _update_history(self, key: Tuple[int, int], value: Optional[float], now: float) -> None:
        history = self._history.setdefault(key, deque())
        history.append((now, value))
        while history and history[0][0] < now - HISTORY_S:
            history.popleft()

    def _spark(self, key: Tuple[int, int], ceiling: float, color: str) -> str:
        return _sparkline(
            [value for _, value in self._history.get(key, ())], ceiling, color, max_chars=9
        )

    def snapshot(self) -> ErrorHudSnapshot:
        now = time.monotonic()
        try:
            ocs2 = int(self._interface.get_fsm_state()) == 3
        except Exception:
            ocs2 = False
        if self._last_ocs2 is not None and ocs2 != self._last_ocs2:
            # RViz clears curves and measured validity on FSM changes.
            self._history.clear()
            self._mpc_history.clear()
            for key, sample in list(self._samples.items()):
                if key[1] == 0:
                    sample.valid = False
        self._last_ocs2 = ocs2

        active = self._active_rows() if ocs2 else [False, False, False, False, False]
        titles = ["LEFT ARM" if active[1] else "ARM", "RIGHT ARM", "BODY", "HEAD", "BASE"]
        thresholds = (ERROR_POS_GREEN_MM, ERROR_POS_RED_MM, ERROR_ANG_GREEN_DEG, ERROR_ANG_RED_DEG)
        rows: List[ErrorRow] = []
        for row in range(5):
            target = self._samples.get((row, 1), _Sample())
            if row == 4:
                measured = self._measured_base_sample(_pose_frame(target.pose), now) if active[row] else _Sample()
            else:
                measured = self._samples.get((row, 0), _Sample())
            pos = ang = None
            status = ""
            if active[row]:
                if not measured.valid or not target.valid:
                    status = "Waiting for poses"
                elif now - measured.received > ERROR_STALE_S:
                    status = "State timed out"
                elif not _pose_frame(measured.pose) or _pose_frame(measured.pose) != _pose_frame(target.pose):
                    status = "Frame mismatch"
                else:
                    if row == 4:
                        pos = _planar_position_error_mm(measured.pose, target.pose)
                        qa = _pose_orientation(measured.pose)
                        qb = _pose_orientation(target.pose)
                        ang = _yaw_error_deg(qa, qb) if qa is not None and qb is not None else None
                    else:
                        pos = _position_error_mm(measured.pose, target.pose)
                        qa = _pose_orientation(measured.pose)
                        qb = _pose_orientation(target.pose)
                        ang = _quat_angle_deg(qa, qb) if qa is not None and qb is not None else None
                    if pos is None or ang is None:
                        status = "Invalid pose"
                        pos = ang = None
                self._update_history((row, 0), pos, now)
                self._update_history((row, 1), ang, now)
            pos_color = _value_color(pos, *thresholds[:2])
            ang_color = _value_color(ang, *thresholds[2:])
            rows.append(ErrorRow(
                title=titles[row],
                pos_mm=pos,
                ang_deg=ang,
                status=status,
                spark_pos=self._spark((row, 0), 2 * thresholds[1], pos_color),
                spark_ang=self._spark((row, 1), 2 * thresholds[3], ang_color),
                enabled=bool(active[row]),
            ))

        mpc_valid = self._mpc.valid and (now - self._mpc.received) <= MPC_STALE_S
        mpc_ms = self._mpc.solve_ms if mpc_valid else None
        if not mpc_valid:
            mpc_status = "Waiting for timing"
        elif self._mpc.period_ms > 0 and self._mpc.solve_ms > self._mpc.period_ms:
            mpc_status = "OVER PERIOD"
        else:
            mpc_status = "OK"
        if ocs2:
            self._mpc_history.append((now, mpc_ms))
            while self._mpc_history and self._mpc_history[0][0] < now - HISTORY_S:
                self._mpc_history.popleft()
        mpc_color = MUTED if mpc_ms is None else (
            RED if mpc_status == "OVER PERIOD" else GREEN
        )
        mpc_spark = _sparkline(
            [value for _, value in self._mpc_history],
            max(1.0, 2.0 * self._mpc.period_ms),
            mpc_color,
        )
        return ErrorHudSnapshot(
            active=ocs2,
            rows=rows,
            mpc_ms=mpc_ms,
            mpc_status=mpc_status,
            mpc_spark=mpc_spark,
        )

    # -- rendering ------------------------------------------------------
    def render(self) -> Tuple[str, bool]:
        snapshot = self.snapshot()
        if not snapshot.active:
            return "", False
        mpc_color = MUTED if snapshot.mpc_ms is None else (
            RED if snapshot.mpc_status == "OVER PERIOD" else GREEN
        )
        mpc_row = (
            _title("MPC")
            + " "
            + _metric(_fmt(snapshot.mpc_ms), "ms", mpc_color)
            + " "
            + _pill(snapshot.mpc_status, mpc_color)
            + (" " + snapshot.mpc_spark if snapshot.mpc_spark else "")
        )
        colhead = _el(
            "div",
            _el("span", "")
            + _el("span", "POS", "rv-hud-caption rv-hud-num")
            + _el("span", "ANG", "rv-hud-caption rv-hud-num")
            + _el("span", "5s", "rv-hud-caption rv-hud-num"),
            "rv-hud-colhead",
        )
        rows_html = []
        for row in snapshot.rows:
            if not row.enabled:
                continue
            pos_color = _value_color(row.pos_mm, ERROR_POS_GREEN_MM, ERROR_POS_RED_MM)
            ang_color = _value_color(row.ang_deg, ERROR_ANG_GREEN_DEG, ERROR_ANG_RED_DEG)
            label = _el("span", _esc(row.title), "rv-hud-label")
            if row.status:
                label += _el("span", " " + _esc(row.status), "rv-hud-status")
            rows_html.append(
                _el(
                    "div",
                    _el("span", label)
                    + _el("span", _metric(_fmt(row.pos_mm), "mm", pos_color), "rv-hud-num")
                    + _el("span", _metric(_fmt(row.ang_deg), "\u00b0", ang_color), "rv-hud-num")
                    + (row.spark_pos or ""),
                    "rv-hud-row",
                )
            )
        if not rows_html:
            rows_html.append(
                _el("div", "Waiting for tracking data...", "rv-hud-status", "padding:6px 0")
            )
        body = _el("div", _el("div", mpc_row, "rv-hud-mpc") + colhead + "".join(rows_html))
        head = _el("div", _title("Tracking error"), "rv-hud-head")
        return _el("div", head + body, "rv-hud-card"), True


@dataclass
class _TeleopSample:
    enabled: bool = False
    update_mode: bool = False
    chassis_mode: bool = False
    body_tracking: bool = False
    dex_hand_session: bool = False
    mirror: bool = False
    left_paused: bool = False
    right_paused: bool = False
    left_grip_pct: bool = True
    right_grip_pct: bool = True
    left_stick_plane: int = 0
    right_stick_plane: int = 0
    body_stick_plane: int = 0
    body_right_stick_plane: int = 0
    valid: bool = False


@dataclass
class _JoySample:
    active: bool = False
    chassis_mode: bool = False
    mirror: bool = False
    speed_level: int = 0
    arm_target: int = 1
    valid: bool = False


class TeleopHudTelemetry:
    """RViz TeleopModeDisplay data (event bus + control input cards)."""

    def __init__(self, interface: Any) -> None:
        self._interface = interface
        self._subscriptions: List[Any] = []
        self.mode = _TeleopSample()
        self.joy = _JoySample()

    def start(self) -> None:
        try:
            from std_msgs.msg import Int32
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            from arms_ros2_control_msgs.msg import Inputs, TeleopMode, TeleopModeState
        except Exception as exc:  # pragma: no cover - requires ROS env
            logger.warning("Teleop HUD disabled (ROS messages unavailable): %s", exc)
            return
        node = getattr(self._interface, "robot_node", None)
        if node is None:
            return
        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        def on_mode(msg: Any) -> None:
            self.mode = _TeleopSample(
                enabled=bool(msg.enabled),
                update_mode=bool(msg.update_mode),
                chassis_mode=bool(msg.chassis_mode),
                body_tracking=False,
                dex_hand_session=self.mode.dex_hand_session,
                mirror=bool(msg.mirror_movement),
                left_paused=bool(msg.left_arm_paused),
                right_paused=bool(msg.right_arm_paused),
                left_grip_pct=bool(msg.left_gripper_percent_mode),
                right_grip_pct=bool(msg.right_gripper_percent_mode),
                left_stick_plane=int(msg.left_stick_plane),
                right_stick_plane=int(msg.right_stick_plane),
                body_stick_plane=int(msg.body_stick_plane),
                body_right_stick_plane=int(msg.body_right_stick_plane),
                valid=True,
            )
            self._refresh_body_tracking()

        def on_caps(msg: Any) -> None:
            self.mode.dex_hand_session = int(getattr(msg, "data", 0)) != 0

        def on_joy_mode(msg: Any) -> None:
            control_mode = int(getattr(msg, "control_mode", 0))
            self.joy = _JoySample(
                active=bool(msg.active),
                chassis_mode=control_mode == 1,
                mirror=bool(msg.mirror_movement),
                speed_level=int(msg.speed_level),
                arm_target=self.joy.arm_target,
                valid=True,
            )

        def on_input(msg: Any) -> None:
            target = int(getattr(msg, "target", 0))
            if target in (1, 2):
                self.joy.arm_target = target

        for msg_type, topic, callback, qos in (
            (TeleopModeState, "teleop/mode_state", on_mode, latched),
            (Int32, "teleop/optical_r0_caps", on_caps, latched),
            (TeleopMode, "teleop_mode", on_joy_mode, latched),
            (Inputs, "control_input", on_input, 10),
        ):
            try:
                self._subscriptions.append(node.create_subscription(msg_type, topic, callback, qos))
            except Exception as exc:
                logger.debug("Teleop HUD subscription %s failed: %s", topic, exc)

    def _refresh_body_tracking(self) -> None:
        wbc = getattr(self._interface, "wbc_state", None)
        if wbc is None:
            return
        try:
            self.mode.body_tracking = int(wbc.body_state) == _BODY_TRACKING
        except Exception:
            self.mode.body_tracking = False

    def close(self) -> None:
        node = getattr(self._interface, "robot_node", None)
        for sub in self._subscriptions:
            try:
                if node is not None:
                    node.destroy_subscription(sub)
            except Exception:
                pass
        self._subscriptions.clear()

    # -- rendering ------------------------------------------------------
    def _event_bus_card(self) -> Optional[str]:
        m = self.mode
        if not (m.valid and m.enabled):
            return None
        self._refresh_body_tracking()
        on = GREEN if m.update_mode else BLUE
        if m.chassis_mode:
            left_caption = right_caption = "CHASSIS"
            left_stick, right_stick = "XY", "YAW"
            left_color = right_color = YELLOW
        elif m.body_tracking:
            # Small stick now drives the waist: left stick selects the waist
            # translation plane (XY / X+ROLL), right stick the lift/yaw plane
            # (Z+YAW / PITCH+YAW).
            left_caption = "WAIST L"
            right_caption = "WAIST R"
            left_stick = "ROLL" if m.body_stick_plane else "XY"
            right_stick = "PYAW" if m.body_right_stick_plane else "ZYAW"
            left_color = YELLOW if m.body_stick_plane else BLUE
            right_color = YELLOW
        else:
            left_caption = "STICK L"
            right_caption = "STICK R"
            left_stick = "ZYAW" if m.left_stick_plane else "XY"
            right_stick = "ZYAW" if m.right_stick_plane else "XY"
            left_color = YELLOW if m.left_stick_plane else BLUE
            right_color = YELLOW if m.right_stick_plane else BLUE
        grip_left = "%" if m.left_grip_pct else "SW"
        grip_right = "%" if m.right_grip_pct else "SW"

        head = _el(
            "div",
            _title("Teleop")
            + _el(
                "span",
                _pill("TELEOP ON" if m.update_mode else "TELEOP OFF", on)
                + " "
                + _pill(
                    "MIRROR ON" if m.mirror else "MIRROR OFF",
                    YELLOW if m.mirror else MUTED,
                ),
                "rv-hud-title-right",
            ),
            "rv-hud-head",
        )
        rows = [
            _el(
                "div",
                _cell(
                    "L",
                    _pill(
                        "PAUSE" if m.left_paused else "RUN",
                        RED if m.left_paused else GREEN,
                    ),
                )
                + _cell(
                    "R",
                    _pill(
                        "PAUSE" if m.right_paused else "RUN",
                        RED if m.right_paused else GREEN,
                    ),
                ),
                "rv-hud-cols",
            )
        ]
        if not m.dex_hand_session or m.chassis_mode:
            rows.append(
                _el(
                    "div",
                    _cell(left_caption, _pill(left_stick, left_color))
                    + _cell(right_caption, _pill(right_stick, right_color)),
                    "rv-hud-cols",
                )
            )
        if not m.dex_hand_session:
            rows.append(
                _el(
                    "div",
                    _cell(
                        "GRIP L",
                        _pill(grip_left, BLUE if m.left_grip_pct else YELLOW),
                    )
                    + _cell(
                        "GRIP R",
                        _pill(grip_right, BLUE if m.right_grip_pct else YELLOW),
                    ),
                    "rv-hud-cols",
                )
            )
        return _el("div", head + "".join(rows), "rv-hud-card")

    def _control_input_card(self) -> Optional[str]:
        j = self.joy
        if not (j.valid and j.active):
            return None
        target = "CHASSIS" if j.chassis_mode else ("ARM R" if j.arm_target == 2 else "ARM L")
        target_color = YELLOW if j.chassis_mode or j.arm_target == 2 else BLUE
        body = _el(
            "div",
            _cell("TARGET", _pill(target, target_color))
            + _cell(
                "MIRROR",
                _pill(
                    "ON" if j.mirror else "OFF",
                    YELLOW if j.mirror else MUTED,
                ),
            )
            + _cell(
                "SPD",
                _pill(
                    "HIGH" if j.speed_level else "LOW",
                    YELLOW if j.speed_level else BLUE,
                ),
            ),
            "rv-hud-cols rv-hud-cols-3",
        )
        head = _el(
            "div",
            _title("Control input") + _el("span", "", "rv-hud-title-right"),
            "rv-hud-head",
        )
        return _el("div", head + body, "rv-hud-card")

    def render(self) -> Tuple[str, bool]:
        # `teleop/mode_state` usually arrives before the transient-local WBC
        # state; refresh the BODY_TRACKING flag here so the waist-stick
        # semantics appear as soon as both messages are available.
        if self.mode.valid:
            self._refresh_body_tracking()
            if not (self.mode.enabled and self.mode.update_mode):
                # TELEOP OFF (event bus disabled or UPDATE=OFF): hide the whole
                # teleop HUD instead of showing a muted "TELEOP OFF" card.
                return "", False
        cards = [card for card in (self._event_bus_card(), self._control_input_card()) if card]
        if not cards:
            return "", False
        return "\n".join(cards), True


class SessionHud:
    """Per-robot HUD telemetry shared by every browser showing that robot."""

    def __init__(
        self,
        interface: Any,
        *,
        enable_error: bool = True,
        enable_teleop: bool = True,
        transparent: bool = True,
    ) -> None:
        self.interface = interface
        self.error = ErrorHudTelemetry(interface) if enable_error else None
        self.teleop = TeleopHudTelemetry(interface) if enable_teleop else None
        self.transparent = bool(transparent)
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        if self.error is not None:
            self.error.start()
        if self.teleop is not None:
            self.teleop.start()

    def close(self) -> None:
        if self.error is not None:
            self.error.close()
        if self.teleop is not None:
            self.teleop.close()
        self._started = False

    def render(self) -> Tuple[str, str]:
        error_md, error_visible = ("", False)
        teleop_md, teleop_visible = ("", False)
        if self.error is not None:
            try:
                error_md, error_visible = self.error.render()
            except Exception as exc:
                logger.debug("Error HUD render failed: %s", exc)
        if self.teleop is not None:
            try:
                teleop_md, teleop_visible = self.teleop.render()
            except Exception as exc:
                logger.debug("Teleop HUD render failed: %s", exc)
        parts = [part for part in (error_md, teleop_md) if part]
        if not parts:
            return "", False
        style = HUD_STYLE
        if self.transparent:
            style = HUD_STYLE.replace("</style>", HUD_GLASS_CSS + "\n</style>")
        return style + "\n" + "\n".join(parts), error_visible or teleop_visible
