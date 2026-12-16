"""Synchronized TF + joint-state render timing and scene-diff helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

PoseTuple = Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]


@dataclass(frozen=True)
class RenderSyncDecision:
    """Sampling timestamp decision for one render frame."""

    query_stamp_ns: Optional[int]
    clock_mismatch: bool = False


class RenderClockSync:
    """Track a smooth playback timestamp behind ``min(t_tf, t_js)``.

    Keeping base TF and joint updates locked to the same physical timestamp lets
    tf2 and ``JointStateHistory`` interpolate across differing publisher rates
    without introducing artificial phase lead or lag between limbs and base.
    """

    def __init__(
        self,
        *,
        render_delay_sec: float = 0.03,
        max_clock_skew_sec: float = 0.5,
        reset_jump_sec: float = 0.5,
        max_lag_sec: float = 0.25,
    ) -> None:
        self._render_delay_ns = max(0, int(float(render_delay_sec) * 1_000_000_000))
        self._max_clock_skew_ns = max(0, int(float(max_clock_skew_sec) * 1_000_000_000))
        self._reset_jump_ns = max(0, int(float(reset_jump_sec) * 1_000_000_000))
        self._max_lag_ns = max(
            self._render_delay_ns, int(float(max_lag_sec) * 1_000_000_000)
        )
        self._play_ns: Optional[int] = None
        self._prev_common_ns: Optional[int] = None
        self._prev_wall: Optional[float] = None
        self._rate: float = 1.0

    def reset(self) -> None:
        self._play_ns = None
        self._prev_common_ns = None
        self._prev_wall = None
        self._rate = 1.0

    def step(
        self,
        *,
        wall_now: float,
        tf_stamp_ns: Optional[int],
        joint_stamp_ns: Optional[int],
        has_dynamic_base_tf: bool,
    ) -> RenderSyncDecision:
        if not has_dynamic_base_tf:
            return RenderSyncDecision(None, False)
        if (
            tf_stamp_ns is None
            or tf_stamp_ns <= 0
            or joint_stamp_ns is None
            or joint_stamp_ns <= 0
        ):
            return RenderSyncDecision(None, False)
        if abs(int(tf_stamp_ns) - int(joint_stamp_ns)) > self._max_clock_skew_ns:
            return RenderSyncDecision(None, True)

        common_ns = min(int(tf_stamp_ns), int(joint_stamp_ns))
        if self._render_delay_ns <= 0:
            self._prev_common_ns = common_ns
            self._prev_wall = wall_now
            self._play_ns = common_ns
            return RenderSyncDecision(common_ns, False)

        target_ns = max(1, common_ns - self._render_delay_ns)

        if (
            self._play_ns is None
            or self._prev_common_ns is None
            or self._prev_wall is None
            or common_ns < self._prev_common_ns - 10_000_000
            or (common_ns - self._prev_common_ns) > self._reset_jump_ns
        ):
            self._rate = 1.0
            self._play_ns = target_ns
        else:
            dt_wall = wall_now - self._prev_wall
            d_common = common_ns - self._prev_common_ns
            if dt_wall > 1e-4 and d_common > 0:
                inst_rate = (d_common / 1e9) / dt_wall
                inst_rate = max(0.1, min(4.0, inst_rate))
                self._rate = 0.85 * self._rate + 0.15 * inst_rate
            advance_ns = int(max(0.0, dt_wall) * self._rate * 1e9)
            play = self._play_ns + advance_ns
            play += int(0.25 * (target_ns - play))
            min_play = max(1, common_ns - self._max_lag_ns)
            self._play_ns = max(min_play, min(common_ns, play))

        self._prev_common_ns = common_ns
        self._prev_wall = wall_now
        return RenderSyncDecision(int(self._play_ns), False)


def _rotmat_to_wxyz(rot: Sequence[Sequence[float]]) -> Tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix into a normalized ``(w, x, y, z)`` quaternion."""
    r00, r01, r02 = float(rot[0][0]), float(rot[0][1]), float(rot[0][2])
    r10, r11, r12 = float(rot[1][0]), float(rot[1][1]), float(rot[1][2])
    r20, r21, r22 = float(rot[2][0]), float(rot[2][1]), float(rot[2][2])
    trace = r00 + r11 + r22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r21 - r12) / s
        y = (r02 - r20) / s
        z = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        w = (r21 - r12) / s
        x = 0.25 * s
        y = (r01 + r10) / s
        z = (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        w = (r02 - r20) / s
        x = (r01 + r10) / s
        y = 0.25 * s
        z = (r12 + r21) / s
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        w = (r10 - r01) / s
        x = (r02 + r20) / s
        y = (r12 + r21) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    inv = 1.0 / norm
    return (w * inv, x * inv, y * inv, z * inv)


@dataclass(frozen=True)
class _MovableJointEntry:
    name: str
    joint_type: str
    frame_handle: object
    p0: Tuple[float, float, float]
    q0: Tuple[float, float, float, float]
    axis: Tuple[float, float, float]
    p_dir: Tuple[float, float, float]
    mimic: Optional[Tuple[str, float, float]]


class FastUrdfUpdater:
    """Bypass full trimesh scene-graph rebuilds by updating only movable Viser joint frames."""

    _SUPPORTED_TYPES = ("fixed", "revolute", "continuous", "prismatic")
    _MOVABLE_TYPES = ("revolute", "continuous", "prismatic")

    def __init__(
        self,
        urdf_vis: object,
        entries: Sequence[_MovableJointEntry],
        mimic_map: Mapping[str, Tuple[str, float, float]],
    ) -> None:
        self.urdf_vis = urdf_vis
        self._entries: Tuple[_MovableJointEntry, ...] = tuple(entries)
        self._mimic_map: Dict[str, Tuple[str, float, float]] = dict(mimic_map)
        self._last_values: List[Optional[float]] = [None] * len(self._entries)

    @classmethod
    def from_viser_urdf(cls, urdf_vis: object) -> Optional["FastUrdfUpdater"]:
        """Build a precomputed updater for a ``ViserUrdf``, or ``None`` to fall back."""
        joint_values = getattr(urdf_vis, "_joint_map_values", None)
        joint_frames = getattr(urdf_vis, "_joint_frames", None)
        scale_raw = getattr(urdf_vis, "_scale", None)
        if (
            joint_values is None
            or joint_frames is None
            or not isinstance(scale_raw, (int, float))
            or len(joint_values) == 0
            or len(joint_values) != len(joint_frames)
        ):
            return None
        scale = float(scale_raw)

        entries: List[_MovableJointEntry] = []
        mimic_map: Dict[str, Tuple[str, float, float]] = {}

        for joint, frame_handle in zip(joint_values, joint_frames):
            jtype = getattr(joint, "type", None)
            if jtype not in cls._SUPPORTED_TYPES:
                return None
            if jtype == "fixed":
                continue

            jname = str(getattr(joint, "name", ""))
            origin = getattr(joint, "origin", None)
            if origin is None:
                p0 = (0.0, 0.0, 0.0)
                r_mat = (
                    (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, 0.0, 1.0),
                )
                q0 = (1.0, 0.0, 0.0, 0.0)
            else:
                p0 = (
                    float(origin[0][3]) * scale,
                    float(origin[1][3]) * scale,
                    float(origin[2][3]) * scale,
                )
                r_mat = (
                    (float(origin[0][0]), float(origin[0][1]), float(origin[0][2])),
                    (float(origin[1][0]), float(origin[1][1]), float(origin[1][2])),
                    (float(origin[2][0]), float(origin[2][1]), float(origin[2][2])),
                )
                q0 = _rotmat_to_wxyz(r_mat)

            axis_raw = getattr(joint, "axis", None)
            if axis_raw is None:
                ax, ay, az = 1.0, 0.0, 0.0
            else:
                ax, ay, az = float(axis_raw[0]), float(axis_raw[1]), float(axis_raw[2])
            anorm = math.sqrt(ax * ax + ay * ay + az * az)
            if anorm > 1e-12:
                ax, ay, az = ax / anorm, ay / anorm, az / anorm
            else:
                ax, ay, az = 1.0, 0.0, 0.0

            p_dir = (
                scale * (r_mat[0][0] * ax + r_mat[0][1] * ay + r_mat[0][2] * az),
                scale * (r_mat[1][0] * ax + r_mat[1][1] * ay + r_mat[1][2] * az),
                scale * (r_mat[2][0] * ax + r_mat[2][1] * ay + r_mat[2][2] * az),
            )

            mimic_obj = getattr(joint, "mimic", None)
            mimic_tuple: Optional[Tuple[str, float, float]] = None
            if mimic_obj is not None:
                mult_raw = getattr(mimic_obj, "multiplier", None)
                off_raw = getattr(mimic_obj, "offset", None)
                mimic_tuple = (
                    str(getattr(mimic_obj, "joint", "")),
                    1.0 if mult_raw is None else float(mult_raw),
                    0.0 if off_raw is None else float(off_raw),
                )
                mimic_map[jname] = mimic_tuple

            entries.append(
                _MovableJointEntry(
                    name=jname,
                    joint_type=jtype,
                    frame_handle=frame_handle,
                    p0=p0,
                    q0=q0,
                    axis=(ax, ay, az),
                    p_dir=p_dir,
                    mimic=mimic_tuple,
                )
            )

        return cls(urdf_vis, entries, mimic_map)

    def reset(self) -> None:
        self._last_values = [None] * len(self._entries)

    def _resolve_joint_value(
        self,
        joint_name: str,
        mimic: Optional[Tuple[str, float, float]],
        joint_cfg: Mapping[str, float],
    ) -> float:
        if mimic is None:
            return float(joint_cfg.get(joint_name, 0.0))
        scale_acc = 1.0
        offset_acc = 0.0
        cur_mimic: Optional[Tuple[str, float, float]] = mimic
        for _ in range(8):
            if cur_mimic is None:
                break
            src, mult, off = cur_mimic
            offset_acc += scale_acc * off
            scale_acc *= mult
            if src in joint_cfg:
                return float(joint_cfg[src]) * scale_acc + offset_acc
            cur_mimic = self._mimic_map.get(src)
        return offset_acc

    def prepare(
        self,
        joint_cfg: Mapping[str, float],
        *,
        tol: float = 1e-6,
    ) -> Tuple[
        List[Tuple[object, Tuple[float, float, float, float]]],
        List[Tuple[object, Tuple[float, float, float]]],
        List[Tuple[int, float]],
    ]:
        """Compute local frame writes outside ``server.atomic()`` for changed joints only."""
        wxyz_writes: List[Tuple[object, Tuple[float, float, float, float]]] = []
        pos_writes: List[Tuple[object, Tuple[float, float, float]]] = []
        updates_meta: List[Tuple[int, float]] = []

        for idx, entry in enumerate(self._entries):
            val = self._resolve_joint_value(entry.name, entry.mimic, joint_cfg)
            prev = self._last_values[idx]
            if prev is not None and abs(val - prev) <= tol:
                continue

            if entry.joint_type in ("revolute", "continuous"):
                half = 0.5 * val
                s_h = math.sin(half)
                c_h = math.cos(half)
                w0, x0, y0, z0 = entry.q0
                ax, ay, az = entry.axis
                rx, ry, rz = ax * s_h, ay * s_h, az * s_h
                wxyz_writes.append(
                    (
                        entry.frame_handle,
                        (
                            w0 * c_h - x0 * rx - y0 * ry - z0 * rz,
                            w0 * rx + x0 * c_h + y0 * rz - z0 * ry,
                            w0 * ry - x0 * rz + y0 * c_h + z0 * rx,
                            w0 * rz + x0 * ry - y0 * rx + z0 * c_h,
                        ),
                    )
                )
            else:
                p0 = entry.p0
                p_dir = entry.p_dir
                pos_writes.append(
                    (
                        entry.frame_handle,
                        (
                            p0[0] + p_dir[0] * val,
                            p0[1] + p_dir[1] * val,
                            p0[2] + p_dir[2] * val,
                        ),
                    )
                )
            updates_meta.append((idx, val))

        return (wxyz_writes, pos_writes, updates_meta)

    def apply(
        self,
        batch: Tuple[
            List[Tuple[object, Tuple[float, float, float, float]]],
            List[Tuple[object, Tuple[float, float, float]]],
            List[Tuple[int, float]],
        ],
    ) -> int:
        """Apply prepared frame writes inside ``server.atomic()`` and cache values."""
        wxyz_writes, pos_writes, updates_meta = batch
        for frame_handle, wxyz in wxyz_writes:
            frame_handle.wxyz = wxyz
        for frame_handle, pos in pos_writes:
            frame_handle.position = pos
        for idx, val in updates_meta:
            self._last_values[idx] = val
        return len(wxyz_writes) + len(pos_writes)


def poses_close(
    a: Optional[PoseTuple],
    b: Optional[PoseTuple],
    *,
    pos_tol: float = 1e-6,
    quat_tol: float = 1e-6,
) -> bool:
    """Compare two ``((x, y, z), (w, x, y, z))`` pose tuples (q/-q invariant)."""
    if a is None or b is None:
        return a is b
    pa, qa = a
    pb, qb = b
    if (
        abs(pa[0] - pb[0]) > pos_tol
        or abs(pa[1] - pb[1]) > pos_tol
        or abs(pa[2] - pb[2]) > pos_tol
    ):
        return False
    dot = abs(
        qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3]
    )
    return dot >= (1.0 - quat_tol)


def joint_cfgs_close(
    a: Optional[Mapping[str, float]],
    b: Mapping[str, float],
    *,
    tol: float = 1e-6,
) -> bool:
    """Compare two joint-name→position dicts within ``tol``."""
    if a is None or len(a) != len(b):
        return False
    for key, val in b.items():
        prev = a.get(key)
        if prev is None or abs(prev - val) > tol:
            return False
    return True
