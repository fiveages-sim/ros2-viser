"""Synchronized TF + joint-state render timing and scene-diff helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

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
