"""Unit tests for synchronized TF + joint rendering, atomic batching, and dedup."""

from __future__ import annotations

import contextlib
import math
from types import SimpleNamespace

import numpy as np
import pytest
import viser.transforms as vtf

pytest.importorskip(
    "arms_ros2_control_msgs.msg", reason="needs a sourced ROS workspace"
)

from ros2_robot_interface.utils.joint_history import JointStateHistory  # noqa: E402
from ros2_viser.render_sync import (  # noqa: E402
    FastUrdfUpdater,
    RenderClockSync,
    joint_cfgs_close,
    poses_close,
)
from ros2_viser.visualizer import ROS2ViserVisualizer  # noqa: E402


def test_render_clock_sync_fixed_base_and_clock_mismatch():
    sync = RenderClockSync(render_delay_sec=0.03, max_clock_skew_sec=0.5)

    # Fixed base: zero artificial latency.
    d_fixed = sync.step(
        wall_now=1.0,
        tf_stamp_ns=10_000_000_000,
        joint_stamp_ns=10_000_000_000,
        has_dynamic_base_tf=False,
    )
    assert d_fixed.query_stamp_ns is None
    assert d_fixed.clock_mismatch is False

    # Unstamped / missing stamp falls back cleanly.
    d_zero = sync.step(
        wall_now=1.0,
        tf_stamp_ns=0,
        joint_stamp_ns=10_000_000_000,
        has_dynamic_base_tf=True,
    )
    assert d_zero.query_stamp_ns is None
    assert d_zero.clock_mismatch is False

    # Cross-clock domain mismatch (e.g. sim vs wall) flags mismatch & falls back.
    d_skew = sync.step(
        wall_now=1.0,
        tf_stamp_ns=1_700_000_000_000_000_000,
        joint_stamp_ns=10_000_000_000,
        has_dynamic_base_tf=True,
    )
    assert d_skew.query_stamp_ns is None
    assert d_skew.clock_mismatch is True


def test_render_clock_sync_tracks_slow_sim_and_eliminates_sawtooth():
    """Simulate 50 Hz base + 200 Hz compensating arm; synced EE world X stays ~0."""
    # World X of EE = base_x(t) + arm_q(t), where arm keeps world X = 0.0 (arm_q = -base_x).
    v_base = 1.0  # m/s
    dt_sim = 0.005  # 200 Hz sim step; wall runs slower at 0.5x realtime
    sim_scale = 0.5

    tf_samples: list[tuple[int, float]] = []
    joint_hist = JointStateHistory(window_sec=1.0)
    sync = RenderClockSync(render_delay_sec=0.03)

    def lookup_base_linear(q_ns: int) -> float:
        for idx in range(1, len(tf_samples)):
            t0, x0 = tf_samples[idx - 1]
            t1, x1 = tf_samples[idx]
            if t0 <= q_ns <= t1:
                return x0 + ((q_ns - t0) / float(t1 - t0)) * (x1 - x0)
        return tf_samples[-1][1]

    world_ee_unsynced: list[float] = []
    world_ee_synced: list[float] = []

    wall_t = 0.0
    for step_idx in range(120):  # 0.6 s sim time (1.2 s wall)
        sim_ns = 1_000_000_000 + int(step_idx * dt_sim * 1e9)
        t_sec = step_idx * dt_sim
        if step_idx % 4 == 0:  # 50 Hz TF
            tf_samples.append((sim_ns, v_base * t_sec))
        # 200 Hz arm joint compensating world base motion
        joint_hist.record(["arm"], [-v_base * t_sec], stamp_ns=sim_ns)

        wall_t += dt_sim / sim_scale
        if step_idx >= 12:
            # Unsynced: latest TF + latest joint_state differ by up to 15 ms -> 15 mm sawtooth!
            ee_unsynced = tf_samples[-1][1] + joint_hist.sample(None)["arm"]
            world_ee_unsynced.append(abs(ee_unsynced))

            decision = sync.step(
                wall_now=wall_t,
                tf_stamp_ns=tf_samples[-1][0],
                joint_stamp_ns=joint_hist.latest_stamp_ns,
                has_dynamic_base_tf=True,
            )
            assert decision.query_stamp_ns is not None
            bx = lookup_base_linear(decision.query_stamp_ns)
            aq = joint_hist.sample(decision.query_stamp_ns)["arm"]
            world_ee_synced.append(abs(bx + aq))

    assert max(world_ee_unsynced) > 0.014
    assert max(world_ee_synced) < 1e-6


def test_render_clock_sync_resets_on_clock_regression():
    sync = RenderClockSync(render_delay_sec=0.03, reset_jump_sec=0.5)
    d1 = sync.step(
        wall_now=1.0,
        tf_stamp_ns=10_000_000_000,
        joint_stamp_ns=10_000_000_000,
        has_dynamic_base_tf=True,
    )
    assert d1.query_stamp_ns == 9_970_000_000

    # Simulator restarts at t = 0.2 s
    d2 = sync.step(
        wall_now=1.02,
        tf_stamp_ns=200_000_000,
        joint_stamp_ns=200_000_000,
        has_dynamic_base_tf=True,
    )
    assert d2.query_stamp_ns == 170_000_000


def test_pose_and_joint_dedup_helpers():
    a = ((1.0, 2.0, 3.0), (1.0, 0.0, 0.0, 0.0))
    # Negated quaternion represents the exact same rotation.
    b = ((1.0, 2.0, 3.0), (-1.0, 0.0, 0.0, 0.0))
    c = ((1.001, 2.0, 3.0), (1.0, 0.0, 0.0, 0.0))
    assert poses_close(a, b) is True
    assert poses_close(a, c) is False
    assert joint_cfgs_close({"j1": 0.5, "j2": -0.2}, {"j1": 0.5, "j2": -0.2}) is True
    assert joint_cfgs_close({"j1": 0.5, "j2": -0.2}, {"j1": 0.501, "j2": -0.2}) is False


def test_update_session_scene_batches_atomically_and_skips_unchanged():
    atomic_entries = 0
    urdf_updates: list[dict[str, float]] = []

    @contextlib.contextmanager
    def _atomic():
        nonlocal atomic_entries
        atomic_entries += 1
        yield

    viz = object.__new__(ROS2ViserVisualizer)
    viz.config = SimpleNamespace(render_delay_sec=0.03)
    viz._selected_viz_frame = "world"
    viz.server = SimpleNamespace(atomic=_atomic)
    viz.ros2_interface = None
    viz._set_session_stale_hidden = lambda s, h: None

    tf_msg = SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=5, nanosec=0)),
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=1.0, y=0.5, z=0.0),
            rotation=SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0),
        ),
    )
    interface = SimpleNamespace(
        is_connected=True,
        robot_node=object(),
        config=SimpleNamespace(joint_states_topic="/joint_states", namespace=""),
        tf_buffer=SimpleNamespace(lookup_transform=lambda t, s, tm: tf_msg),
        get_latest_joint_state_stamp_ns=lambda: 5_000_000_000,
        get_joint_state=lambda: {"names": ["j1"], "positions": [0.4]},
        sample_joint_positions=lambda q_ns, joint_names=None: {"j1": 0.4},
    )
    session = SimpleNamespace(
        robot_description_topic="/robot_description",
        urdf_root_link="base_footprint",
        urdf_actuated_joint_names=["j1"],
        robot_base_frame=SimpleNamespace(position=(0.0, 0.0, 0.0), wxyz=(1.0, 0.0, 0.0, 0.0)),
        urdf_vis=SimpleNamespace(update_cfg=lambda cfg: urdf_updates.append(dict(cfg))),
        interface=interface,
        base_tf_ok=True,
        joint_state_ok=True,
        last_data_ts=0.0,
        stale_hidden=False,
        render_sync=RenderClockSync(render_delay_sec=0.0),
        last_base_pose=None,
        last_joint_cfg=None,
        last_render_stamp_ns=None,
        clock_mismatch_warned=False,
    )

    viz._update_session_scene(session, wall_now=1.0)
    assert atomic_entries == 1
    assert len(urdf_updates) == 1
    assert session.robot_base_frame.position == (1.0, 0.5, 0.0)
    assert session.last_render_stamp_ns == 5_000_000_000

    # Second tick with identical state skips atomic write & FK update completely.
    viz._update_session_scene(session, wall_now=1.016)
    assert atomic_entries == 1
    assert len(urdf_updates) == 1


def _origin_matrix(rpy: tuple[float, float, float], xyz: tuple[float, float, float]) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = vtf.SO3.from_rpy_radians(*rpy).as_matrix()
    mat[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return mat


def _joint_stub(
    name: str,
    jtype: str,
    *,
    origin=None,
    axis=None,
    mimic=None,
):
    return SimpleNamespace(name=name, type=jtype, origin=origin, axis=axis, mimic=mimic)


def test_fast_urdf_updater_matches_urdf_kinematics_and_dedups_per_joint():
    r_origin = _origin_matrix((0.3, -0.2, 0.5), (0.1, -0.2, 0.3))
    c_origin = _origin_matrix((0.0, 0.7, -0.4), (0.0, 0.0, 0.2))
    p_origin = _origin_matrix((-0.4, 0.1, 0.9), (0.2, 0.3, -0.1))
    m_origin = _origin_matrix((0.2, 0.4, -0.6), (-0.05, 0.15, 0.25))

    joints = [
        _joint_stub("fixed_base", "fixed", origin=r_origin),
        _joint_stub("arm_rev", "revolute", origin=r_origin, axis=[0.0, 1.0, 1.0]),
        _joint_stub("wheel_cont", "continuous", origin=c_origin, axis=[0.0, 0.0, 1.0]),
        _joint_stub("finger_pris", "prismatic", origin=p_origin, axis=[1.0, 2.0, 0.0]),
        _joint_stub(
            "finger_mimic",
            "prismatic",
            origin=m_origin,
            axis=[0.0, 0.0, -1.0],
            mimic=SimpleNamespace(joint="finger_pris", multiplier=-0.5, offset=0.02),
        ),
    ]
    # Duplicate list simulating visual + collision joint frames in ViserUrdf.
    joint_map_values = joints + joints
    frames = [SimpleNamespace(wxyz=(1.0, 0.0, 0.0, 0.0), position=(0.0, 0.0, 0.0)) for _ in joint_map_values]
    scale = 2.0
    urdf_vis = SimpleNamespace(_joint_map_values=joint_map_values, _joint_frames=frames, _scale=scale)

    updater = FastUrdfUpdater.from_viser_urdf(urdf_vis)
    assert updater is not None

    cfg1 = {"arm_rev": 0.42, "wheel_cont": -1.35, "finger_pris": 0.04}
    batch1 = updater.prepare(cfg1)
    assert len(batch1[0]) == 4  # 2 revolute/continuous * (visual + collision)
    assert len(batch1[1]) == 4  # 2 prismatic (actuated + mimic) * 2
    updater.apply(batch1)

    # Analytical reference T = origin @ delta(axis, q)
    def expected_rot(origin_m, axis_v, q):
        ax = np.asarray(axis_v, dtype=np.float64)
        ax = ax / np.linalg.norm(ax)
        rot_m = origin_m[:3, :3] @ vtf.SO3.exp(ax * q).as_matrix()
        return tuple(float(v) for v in vtf.SO3.from_matrix(rot_m).wxyz)

    def expected_pos(origin_m, axis_v, q):
        ax = np.asarray(axis_v, dtype=np.float64)
        ax = ax / np.linalg.norm(ax)
        t = origin_m[:3, 3] + origin_m[:3, :3] @ (ax * q)
        return tuple(float(v) for v in (t * scale))

    for offset in (0, len(joints)):
        # Fixed joint frame stays untouched.
        assert frames[offset + 0].wxyz == (1.0, 0.0, 0.0, 0.0)
        assert frames[offset + 0].position == (0.0, 0.0, 0.0)
        # Revolute
        dot_rev = abs(sum(a * b for a, b in zip(frames[offset + 1].wxyz, expected_rot(r_origin, [0, 1, 1], 0.42))))
        assert 1.0 - dot_rev < 1e-12
        # Continuous
        dot_cont = abs(sum(a * b for a, b in zip(frames[offset + 2].wxyz, expected_rot(c_origin, [0, 0, 1], -1.35))))
        assert 1.0 - dot_cont < 1e-12
        # Prismatic + mimic
        assert frames[offset + 3].position == pytest.approx(expected_pos(p_origin, [1, 2, 0], 0.04), abs=1e-12)
        mimic_q = 0.04 * (-0.5) + 0.02
        assert frames[offset + 4].position == pytest.approx(expected_pos(m_origin, [0, 0, -1], mimic_q), abs=1e-12)

    # Second prepare where only arm_rev moves skips continuous & prismatic handles.
    cfg2 = {"arm_rev": 0.65, "wheel_cont": -1.35, "finger_pris": 0.04}
    batch2 = updater.prepare(cfg2)
    assert len(batch2[0]) == 2  # only arm_rev visual + collision
    assert len(batch2[1]) == 0


def test_fast_urdf_updater_unsupported_types_and_cache_invalidation():
    mock_vis = SimpleNamespace(update_cfg=lambda cfg: None)
    assert FastUrdfUpdater.from_viser_urdf(mock_vis) is None

    floating_vis = SimpleNamespace(
        _joint_map_values=[_joint_stub("root", "floating")],
        _joint_frames=[SimpleNamespace(wxyz=(1, 0, 0, 0), position=(0, 0, 0))],
        _scale=1.0,
    )
    assert FastUrdfUpdater.from_viser_urdf(floating_vis) is None

    # Cache invalidates when session.urdf_vis is replaced.
    vis_a = SimpleNamespace(
        _joint_map_values=[_joint_stub("j1", "revolute")],
        _joint_frames=[SimpleNamespace(wxyz=(1, 0, 0, 0), position=(0, 0, 0))],
        _scale=1.0,
    )
    vis_b = SimpleNamespace(
        _joint_map_values=[_joint_stub("j2", "revolute")],
        _joint_frames=[SimpleNamespace(wxyz=(1, 0, 0, 0), position=(0, 0, 0))],
        _scale=1.0,
    )
    session = SimpleNamespace(urdf_vis=vis_a)
    u1 = ROS2ViserVisualizer._get_fast_urdf_updater(session)
    assert u1 is not None and u1.urdf_vis is vis_a
    assert ROS2ViserVisualizer._get_fast_urdf_updater(session) is u1
    session.urdf_vis = vis_b
    u2 = ROS2ViserVisualizer._get_fast_urdf_updater(session)
    assert u2 is not None and u2 is not u1 and u2.urdf_vis is vis_b


def test_update_session_scene_prepares_outside_atomic_and_flushes():
    events: list[str] = []
    flushes = 0
    in_atomic = False

    @contextlib.contextmanager
    def _atomic():
        nonlocal in_atomic
        in_atomic = True
        events.append("atomic_enter")
        try:
            yield
        finally:
            events.append("atomic_exit")
            in_atomic = False

    def _flush():
        nonlocal flushes
        flushes += 1
        events.append("flush")

    frame = SimpleNamespace(wxyz=(1.0, 0.0, 0.0, 0.0), position=(0.0, 0.0, 0.0))
    urdf_vis = SimpleNamespace(
        _joint_map_values=[_joint_stub("j1", "revolute", axis=[0.0, 0.0, 1.0])],
        _joint_frames=[frame],
        _scale=1.0,
        update_cfg=lambda cfg: events.append("slow_fallback"),
    )
    session = SimpleNamespace(
        robot_description_topic="/robot_description",
        urdf_root_link="base_footprint",
        urdf_actuated_joint_names=["j1"],
        robot_base_frame=SimpleNamespace(position=(0.0, 0.0, 0.0), wxyz=(1.0, 0.0, 0.0, 0.0)),
        urdf_vis=urdf_vis,
        interface=SimpleNamespace(
            is_connected=True,
            robot_node=object(),
            config=SimpleNamespace(joint_states_topic="/joint_states", namespace=""),
            get_latest_joint_state_stamp_ns=lambda: 0,
            get_joint_state=lambda: {"names": ["j1"], "positions": [0.5]},
            sample_joint_positions=lambda q_ns, joint_names=None: {"j1": 0.5},
        ),
        base_tf_ok=True,
        joint_state_ok=True,
        last_data_ts=0.0,
        stale_hidden=False,
        render_sync=RenderClockSync(render_delay_sec=0.0),
        last_base_pose=None,
        last_joint_cfg=None,
        last_render_stamp_ns=None,
        clock_mismatch_warned=False,
    )

    updater = ROS2ViserVisualizer._get_fast_urdf_updater(session)
    assert updater is not None
    orig_prepare = updater.prepare
    orig_apply = updater.apply

    def _wrapped_prepare(*args, **kwargs):
        assert in_atomic is False
        events.append("prepare")
        return orig_prepare(*args, **kwargs)

    def _wrapped_apply(*args, **kwargs):
        assert in_atomic is True
        events.append("apply")
        return orig_apply(*args, **kwargs)

    updater.prepare = _wrapped_prepare
    updater.apply = _wrapped_apply

    viz = object.__new__(ROS2ViserVisualizer)
    viz.config = SimpleNamespace(render_delay_sec=0.03)
    viz._selected_viz_frame = "base_footprint"
    viz.server = SimpleNamespace(atomic=_atomic, flush=_flush)
    viz.ros2_interface = None
    viz._set_session_stale_hidden = lambda s, h: None

    viz._update_session_scene(session, wall_now=1.0)
    assert flushes == 1
    assert events == ["prepare", "atomic_enter", "apply", "atomic_exit", "flush"]
    assert frame.wxyz[3] == pytest.approx(math.sin(0.25), abs=1e-12)

    # Unchanged second tick does not flush or enter atomic.
    events.clear()
    viz._update_session_scene(session, wall_now=1.016)
    assert flushes == 1
    assert events == []
