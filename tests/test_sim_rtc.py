import numpy as np
from freefall.sim.rtc import RTCScheduler, ActionWaypoint
import pytest
from sim_support.sandbox_base import SandboxSimAdapter
from freefall.sim.camera_math import project_world_to_pixel


def test_prefix_blend_and_clear():
    rtc = RTCScheduler()
    old = [ActionWaypoint(np.zeros(7)) for _ in range(20)]
    rtc.submit_chunk(old)
    rtc.submit_chunk([ActionWaypoint(np.ones(7)) for _ in range(20)])
    assert all(rtc.queue[i] is old[i] for i in range(4))
    values = [w.q[0] for w in rtc.queue]
    assert np.all(np.diff(values) >= 0)
    assert max(np.diff(values)) < 0.25
    rtc.clear()
    assert not rtc.has_pending()


def test_stale_boundary():
    rtc = RTCScheduler()
    rtc.submit_chunk([ActionWaypoint(np.zeros(7))] * 30)
    for _ in range(24):
        rtc.pop_next()
    assert not rtc.submit_chunk([], request_tick=0)["accepted"]
    assert rtc.discarded_stale == 1


@pytest.mark.parametrize("benchmark", ["robodojo", "robotwin", "libero"])
def test_gestures(benchmark):
    a = SandboxSimAdapter(benchmark)
    f = a.get_frames()["head"]
    u, v, *_ = project_world_to_pixel(a.scene.objects[0].pos, f.calibration)
    a.double_pick("head", u, v)
    assert a.get_state().arms["right"].grasp_locked
    a.reset()
    f = a.get_frames()["head"]
    u, v, *_ = project_world_to_pixel(a.scene.objects[0].pos, f.calibration)
    x, y, *_ = project_world_to_pixel(a.scene.target_zone["pos"], f.calibration)
    a.drag_pick_place("head", u, v, x, y)
    assert a.success


def test_no_tts():
    from pathlib import Path

    for p in Path("src/freefall/sim/static").iterdir():
        if p.is_file():
            assert "speechSynthesis" not in p.read_text()
            assert "speak-btn" not in p.read_text()


def test_gesture_endpoints():
    from starlette.testclient import TestClient
    from freefall.sim.cockpit_server import create_cockpit_app

    with TestClient(create_cockpit_app(adapter=SandboxSimAdapter())) as client:
        for path, data in [
            ("double_pick", dict(camera="head", u=240, v=135)),
            ("drag_pick_place", dict(camera="head", u1=240, v1=135, u2=300, v2=180)),
        ]:
            assert client.post("/api/" + path, json=data).status_code == 200
        assert "rtc" in client.get("/api/state").json()


def test_real_libero_stream_ticks_once_and_hold_clears():
    import numpy as np
    from freefall.sim.adapters.real_backends import RealLiberoAdapter

    a = RealLiberoAdapter.__new__(RealLiberoAdapter)
    from freefall.sim.rtc import RTCScheduler

    a.rtc = RTCScheduler()
    a._libero_queue = []
    a._srl_queue = []
    a._active_chunk_id = 0
    a._realtime_stream = True
    a._e_hold = a._dry_run = False
    a._armed = True
    a.step_index = 0
    a.obs = dict(
        robot0_eef_pos=np.zeros(3),
        robot0_eef_quat=np.array([0, 0, 0, 1.0]),
        robot0_gripper_qpos=np.array([0.04, -0.04]),
        robot0_joint_pos=np.zeros(7),
    )
    actions = []

    def step(action):
        actions.append(action.copy())
        a.obs["robot0_eef_pos"] += action[:3] * 0.05
        a.step_index += 1

    a._step = step
    a._enqueue_toward([0.12, 0, 0.02], -1)
    assert len(a._libero_queue) == 2
    assert a.rtc_status()["queue_depth"] == 100
    assert a.step_rtc_tick()
    assert len(actions) == 1
    assert np.max(np.abs(actions[0][:3])) <= 0.45
    a.set_e_hold(True)
    assert a.rtc_status()["queue_depth"] == 0
    assert not a.step_rtc_tick()


def test_real_robotwin_stream_ten_substeps_and_hold_clears():
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter

    a = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    a._realtime_stream = True
    a._rt_steps, a._rt_fns = [], []
    a._active_chunk_id = a.step_index = 0
    a._e_hold = a._dry_run = False
    a._armed = True
    a.rtc = RTCScheduler()
    a._in_root = nullcontext
    original = Mock()
    a.env = SimpleNamespace(take_dense_action=original, robot=Mock(), scene=Mock(), get_obs=Mock(return_value={}))
    sequence = dict(
        left_arm=dict(position=np.arange(20)[:, None], velocity=np.ones((20, 1))),
        left_gripper=dict(num_step=20, result=np.zeros(20), per_step=0.1),
        right_arm=None,
        right_gripper=None,
    )
    a._run_or_queue(lambda: a.env.take_dense_action(sequence))
    assert a.env.take_dense_action is original
    original.assert_not_called()
    assert a.env.scene.step.call_count == 12
    assert len(a._rt_steps) == 8
    assert a.env.robot.set_arm_joints.call_count == 12
    assert a.env.robot.set_gripper.call_count == 12
    assert a.step_index == 1
    a._rt_fns.append(Mock())
    a.set_e_hold(True)
    assert a.rtc_status()["queue_depth"] == 0
    assert not a._rt_steps and not a._rt_fns
    assert not a.step_rtc_tick()


def test_real_robodojo_rtc_stream_and_hold_clears():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    a = RealRoboDojoAdapter.__new__(RealRoboDojoAdapter)
    a._realtime_stream = a._armed = True
    a._e_hold = a._dry_run = False
    a._rt_ops = []
    a._active_chunk_id = a.step_index = 0
    a.rtc = RTCScheduler()
    a.env = SimpleNamespace(sim_step=Mock())
    a._update_reward = Mock()
    first = a._op("settle", "right", steps=5)
    second = a._op("settle", "right")
    a._enqueue_ops([first, second])
    assert a.env.sim_step.call_count == 4
    assert first["remaining"] == 1
    assert a.step_index == 1
    assert a.step_rtc_tick()
    assert a.env.sim_step.call_count == 5
    assert a._rt_ops == [second]
    assert a.step_index == 2
    a.set_e_hold(True)
    assert not a._rt_ops
    assert a.rtc_status()["queue_depth"] == 0
    assert not a.step_rtc_tick()
    assert a.env.sim_step.call_count == 5


@pytest.mark.parametrize("streaming", [False, True])
def test_real_robotwin_action_tuple_plans_after_motion(streaming):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter

    a = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    a._realtime_stream = streaming
    a._rt_steps, a._rt_fns = [], []
    a._active_chunk_id = a.step_index = 0
    a._e_hold = a._dry_run = False
    a._armed = True
    a._in_root = nullcontext
    joint = [0]
    planned, resolved, moved = [], [], []

    def apply(position, velocity, side):
        joint[0] = int(position[0])

    def dense(sequence):
        joint[0] = int(sequence["left_arm"]["position"][-1][0])

    def move(action_tuple):
        tag, actions = action_tuple
        moved.append((tag, list(actions)))
        for act in actions:
            assert a.env.plan_success
            planned.append((act, joint[0]))
            a.env.take_dense_action(
                dict(
                    left_arm=dict(position=np.arange(joint[0] + 1, joint[0] + 13)[:, None], velocity=np.ones((12, 1))),
                    left_gripper=None,
                    right_arm=None,
                    right_gripper=None,
                )
            )
            a.env.plan_success = False
            if not streaming:
                a.env.plan_success = True

    a.env = SimpleNamespace(
        take_dense_action=dense,
        move=move,
        plan_success=True,
        robot=SimpleNamespace(set_arm_joints=apply),
        scene=Mock(),
        get_obs=lambda: {},
    )

    def resolve():
        resolved.append(joint[0])
        return "left", [1, 2, 3]

    # Resolve only after the previously submitted motion finishes.
    a._run_or_queue(lambda: a._queue_action_tuple(lambda: ("left", [0])))
    a._run_or_queue(lambda: a._queue_action_tuple(resolve))
    if streaming:
        while a.step_rtc_tick():
            pass
        assert moved == [("left", [i]) for i in range(4)]
        assert a.env.scene.step.call_count == 48
    else:
        assert moved == [("left", [0]), ("left", [1, 2, 3])]
    assert resolved == [12]
    assert planned == [(0, 0), (1, 12), (2, 24), (3, 36)]
    assert joint[0] == 48
    assert a.env.plan_success
    assert a.env.take_dense_action is dense


def test_hermite_inherits_prefix_velocity():
    from freefall.sim.rtc import cubic_hermite_segment

    samples = cubic_hermite_segment([0.0], [1.0], [0.1], [0.0], 10)
    assert samples.shape == (10, 1)
    assert samples[-1, 0] == pytest.approx(1.0)
    rtc = RTCScheduler(fixed_prefix=4)
    rtc.submit_chunk([ActionWaypoint(np.array([i * 0.1])) for i in range(20)])
    prefix = rtc.queue[:4]
    rtc.submit_chunk([ActionWaypoint(np.array([1.0])) for _ in range(20)])
    assert all(a is b for a, b in zip(prefix, rtc.queue[:4]))
    assert 0 < rtc.queue[4].q[0] - rtc.queue[3].q[0] < 0.2


@pytest.mark.parametrize("length", [1, 3, 6, 8])
def test_blended_chunk_keeps_final_target(length):
    rtc = RTCScheduler()
    rtc.submit_chunk([ActionWaypoint(q=np.zeros(2), eef_target=np.zeros(3)) for _ in range(20)])
    replacement = [ActionWaypoint(q=np.ones(2), eef_target=np.ones(3)) for _ in range(length)]
    rtc.submit_chunk(replacement)
    assert len(rtc.queue) == rtc.fixed_prefix + length
    np.testing.assert_allclose(rtc.queue[-1].q, replacement[-1].q)
    np.testing.assert_allclose(rtc.queue[-1].eef_target, replacement[-1].eef_target)


@pytest.mark.parametrize("dense,corrections", [(0, 2), (2, 2), (3, 1), (7, 1), (8, 0)])
def test_robotwin_settling_fits_native_step_budget(dense, corrections):
    from contextlib import nullcontext
    from unittest.mock import Mock
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter

    a = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    a._armed = True
    a._dry_run = a._e_hold = False
    a.step_index = 0
    a.env = Mock()
    a._in_root = nullcontext
    a._settle_arm = Mock(return_value=False)
    phase = dict(settle=("left", None, None), remaining=8)
    a._rt_steps = [dict(l_pos=None, r_pos=None, l_grip=None, r_grip=None)] * dense + [phase]
    assert a.step_rtc_tick()
    assert a.env.scene.step.call_count == dense
    assert [c.args[-1] for c in a._settle_arm.call_args_list] == list(range(8, 8 - corrections, -1))
    assert phase["remaining"] == 8 - corrections and a.step_index == 1
    a._settle_arm.return_value = True
    assert a.step_rtc_tick() and not a._rt_steps
    assert a._settle_arm.call_count == corrections + 1


@pytest.mark.parametrize("distance,angle,done", [(0.0001, 0.0, True), (0.002, 0.0, False), (0.0, 0.1, False)])
def test_robodojo_finishes_only_on_measured_pose(distance, angle, done):
    from unittest.mock import Mock
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    a = RealRoboDojoAdapter.__new__(RealRoboDojoAdapter)
    a._armed = True
    a._dry_run = a._e_hold = False
    a.step_index = 0
    a._step_ik_once = Mock(return_value=False)
    a._pinch_pose = lambda side: (np.zeros(3), [np.cos(angle / 2), np.sin(angle / 2), 0, 0])
    a._target_rotation = lambda side, target: np.eye(3)
    a._update_reward = Mock()
    a._rt_ops = [a._op("move", "left", [distance, 0, 0], tol=0.0009)]
    assert a.step_rtc_tick()
    assert a._step_ik_once.call_count == 3 and bool(a._rt_ops) != done
    assert a._update_reward.call_count == int(done)


def test_bundled_endpoint_only_completes_if_no_followup_starts(monkeypatch):
    from freefall.sim.cockpit_server import CockpitController

    controller = CockpitController(SandboxSimAdapter("robodojo"))
    published = []
    monkeypatch.setattr(controller, "_publish", published.append)
    endpoint = {"tick_ms": 2, "rtc": {"queue_depth": 0}}
    assert controller._finish_tick(True, endpoint, False, True)
    assert controller.tick_completed and published == [endpoint]
    controller._pad_next = (1, ())
    monkeypatch.setattr(controller, "_take_pad", lambda: ("reach_lateral", 0.0, 0.2))
    assert controller._finish_tick(True, endpoint, False, True)
    assert not controller.tick_completed and published[-1] is None
    controller._pad_next = None
    assert controller._finish_tick(True, None, False, True)
    assert not controller.tick_completed


def test_robotwin_substeps_report_measured_links_without_extra_physics():
    from contextlib import nullcontext
    from unittest.mock import Mock
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter

    a = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    a._armed = a._interactive = True
    a._dry_run = a._e_hold = False
    a.benchmark, a.task_name, a.arm_ids = "robotwin", "test", ("left", "right")
    a._active_chunk_id, a.step_index = 11, 4
    a.env = Mock()
    a._in_root = nullcontext
    a._rt_fns = []
    a._rt_steps = [dict(l_pos=None, r_pos=None, l_grip=None, r_grip=None)] * 15
    a._measured_links = lambda side: [[a.env.scene.step.call_count, 0, 0]]
    poses = []
    a._pose_sink = poses.append
    assert a.rtc_status()["hz"] == 40 and a.step_rtc_tick()
    assert a.env.scene.step.call_count == 12 and len(a._rt_steps) == 3
    assert a.step_rtc_tick() and not a._rt_steps
    assert [p["links"]["right"][-1][0] for p in poses] == [4, 8, 12, 15]
    assert [p["tick"] for p in poses] == [5, 5, 5, 6]
    assert all(p["chunk"] == 11 and "left" in p["links"] for p in poses)
    a._interactive = False
    assert a.rtc_status()["hz"] == 20
