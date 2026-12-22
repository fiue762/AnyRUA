"""Exercise native control code with small in-memory SDK fixtures on CPU."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from freefall.sim.adapters.real_backends import RealLiberoAdapter
from freefall.sim.adapters.registry import create_adapter


@pytest.fixture
def libero_sdk(monkeypatch):
    """Provide observations and deterministic actuator feedback, with no simulator imports."""
    obs = dict(
        robot0_eef_pos=np.array([0.0, 0.0, 1.12]),
        robot0_eef_quat=np.array([0, 0, 0, 1.0]),
        robot0_joint_pos=np.zeros(7),
        robot0_gripper_qpos=np.array([0.04, -0.04]),
        soup_can_pos=np.array([0.0, 0.0, 1.0]),
        basket_pos=np.array([0.20, 0.0, 1.0]),
    )
    for camera in ["agentview", "robot0_eye_in_hand"]:
        obs[camera + "_image"] = np.zeros((48, 96, 3), dtype=np.uint8)
        obs[camera + "_depth"] = np.ones((48, 96, 1))
        obs[camera + "_segmentation_instance"] = np.ones((48, 96, 1))

    def step(action):
        obs["robot0_eef_pos"] += action[:3] * 0.1
        obs["robot0_gripper_qpos"][:] = 0.02 if action[-1] > 0 else 0.04
        return obs, 0, False, {}

    data = NS(
        get_body_xpos=lambda name: np.zeros(3),
        get_site_jacp=lambda name: np.eye(3, 7),
        get_geom_xpos=lambda name: np.array([0, 1 if "finger1" in name else -1, 0]),
        body_xpos=[obs["soup_can_pos"]],
        geom_xpos=[obs["soup_can_pos"]],
        geom_xmat=[np.eye(3)],
    )
    model = NS(
        body_name2id=lambda name: 0 if name == "soup_can_main" else -1,
        nbody=2,
        body_parentid=[0, 0],
        ngeom=1,
        geom_bodyid=[1],
        geom_size=[np.array([0.025, 0.025, 0.04])],
        geom_type=[6],
    )
    env = NS(
        sim=NS(model=model, data=data),
        robots=[NS(_ref_joint_vel_indexes=list(range(7)))],
        step=step,
        reset=lambda: obs,
        check_success=Mock(return_value=False),
        seed=Mock(),
        close=Mock(),
    )
    camera_utils = NS(
        get_real_depth_map=lambda sim, depth: depth,
        get_camera_intrinsic_matrix=lambda *args: np.array([[160.0, 0, 48], [0, 160.0, 24], [0, 0, 1.0]]),
        get_camera_extrinsic_matrix=lambda *args: np.eye(4),
    )
    suite = NS(
        get_task=lambda i: NS(language="Put the can in the basket"), get_task_bddl_file_path=lambda i: "task.bddl"
    )
    benchmark = NS(get_benchmark_dict=lambda: {"libero_object": lambda: suite})
    monkeypatch.setitem(sys.modules, "libero.libero", NS(benchmark=benchmark))
    monkeypatch.setitem(sys.modules, "libero.libero.envs", NS(OffScreenRenderEnv=lambda **kwargs: env))
    monkeypatch.setitem(sys.modules, "robosuite.utils", NS(camera_utils=camera_utils))
    monkeypatch.setenv("MUJOCO_GL", "egl")
    return env


@pytest.fixture
def arm(libero_sdk):
    adapter = create_adapter("libero", "libero_object:0", allow_subprocess=False)
    assert isinstance(adapter, RealLiberoAdapter)
    try:
        yield adapter
    finally:
        adapter.close()
        libero_sdk.close.assert_called_once()


def test_native_reset_and_task_verdict(arm, libero_sdk):
    state = arm.reset(seed=42)
    libero_sdk.seed.assert_called_once_with(42)
    assert state.task_description == "Put the can in the basket"
    assert state.available_arms == ["right"]
    assert state.arms["right"].eef_quat_wxyz == (1, 0, 0, 0)
    assert state.objects == []
    assert state.meta["control_source"] == "rgbd"
    assert not state.success
    libero_sdk.check_success.return_value = True
    assert arm.get_state().success
    with pytest.raises(ValueError, match="new adapter"):
        arm.reset(task_name="libero_object:1")
    with pytest.raises(ValueError, match="Unknown arm"):
        arm.set_active_arm("left")


def test_native_srl_and_control_gates(arm):
    arm.execute_srl("scale fine; steer off")
    with pytest.raises(ValueError):
        arm.set_show_segmentation(True)
    frame = arm.get_frames(include_arrays=False)["head"]
    assert frame.depth is None and frame.segmentation is None and not frame.rgb.any()
    assert not arm.click_steer("head", 48, 24).ok
    assert not arm.double_pick("head", 48, 24)["ok"]
    arm.execute_srl("steer on")
    arm.set_dry_run(True)
    assert arm.click_steer("head", 48, 24).dry_run
    assert arm.double_pick("head", 48, 24)["dry_run"]
    arm.set_dry_run(False)
    arm.set_armed(False)
    assert arm.drag_pick_place("head", 48, 24, 80, 24)["dry_run"]
    assert arm.execute_macro("close")["dry_run"]
    assert arm.step_index == 0
    arm.set_armed(True)
    assert arm.polar_step("reach_lateral", 0, 2)["ok"]
    assert 0 < arm.get_state().arms["right"].eef_pos[0] <= 0.02
    assert arm.polar_step("elevation_yaw", 0, 1)["ok"]
    with pytest.raises(ValueError, match="Unknown pad"):
        arm.polar_step("unknown", 0, 0)
    with pytest.raises(ValueError, match="Nonfinite"):
        arm.polar_step("reach_lateral", np.nan, 0)


@pytest.mark.parametrize(
    "script",
    [
        "pick 48 24; drag head 48 24 -> 80 24; release",
        "pick 48 24; click head 80 24; release",
        "double 48 24; release",
        "click 48 24; grasp_lift; release; home",
    ],
)
def test_native_pick_and_release(arm, script):
    result = arm.execute_srl(script)
    assert result["ok"]
    assert arm.step_index > 30
    assert arm.get_state().arms["right"].gripper_open == 1
    assert arm._last_visual_gesture["seq"] > 0
    assert not arm.get_state().success  # Only the simulator can declare success.


def test_native_commands_ignore_hidden_poses_and_geometry(arm, libero_sdk):
    def trace():
        arm.set_realtime_stream(True)
        arm.drag_pick_place("head", 48, 24, 80, 24)
        return [op["target"].tolist() for op in arm._libero_queue if op["kind"] == "move"]

    first = trace()
    arm.set_realtime_stream(False)
    arm.obs["robot0_eef_pos"][:] = [0, 0, 1.12]
    arm.obs["soup_can_pos"][:] = [0.01, 0.02, 0.97]
    arm.obs["basket_pos"][:] = [0.18, 0.02, 1.02]
    libero_sdk.sim.model = None
    assert trace() == first
    arm.set_realtime_stream(False)
    arm.obs["robot0_eef_pos"][:] = [0, 0, 1.12]
    arm.obs["agentview_depth"][:] = 0.8
    assert trace() != first


def test_missing_depth_does_not_start_grasp(arm):
    arm.obs["agentview_depth"][:] = 0
    for action, args in [
        (arm.click_steer, (48, 24)),
        (arm.double_pick, (48, 24)),
        (arm.drag_pick_place, (48, 24, 80, 24)),
    ]:
        with pytest.raises(ValueError, match="depth"):
            action("head", *args)
    assert arm.step_index == 0
    assert not arm.rtc_status()["queue_depth"]


def test_native_stream_stop_and_replacement(arm):
    arm.set_realtime_stream(True)
    arm.execute_srl("pick 48 24; drag head 48 24 -> 80 24; release; home")
    for _ in range(800):
        if not arm.step_rtc_tick():
            break
    status = arm.rtc_status()
    assert status["queue_depth"] == 0 and status["current_tick"] > 30
    assert arm.get_state().arms["right"].gripper_open == 1
    arm.execute_macro("close")
    arm.delta_move(dx_m=0.15)
    assert arm._libero_queue[0]["remaining"] == 3
    arm.set_e_hold(True)
    assert arm.rtc_status()["queue_depth"] == 0
    assert not arm.execute_macro("open")["ok"]
    assert not arm.drag_pick_place("head", 48, 24, 80, 24)["ok"]
    arm.set_e_hold(False)
    with pytest.raises(ValueError, match="Unknown macro"):
        arm.execute_macro("unknown")
    arm.set_realtime_stream(False)
    assert not arm.step_rtc_tick()


def test_mcp_observes_completed_native_actions(libero_sdk):
    import asyncio
    import base64
    import json
    from freefall.sim.mcp_tools import build_sim_mcp

    server = build_sim_mcp("libero", task="libero_object:0")

    async def invoke(name, **args):
        text, image = await server.call_tool(name, args)
        assert image.mimeType == "image/jpeg"
        assert base64.b64decode(image.data).startswith(b"\xff\xd8")
        return json.loads(text.text)

    async def run():
        libero_sdk.check_success.side_effect = AssertionError("MCP queried the evaluator")
        initial = await invoke("sim_observe")
        assert initial["state"]["step_index"] == 0
        assert initial["state"]["objects"] == []
        assert "success" not in initial["state"]
        assert "meta" not in initial["state"]
        assert "link_positions" not in initial["state"]["arms"]["right"]
        libero_sdk.check_success.return_value = True
        assert await invoke("sim_observe") == initial
        clicked = await invoke("sim_click_steer", camera="head", u=48, v=24)
        assert clicked["state"]["step_index"] > 1
        assert clicked["result"]["ok"]
        moved = await invoke("sim_polar_step", pad="reach_lateral", x_norm=0.5, y_norm=0)
        assert moved["state"]["step_index"] > clicked["state"]["step_index"]
        closed = await invoke("sim_action", action="toggle_grip")
        assert closed["state"]["arms"]["right"]["gripper_open"] == 0.5
        opened = await invoke("sim_srl", command="open")
        assert opened["state"]["arms"]["right"]["gripper_open"] == 1
        libero_sdk.check_success.side_effect = None  # Reset starts a new evaluation episode.
        assert (await invoke("sim_reset", seed=7))["state"]["step_index"] == 0
        switched = await invoke("sim_switch_benchmark", benchmark="libero", task="libero_object:0")
        assert switched["state"]["task_description"] == initial["state"]["task_description"]
        assert "backend" not in switched["state"] and "benchmark" not in switched["state"]
        libero_sdk.close.assert_called_once()
        assert (await invoke("sim_srl", command="up 5"))["state"]["step_index"] > 1

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["dry_run", "disarmed"])
def test_robodojo_preview_cannot_change_held_object(mode):
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    adapter = RealRoboDojoAdapter.__new__(RealRoboDojoAdapter)
    adapter.set_click_to_steer(True)
    adapter.set_e_hold(False)
    adapter.set_dry_run(mode == "dry_run")
    adapter.set_armed(mode != "disarmed")
    adapter.target_world_pos = {}
    assert adapter.double_pick("head", 200, 100)["dry_run"]
    assert adapter.drag_pick_place("head", 200, 100, 300, 200)["dry_run"]
    assert adapter.target_world_pos == {}


@pytest.mark.parametrize("provider", ["zhipu:glm-4.6v", "openai-compatible:vision"])
def test_named_task_uses_only_image_pixels(arm, libero_sdk, monkeypatch, provider):
    """Run the actual prompt, JPEG, parser and native gesture path with an offline HTTP double."""
    import asyncio
    import base64
    import io
    import json

    import httpx
    from PIL import Image
    from freefall.providers import _http
    from freefall.sim.cockpit_server import CockpitController
    from freefall.sim.skydive_bridge import run_sim_autopilot
    from freefall.sim import skydive_bridge
    from freefall.providers.openai_compatible import OpenAICompatibleProvider
    from freefall.providers.zhipu import ZhipuProvider

    # Deliberately decoy object poses and a positive verdict before any action.
    # Neither may override the visible target or decide what the model does.
    arm.obs["invisible_bait_pos"] = np.array([0.0, 0.0, 1.0])
    libero_sdk.check_success.return_value = True
    controller = CockpitController(arm, realtime=False)
    is_grid = provider.startswith("zhipu")
    model = (ZhipuProvider if is_grid else OpenAICompatibleProvider)(
        provider.split(":")[1], "test", "https://api.invalid/v1"
    )
    monkeypatch.setattr(skydive_bridge, "get_provider", lambda *args: model)
    task = "抓起红色方块，放在蓝色方块上"
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        messages = payload["messages"]
        body = messages[-1]["content"]
        context = json.loads(body[-1]["text"])
        assert context["task"] == task
        assert messages[0]["role"] == "system" and "drag X1 Y1 X2 Y2" in messages[0]["content"]
        assert context["coordinate_space"] in messages[0]["content"]
        assert "invisible_bait" not in str(messages)
        assert not {"objects", "success", "phase", "object_pixels", "visible_objects"} & context.keys()
        assert body[-2]["type"] == "image_url"
        image = Image.open(io.BytesIO(base64.b64decode(body[-2]["image_url"]["url"].split(",")[1])))
        assert image.size == (1280, 720)
        rgb = np.array(image)
        # Identify colors on the received screenshot only, with no adapter or scene calls.
        x0, y0, x1, y1 = context["camera_boxes"]["HEAD CAM"]
        if is_grid:
            x0, x1, y0, y1 = x0 * 1.28, x1 * 1.28, y0 * 0.72, y1 * 0.72
        patch = rgb[round(y0) : round(y1), round(x0) : round(x1)]
        points = []
        for i in (0, 2):
            y, x = np.where((patch[:, :, i] > 190) & (patch[:, :, 2 - i] < 60) & (patch[:, :, 1] < 60))
            x, y = float(x.mean()) + round(x0), float(y.mean()) + round(y0)
            points.extend((round(x / 1.28), round(y / 0.72)) if is_grid else (round(x), round(y)))
        # Candidate locations use the provider's coordinate system. Neither
        # the target order nor the motion is chosen by the detector.
        hints = context["rgb_points"]
        for offset, channel in [(0, 0), (2, 2)]:
            px, py = points[offset : offset + 2]
            assert any(color[channel] > 190 and abs(x - px) <= 4 and abs(y - py) <= 4 for x, y, *color in hints), (
                points,
                hints,
            )
        line = "drag " + " ".join(map(str, points)) if not requests else 'done "complete"'
        requests.append(line)
        event = json.dumps({"choices": [{"delta": {"content": line + "\n"}}]})
        return httpx.Response(
            200, content=f"data: {event}\n\ndata: [DONE]\n\n", headers={"content-type": "text/event-stream"}
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            monkeypatch.setattr(_http, "client", lambda *args, **kwargs: client)
            for red, blue in [(28, 65), (62, 30)]:
                requests.clear()
                im = arm.obs["agentview_image"]
                im[:] = 0
                im[19:29, red - 4 : red + 4, 0] = 255
                im[19:29, blue - 4 : blue + 4, 2] = 255
                result = await run_sim_autopilot(controller, provider, task, max_turns=2)
                assert result.clicks == 1 and len(requests) == 2, (requests, result.summary)
                gesture = arm._last_visual_gesture
                np.testing.assert_allclose([gesture["u1"] * 96, gesture["u2"] * 96], [red, blue], atol=0.6)
                assert gesture["kind"] == "drag"

    asyncio.run(run())


def test_click_reports_measured_error_even_when_queue_empties(arm):
    from freefall.sim.cockpit_server import CockpitController
    from freefall.sim.skydive_bridge import build_sim_turn_context
    import json

    c = CockpitController(arm)
    # Block even the first tick, which is dispatched inside click_steer.
    arm._step = lambda action: None
    c.track_click(arm.click_steer("head", 48, 24).to_dict(), start_step=0)
    assert c.snapshot()["last_click_result"]["motion_pending"]
    while arm.step_rtc_tick():
        pass
    click = c.snapshot()["last_click_result"]
    assert not click["motion_pending"]
    assert click["goal_error_m"] > 0.02
    assert click["goal_error_m"] > click["ik_residual_m"]
    context = json.loads(build_sim_turn_context(arm.get_state(), c.layout, "move", click=click))
    assert context["approach_error_mm"][2] < -20


def test_worker_with_legacy_pose_access_is_rejected():
    from freefall.sim.adapters.remote_client import WorkerClientAdapter

    transport = Mock()
    transport.call.return_value = {"backend": "real-sapien", "objects": [{"name": "not-visible"}]}
    with pytest.raises(RuntimeError, match="RGB-D"):
        WorkerClientAdapter(transport)
    transport.call.assert_called_once_with("get_state", {})
    transport.close.assert_called_once()


@pytest.mark.parametrize("engine", ["robotwin", "robodojo"])
def test_dual_arm_gestures_require_only_rgbd_and_robot_state(arm, engine):
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter, RealRoboTwinAdapter

    cls = RealRoboTwinAdapter if engine == "robotwin" else RealRoboDojoAdapter
    robot = cls.__new__(cls)
    robot._armed = robot._click_to_steer = True
    robot._dry_run = robot._e_hold = False
    robot._active_arm = "right"
    robot.arm_ids = ("left", "right")
    robot.target_world_pos = {}
    robot.step_index = 0
    frame = arm.get_frames()["head"]
    robot.get_frames = lambda: {"head": frame}
    # No environment object registry, task target poses, segmentation or grasp planner.
    robot.env = NS(check_success=lambda: False)
    moves = []
    if engine == "robotwin":
        robot._initial_pose = {"left": np.array([0, 0, 1, 1, 0, 0, 0])}
        robot._endpose = lambda side: robot._initial_pose[side].copy()
        robot.env.robot = NS(get_left_arm_real_jointState=lambda: [0] * 8)
        robot._run_or_queue = lambda fn: fn()
        robot._move_arm_to = lambda side, target, *args: moves.append((side, target))
        robot._gripper = lambda *args: None
    else:
        robot._pinch_pose = lambda side: (np.array([0, 0, 1.1]), None)
        robot._arm_pair = lambda side: (NS(arm_joint_indices=[0]), NS(data=NS(joint_pos=np.zeros((1, 1)))))
        robot._enqueue_ops = lambda ops: moves.extend((o["side"], o["target"]) for o in ops if o["kind"] == "move")
    click = robot.click_steer("head", 32, 24)
    np.testing.assert_allclose(click.world_target_m, [-0.1, 0, 1.0])
    np.testing.assert_allclose(moves[0][1][:2], [-0.1, 0])
    moves.clear()
    robot.double_pick("head", 32, 24)
    assert moves and all(side == "left" for side, _ in moves)
    moves.clear()
    robot.drag_pick_place("head", 32, 24, 64, 24)
    np.testing.assert_allclose(moves[0][1][:2], [-0.1, 0])
    np.testing.assert_allclose(moves[-1][1][:2], [0.1, 0])
    assert all(side == "left" for side, _ in moves)
    for macro in ("scan", "place_bin", "bin"):
        with pytest.raises(ValueError, match="Unknown macro"):
            robot.execute_macro(macro)


def test_contact_patch_is_local_and_pointing_is_exact(arm):
    from freefall.sim.camera_math import camera_target

    frame = arm.get_frames()["head"]
    # One compact face and a separate coplanar face must remain independent.
    frame.depth[:] = 1.2
    frame.depth[20:29, 43:52] = 1.0
    frame.depth[20:29, 54:63] = 1.0
    sample, _ = camera_target(frame, 45, 24)
    np.testing.assert_allclose(arm._grasp_target(frame, 45, 24), [-1 / 160, 0, 1], atol=1e-12)
    trace = arm.get_state().meta["last_grasp"]
    np.testing.assert_allclose(trace["sampled_m"], sample)
    np.testing.assert_allclose(trace["correction_mm"], [12.5, 0, 0], atol=1e-10)
    arm.get_frames = lambda: {"head": frame}
    arm.set_dry_run(True)
    np.testing.assert_allclose(arm.click_steer("head", 45, 24).world_target_m, sample)
    # A table and a correction over 20 mm must never pull the click.
    frame.depth[:] = 1
    np.testing.assert_allclose(arm._grasp_target(frame, 45, 24), sample)
    frame.depth[:] = 1.2
    frame.depth[20:29, 44:57] = 1
    np.testing.assert_allclose(arm._grasp_target(frame, 45, 24), sample)
    frame.depth[:] = 0
    with pytest.raises(ValueError, match="depth"):
        arm._grasp_target(frame, 45, 24)


def test_robotwin_transform_rotates_tcp_offset_and_reads_encoders():
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter

    robot = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    finger = NS(get_limits=lambda: [[0, 0.05]])
    robot.env = NS(
        robot=NS(
            get_left_ee_pose=lambda: [0.1, 0.2, 0.3, 1, 0, 0, 0],
            get_left_tcp_pose=lambda: [0.22, 0.2, 0.3, 1, 0, 0, 0],
            left_entity=NS(get_active_joints=lambda: [finger], get_qpos=lambda: [0.016]),
            left_gripper=[(finger, 1, 0)],
            left_gripper_scale=[-0.01, 0.04],
        )
    )
    wrist = robot._planner_position("left", np.array([0.4, 0.1, 0.75]), np.array([0.5, -0.5, 0.5, 0.5]))
    np.testing.assert_allclose(wrist, [0.4, 0.1, 0.87])
    assert robot._opening("left") == pytest.approx(0.4)


def test_pick_feedback_preserves_payload_until_release(arm):
    import asyncio
    from freefall.commands import Command
    from freefall.sim.cockpit_server import CockpitController
    from freefall.sim.skydive_bridge import SimCommandSink

    c = CockpitController(arm, realtime=False)
    sink = SimCommandSink(c, Mock())
    arm.target_world_pos["right"] = [0.0, 0.0, 1.0]
    arm.obs["robot0_gripper_qpos"][:] = 0.02
    c.last_pick_feedback = sink._pick_feedback(arm.get_state())
    assert c.last_pick_feedback["possible_hold"]
    assert c.last_pick_feedback["height_above_click_mm"] == 120
    arm.double_pick = Mock()
    cmd = Command("double", dict(x=200, y=200), "double 200 200")
    assert not asyncio.run(sink.execute(cmd)).injected
    arm.double_pick.assert_not_called()
    assert not sink.killswitch.stopped
    assert not asyncio.run(sink.execute(cmd)).injected
    assert sink.killswitch.stopped
    assert arm.step_index == 0


def test_hover_uses_visible_clearance_without_moving_the_pointer(arm):
    from freefall.sim.camera_math import approach_clearance, camera_target

    frame = arm.get_frames()["head"]
    frame.depth[:] = 1.0
    target, _ = camera_target(frame, 48, 24)
    assert approach_clearance(frame, target) == pytest.approx(0.09)
    frame.depth[18:30, 51:58] = 1.12
    assert approach_clearance(frame, target) == pytest.approx(0.165)
    arm.get_frames = lambda: {"head": frame}
    arm.set_dry_run(True)
    result = arm.click_steer("head", 48, 24)
    np.testing.assert_allclose(result.world_target_m, target)
    np.testing.assert_allclose(np.add(result.eef_before_m, result.requested_delta_m), target + [0, 0, 0.165])
    assert not arm.rtc_status()["queue_depth"]


def test_rejected_plan_preserves_pinch_goal():
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter, _UnplannedMotion

    robot = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    robot._move_arm_to = Mock(side_effect=[_UnplannedMotion(), 0.002])
    target = np.array([-0.1, 0.15, 0.95])
    assert robot._vertical_move("left", target) == 0.002
    first, second = robot._move_arm_to.call_args_list
    np.testing.assert_allclose(first.args[1], target)
    np.testing.assert_allclose(second.args[1], target)
    assert not np.allclose(first.args[2], second.args[2])
    robot._move_arm_to = Mock(side_effect=_UnplannedMotion())
    with pytest.raises(_UnplannedMotion):
        robot._vertical_move("left", target)


def test_native_jog_tracks_requested_distance(arm):
    arm.set_realtime_stream(True)
    origin = np.array(arm.get_state().arms["right"].eef_pos)
    for x, y in ((0.0, 0.06), (-0.06, 0.0), (0.0, -0.06), (0.06, 0.0)):
        arm.delta_move(dx_m=x, dy_m=y)
        while arm.step_rtc_tick():
            pass
        current = np.array(arm.get_state().arms["right"].eef_pos)
        assert np.linalg.norm(current - origin - [x, y, 0.0]) < 0.0015
        origin = current


def test_pinch_velocity_includes_wrist_rotation():
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    jac = np.eye(6)
    tip = RealRoboDojoAdapter._tip_jacobian(jac, [0.12, 0.0, 0.0])
    np.testing.assert_allclose(tip @ [0, 0, 0, 0, 0, 1], [0, 0.12, 0, 0, 0, 1])
    np.testing.assert_allclose(tip @ [0, 0, 0, 0, 1, 0], [0, 0, -0.12, 0, 1, 0])
    np.testing.assert_equal(jac, np.eye(6))


def test_idle_physics_never_moves_disarmed_or_queued_arm():
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    robot = RealRoboDojoAdapter.__new__(RealRoboDojoAdapter)
    robot._e_hold = robot._dry_run = False
    robot._armed = True
    robot._rt_ops = []
    robot.step_index = 0
    robot.env = NS(sim_step=Mock())
    assert robot.step_idle_physics()
    assert robot.env.sim_step.call_count == 10 and robot.step_index == 1 and robot._obs_dirty
    for name, value in [("_dry_run", True), ("_armed", False), ("_e_hold", True), ("_rt_ops", [object()])]:
        old = getattr(robot, name)
        setattr(robot, name, value)
        assert not robot.step_idle_physics()
        setattr(robot, name, old)
    assert robot.env.sim_step.call_count == 10


def test_held_item_keeps_its_arm_across_the_midline(arm):
    from freefall.sim.cockpit_server import CockpitController
    from freefall.sim.skydive_bridge import SimCommandSink

    c = CockpitController(arm, realtime=False)
    sink = SimCommandSink(c, Mock())
    arm.click_steer = Mock(wraps=arm.click_steer)
    c.last_pick_feedback = {"arm": "right", "possible_hold": True}
    sink.click(100, 240)
    assert arm.click_steer.call_args.kwargs["arm"] == "right"
    c.last_pick_feedback = None
    sink.click(120, 240)
    assert "arm" not in arm.click_steer.call_args.kwargs


def test_track_requires_unique_visible_patch():
    from freefall.sim.visual_track import track_pixel

    old = np.full((180, 300, 3), 200, dtype=np.uint8)
    new = old.copy()
    tile = np.random.default_rng(31).integers(0, 255, (25, 25, 3), dtype=np.uint8)
    old[69:94, 70:95] = tile
    new[63:88, 137:162] = tile
    assert track_pixel(old, new, 82, 81) == (149, 75)
    new[63:88, 24:49] = tile
    assert track_pixel(old, new, 82, 81) is None
    assert track_pixel(old, new, 25, 32) is None
    assert track_pixel(old, new, -1, 12) is None
    assert track_pixel(old, np.zeros_like(old), 82, 81) is None
    with pytest.raises(ValueError):
        track_pixel(old, new[1:], 82, 81)


def test_only_track_rechecks_head_before_click(arm):
    from PIL import Image
    from io import BytesIO
    from freefall.sim.skydive_bridge import SimNormalizedProvider
    from freefall.sim.cockpit_server import CockpitController

    c = CockpitController(arm, realtime=False)
    p = SimNormalizedProvider(NS(name="vision", coordinate_space="norm1000"), c, "follow")
    board = np.zeros((720, 1280, 3), dtype=np.uint8)
    patch = np.random.default_rng(2).integers(0, 255, (55, 55, 3), dtype=np.uint8)
    board[188:243, 228:283] = patch
    buf = BytesIO()
    Image.fromarray(board).save(buf, format="JPEG", quality=95)
    moved = np.zeros((384, 768, 3), dtype=np.uint8)
    moved[102:157, 340:395] = patch
    c.adapter.get_frames = Mock(return_value={"head": NS(rgb=moved)})
    frames = [NS(jpeg=buf.getvalue())]
    assert p._resolve_motion("double 200 300", frames) == "double 200 300"
    assert p._resolve_motion("click 200 300", frames) == "click 200 300"
    assert p._resolve_motion("track 900 700", frames) == "wait 100"
    assert p._resolve_motion("track 200 300", []) == "wait 100"
    c.adapter.get_frames.assert_not_called()
    assert p._resolve_motion("track 200 300", frames) == "click 300 300"
    moved[:] = 0
    assert p._resolve_motion("track 200 300", frames) == "wait 100"


@pytest.mark.parametrize("stream", [False, True])
def test_micro_command_turns_about_measured_tip(arm, stream):
    from scipy.spatial.transform import Rotation
    from freefall.sim.cockpit_server import CockpitController

    c = CockpitController(arm, realtime=stream)
    original = arm.env.step

    def step(action):
        before = Rotation.from_quat(arm.obs["robot0_eef_quat"])
        arm.obs["robot0_eef_quat"] = (Rotation.from_rotvec(action[3:6] * 0.5) * before).as_quat()
        return original(action)

    arm.env.step = step
    arm.execute_srl("scale micro")
    initial = np.array(arm.get_state().arms["right"].eef_pos)
    for axis in ("yaw", "pitch", "roll"):
        for sign in ("plus", "minus"):
            c.action(f"{axis}_{sign}")
            while arm.step_rtc_tick():
                pass
            jog = arm.get_state().meta["jog"]
            assert not jog["pending"] and jog["angle_error_deg"] < 0.16 and jog["error_mm"] < 0.25
            angle = Rotation.from_quat(arm.obs["robot0_eef_quat"]).magnitude()
            assert np.degrees(angle) == pytest.approx(1.0 if sign == "plus" else 0, abs=0.16)
    arm.polar_step("reach_lateral", 0, 1)
    while arm.step_rtc_tick():
        pass
    np.testing.assert_allclose(arm.obs["robot0_eef_pos"] - initial, [0.002, 0, 0], atol=0.00025)
    assert arm.get_state().meta["jog"]["error_mm"] < 0.25
    arm.execute_macro("release")
    assert "jog" not in arm.get_state().meta


def test_jog_stalled_feedback_and_recovery(arm):
    arm.env.step = lambda action: (arm.obs, 0, False, {})
    arm.delta_move(dx_m=0.002, dyaw_deg=1)
    jog = arm.get_state().meta["jog"]
    assert jog["remaining_mm"] == [2, 0, 0] and jog["angle_error_deg"] == 1.0
    assert not jog["pending"]
    assert jog["rotation_error_xyz_deg"] == [0, 0, 1]
    from freefall.sim.skydive_bridge import build_sim_turn_context
    from freefall.sim.compositor import CockpitLayout
    import json

    data = json.loads(build_sim_turn_context(arm.get_state(), CockpitLayout(), "align"))
    assert data["last_jog"]["remaining_cm"] == [0.2, 0, 0]
    assert data["last_jog"]["rotation_error_xyz_deg"] == [0, 0, 1]
    assert "jog" not in arm.reset().meta
    with pytest.raises(ValueError, match="finite"):
        arm.delta_move(dyaw_deg=float("nan"))


def test_jog_goal_is_world_relative(arm):
    from scipy.spatial.transform import Rotation

    reference = Rotation.from_euler("x", 90, degrees=True)
    goal, turn = arm._start_jog("right", [1, 2, 3], np.roll(reference.as_quat(), 1), [0.002, 0, 0], [0, 0, 90])
    np.testing.assert_allclose(goal, [1.002, 2, 3])
    np.testing.assert_allclose(turn @ [1, 0, 0], [0, 1, 0], atol=1e-10)


def test_robodojo_jog_resolves_at_execution_with_full_rotation():
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    a = RealRoboDojoAdapter.__new__(RealRoboDojoAdapter)
    a._armed = a._realtime_stream = True
    a._e_hold = a._dry_run = False
    a.arm_ids = ("left", "right")
    a._rt_ops = [a._op("settle", "left", steps=5)]
    a.step_index = a._active_chunk_id = 0
    a.env = NS(sim_step=Mock())
    a._update_reward = Mock()
    a._step_ik_once = Mock(return_value=True)
    a._pinch_pose = Mock(return_value=(np.array([0.1, 0, 0.3]), np.array([1, 0, 0, 0])))
    a.delta_move(dx_m=0.002, dyaw_deg=1, arm="left")
    a._pinch_pose.assert_not_called()
    while a.step_rtc_tick():
        pass
    args, kwargs = a._step_ik_once.call_args
    np.testing.assert_allclose(args[1], [0.102, 0, 0.3])
    assert kwargs["rotation_goal"][1, 0] == pytest.approx(np.sin(np.deg2rad(1)))
    assert kwargs["pos_tol"] < 0.001


def test_robotwin_refines_only_near_accepted_endpoint():
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter

    a = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    pose = np.array([0, 0, 0, 1, 0, 0, 0.0])
    a._endpose = lambda side: pose
    joint = NS(global_pose=NS(p=np.array([0.0, 0.0, -0.3]), q=pose[3:]), get_limits=lambda: [[-0.01, 0.01]])
    robot = NS(left_arm_joints=[joint], get_left_arm_real_jointState=lambda: [0, 0], set_arm_joints=Mock())
    a.env = NS(robot=robot, scene=NS(step=Mock()))
    assert a._settle_arm("left", np.array([0, 0.1, 0]), pose[3:], 5)
    robot.set_arm_joints.assert_not_called()
    assert not a._settle_arm("left", np.array([0, 0.003, 0]), pose[3:], 5)
    assert a.env.scene.step.call_count == 5
    assert -0.01 <= robot.set_arm_joints.call_args.args[0][0] < 0
    assert robot.set_arm_joints.call_args.args[1][0] == 0


def _moving_patch(arm):
    rgb = arm.obs["agentview_image"][::-1]
    texture = np.random.default_rng(257).integers(0, 256, (19, 19, 3), dtype=np.uint8)

    def place(x):
        rgb[:] = 0
        rgb[15:34, x - 9 : x + 10] = texture

    place(48)
    return place


@pytest.mark.parametrize("track", [False, True])
def test_tracking_approach_changes_only_opt_in_click(arm, track):
    from freefall.sim.cockpit_server import CockpitController

    c = CockpitController(arm)
    place = _moving_patch(arm)

    # A slow actuator lets the target move after the first control step.
    def step(action):
        arm.obs["robot0_eef_pos"] += action[:3] * 0.035
        return arm.obs, 0, False, {}

    arm.env.step = step
    result = arm.click_steer("head", 48, 24, track=track)
    c.track_click(result.to_dict(), 0)
    place(51)
    while arm.step_rtc_tick():
        pass
    snapshot = c.snapshot()
    click = snapshot["last_click_result"]
    assert click["goal_error_m"] < 0.001
    expected = 3 / 160 if track else 0
    assert click["world_target_m"][0] == pytest.approx(expected)
    assert click["requested_delta_m"][0] == pytest.approx(expected)
    assert abs(arm.obs["robot0_eef_pos"][0] - expected) < 0.001
    if track:
        assert click["tracking"]["updates"] == 1
    else:
        assert "tracking" not in click


@pytest.mark.parametrize("why", ["occlusion", "depth", "jump", "camera", "invalid"])
def test_tracking_loses_uncertain_feature_without_retargeting(arm, why):
    from freefall.sim.visual_track import TrackedApproach

    place = _moving_patch(arm)
    frame = arm.get_frames()["head"]
    tracker = TrackedApproach(frame, 48, 24, np.array([0.0, 0.0, 1.0]), "right")
    place(58 if why == "jump" else 51)
    current = arm.get_frames()["head"]
    if why == "occlusion":
        current.rgb[:] = 0
    if why == "depth":
        current.depth[:] = 0.9
    if why == "invalid":
        current.depth[:] = np.nan
    if why == "camera":
        current.calibration.intrinsics[0, 0] += 10
    assert tracker.update(current) is None
    assert tracker.lost and not tracker.updates
    np.testing.assert_equal(tracker.point, tracker.origin)


@pytest.mark.parametrize("space", ["pixels", "norm1000"])
def test_sky_track_intent_expires_after_its_click(arm, space):
    import asyncio
    from freefall.commands import LineParser
    from freefall.sim.cockpit_server import CockpitController
    from freefall.sim.skydive_bridge import SimCommandSink, SimFrameSource, SimNormalizedProvider

    c = CockpitController(arm)
    _moving_patch(arm)
    source = SimFrameSource(c)
    sink = SimCommandSink(c, source)

    class Provider:
        name = "vision"
        coordinate_space = space

        async def stream(self, messages, **kwargs):
            yield "track 312 386" if space == "norm1000" else "track 400 278"

    provider = SimNormalizedProvider(Provider(), c, "follow")

    async def run():
        current = source.newest()
        lines = [line async for line in provider.stream([], images=[current])]
        [cmd] = LineParser(width=1280, height=720, space=space).feed("".join(lines))
        assert cmd.verb == "click"
        await sink.execute(cmd, current)
        assert arm.get_state().meta["tracking"]["checks"] > 0
        await sink.execute(cmd, current)
        assert "tracking" not in arm.get_state().meta

    asyncio.run(run())


@pytest.mark.parametrize(
    "grip,angle,distance,allow", [(1, 0, 0.06, True), (0.5, 0, 0.06, False), (1, 1, 0.06, False), (1, 0, 0.002, False)]
)
def test_relax_tilt_only_for_large_unloaded_jogs(grip, angle, distance, allow):
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter, _UnplannedMotion

    a = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    a._armed = True
    a._dry_run = a._e_hold = False
    a._run_or_queue = lambda fn: fn()
    a._opening = lambda side: grip
    a.arm_ids = ("left", "right")
    a._endpose = lambda side: np.array([0, 0, 0.9, 0.5, -0.5, 0.5, 0.5])
    a.env = NS(robot=NS(right_arm_joints=[NS(global_pose=NS(p=np.array([0.3, -0.45, 1.0])))]))
    a._move_arm_to = Mock(side_effect=[_UnplannedMotion(), 0.0])
    if allow:
        a.delta_move(dx_m=distance, dyaw_deg=angle, arm="right")
        initial, retry = a._move_arm_to.call_args_list
        np.testing.assert_allclose(initial.args[1], retry.args[1])
        assert not np.allclose(initial.args[2], retry.args[2])
    else:
        with pytest.raises(_UnplannedMotion):
            a.delta_move(dx_m=distance, dyaw_deg=angle, arm="right")
        assert a._move_arm_to.call_count == 1


def test_track_preserves_fractional_ray_and_detects_reused_calibration(arm):
    from freefall.sim.visual_track import TrackedApproach
    from freefall.sim.camera_math import camera_target

    place = _moving_patch(arm)
    frame = arm.get_frames()["head"]
    point, _ = camera_target(frame, 48.4, 23.7)
    tracker = TrackedApproach(frame, 48.4, 23.7, point, "right")
    place(51)
    current = arm.get_frames()["head"]
    np.testing.assert_allclose(tracker.update(current) - point, [3 / 160, 0, 0], atol=1e-8)
    frame.calibration.intrinsics[0, 0] += 10
    assert tracker.update(frame) is None and tracker.lost
    assert tracker.update(current) is None and tracker.checks == 2


def test_bad_jog_cannot_interrupt_inflight_motion(arm):
    arm.set_realtime_stream(True)
    arm.delta_move(dx_m=0.04)
    previous = arm.rtc_status()
    assert previous["queue_depth"] > 0
    with pytest.raises(ValueError, match="finite"):
        arm.delta_move(droll_deg=np.nan)
    assert arm.rtc_status() == previous


def test_micro_lateral_srl_keeps_arm_and_direction():
    from freefall.sim.dsl import parse_srl

    moves = parse_srl("r left 0.2; left right 0.2; right 0.2; left open", default_arm="left").steps
    assert [(m.arm, m.dy_m) for m in moves[:3]] == [("right", 0.002), ("left", -0.002), ("left", -0.002)]
    assert moves[-1].arm == "left" and moves[-1].macro == "open"


@pytest.mark.parametrize("radius,opening,tilted", [(0.25, 1, False), (0.48, 1, True), (0.48, 0.4, False)])
def test_robotwin_hover_reserves_reach_before_jog(radius, opening, tilted):
    from scipy.spatial.transform import Rotation
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter, _UnplannedMotion

    a = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    points = [(0, 0, 0), (0, 0, 0), (0, 0.25, 0), (0, 0.25, 0.25), (0, 0.25, 0.25), (0, 0.25, 0.25)]
    joints = [NS(global_pose=NS(p=p)) for p in points]
    a.env = NS(robot=NS(left_arm_joints=joints))
    a._opening = lambda side: opening
    a._endpose = lambda side: np.array([0, 0.25, 0.05, 1, 0, 0, 0])
    a._move_arm_to = Mock(return_value=0)
    a._vertical_move = Mock(return_value=0)
    target = np.array([0, radius, -0.05])
    a._hover_move("left", target)
    if not tilted:
        a._move_arm_to.assert_not_called()
        a._vertical_move.assert_called_once_with("left", target)
        return
    a._vertical_move.assert_not_called()
    _, goal, quat = a._move_arm_to.call_args.args
    np.testing.assert_array_equal(goal, target)
    axis = Rotation.from_quat(np.roll(quat, -1)).as_matrix()[:, 0]
    assert np.linalg.norm(goal - 0.2 * axis) <= 0.44
    assert axis[2] <= -np.cos(0.48)
    a._move_arm_to.side_effect = _UnplannedMotion()
    a._hover_move("left", target)
    a._vertical_move.assert_called_once_with("left", target)


def test_streamed_libero_reversal_keeps_clock_and_limits_drive(arm):
    arm.set_realtime_stream(True)
    applied = []

    def step(action):
        applied.append(action.copy())
        arm.obs["robot0_eef_pos"] += action[:3] * 0.012
        return arm.obs, 0, False, {}

    arm.env.step = step
    arm.delta_move(dx_m=0.06)
    for _ in range(4):
        arm.step_rtc_tick()
    tick = arm.step_index
    arm.delta_move(dx_m=-0.06)
    assert arm.step_index == tick
    assert arm.rtc_status()["fixed_prefix"] == 0
    assert len(arm._libero_queue) == 1
    assert applied[-1][0] > 0
    for _ in range(8):
        arm.step_rtc_tick()
    assert applied[-1][0] < 0
    assert np.abs(np.diff([0] + [row[0] for row in applied])).max() <= 0.140001
    arm.set_e_hold(True)
    assert not arm.rtc_status()["queue_depth"]
    np.testing.assert_array_equal(arm._last_drive, np.zeros(3))


def test_one_rpc_per_worker_tick_and_only_latest_display(arm):
    import asyncio
    from freefall.sim.cockpit_server import CockpitController
    from freefall.sim.adapters.remote_client import WorkerClientAdapter
    from freefall.sim.adapters.worker import dispatch

    calls = []

    class Transport:
        def call(self, method, params):
            calls.append(method)
            return dispatch(arm, dict(method=method, params=params))["result"]

    client = WorkerClientAdapter(Transport())
    c = CockpitController(client)
    queue = asyncio.Queue(maxsize=1)
    c.subscribers.add(queue)
    assert client.bundled_stream
    client.delta_move(dy_m=0.12)
    calls.clear()
    assert c.advance() and c.advance()
    assert calls == ["stream_tick", "stream_tick"]
    assert c.perf_snapshot()["replaced_packets"] == 1
    packet = queue.get_nowait()
    assert packet["state"]["step_index"] == arm.step_index
    assert packet["rtc"]["current_tick"] == arm.step_index
    assert c._latest_jpegs["head"].startswith(b"\xff\xd8")
    client.set_e_hold(True)
    assert not c.advance(final=True)
    assert not queue.get_nowait()["rtc"]["queue_depth"]
    assert not c.advance() and queue.empty()


@pytest.fixture
def native_rpc(arm):
    from freefall.sim.adapters.remote_client import WorkerClientAdapter
    from freefall.sim.adapters.worker import dispatch
    from freefall.sim.cockpit_server import CockpitController

    def rpc(method, params):
        response = dispatch(arm, dict(method=method, params=params))
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]

    transport = NS(call=Mock(side_effect=rpc))
    controller = CockpitController(WorkerClientAdapter(transport))
    transport.call.reset_mock()
    return controller, transport.call


def test_command_and_first_feedback_share_one_rpc(arm, native_rpc):
    import asyncio

    c, call = native_rpc
    queue = asyncio.Queue(maxsize=1)
    c.subscribers.add(queue)
    result, sample = c.motion("click_steer", dict(camera="head", u=45, v=24))
    payload = c._publish(sample, response=True)
    call.assert_called_once()
    assert call.call_args.args[0] == "command_sample"
    assert result["start_step"] == 0 and result["steps_executed"] == 1
    assert payload["state"]["step_index"] == queue.get_nowait()["rtc"]["current_tick"] == arm.step_index == 1
    assert c._latest_jpegs["head"].startswith(b"\xff\xd8")
    assert result["goal_error_m"] > 0 and result["motion_pending"]
    c.subscribers.clear()
    call.reset_mock()
    _, sample = c.motion("polar_step", dict(pad="reach_lateral", x_norm=1, y_norm=0))
    assert "images" not in sample
    assert c._publish(sample, response=True)["last_click_result"] is None
    assert arm.step_index == 1  # Replacement targets wait for the next clock tick.
    call.assert_called_once()


def test_command_sample_rejects_other_methods_and_never_replays(native_rpc, arm):
    c, call = native_rpc
    with pytest.raises(RuntimeError, match="Unsupported"):
        c.adapter.command_sample("reset", {}, images=False)
    call.reset_mock()
    rpc = call.side_effect

    def drop_reply(method, params):
        rpc(method, params)
        raise OSError("lost reply")

    call.side_effect = drop_reply
    with pytest.raises(OSError, match="lost reply"):
        c.motion("click_steer", dict(camera="head", u=48, v=24))
    assert arm.step_index == 1
    call.assert_called_once()


def test_legacy_worker_uses_original_motion_path(native_rpc, arm):
    c, call = native_rpc
    c.adapter.bundled_commands = c.adapter.robot_state_rpc = False
    result, sample = c.motion("click_steer", dict(camera="head", u=48, v=24))
    assert sample is None and result["start_step"] == 0
    assert [item.args[0] for item in call.call_args_list] == ["get_state", "click_steer", "get_state"]
    assert arm.step_index == 1


def test_worker_render_does_not_block_event_loop(native_rpc):
    import asyncio
    import threading

    c, call = native_rpc
    started, release = threading.Event(), threading.Event()
    rpc = call.side_effect

    def gate(method, params):
        started.set()
        assert release.wait(3)
        return rpc(method, params)

    async def exercise():
        c.subscribers.add(asyncio.Queue(maxsize=1))
        c.adapter.delta_move(dx_m=0.06)
        call.side_effect = gate
        async with c.lock:
            task = asyncio.create_task(c.advance_async())
            try:
                assert await asyncio.to_thread(started.wait, 2)
                assert not task.done()
            finally:
                release.set()
            assert await task

    asyncio.run(exercise())


def test_agent_maps_presented_frame_without_fetching_another_image(native_rpc):
    import asyncio
    from freefall.commands import Command
    from freefall.sim.skydive_bridge import SimCommandSink, SimFrameSource

    c, call = native_rpc
    source = SimFrameSource(c)
    sink = SimCommandSink(c, source)
    c.adapter.set_dry_run(True)
    call.reset_mock()
    asyncio.run(sink.execute(Command("click", dict(x=400, y=278), "click 400 278"), source.newest()))
    assert call.call_args_list[0].args[0] == "command_sample"
    args = call.call_args_list[0].args[1]["arguments"]
    assert (args["u"], args["v"]) == (48, 24)
    # The only full frame fetch is the fresh observation after the gesture.
    assert sum(item.args[0] == "get_frames" for item in call.call_args_list) == 1


def test_libero_last_step_uses_observed_endpoint(arm):
    arm.set_realtime_stream(True)

    def step(action):
        arm.obs["robot0_eef_pos"][0] += 0.002
        return arm.obs, 0, False, {}

    arm.env.step = step
    arm.delta_move(dx_m=0.002)
    assert arm.step_index == 1 and not arm.rtc_status()["queue_depth"]
    assert arm.get_state().meta["jog"]["error_mm"] == pytest.approx(0.0)
    assert not arm.step_rtc_tick()


def test_robodojo_manual_drive_damps_only_within_one_open_gripper_motion():
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    a = RealRoboDojoAdapter.__new__(RealRoboDojoAdapter)
    a._interactive = a._realtime_stream = True
    arm = NS(gripper_open=1.0)
    a.get_robot_state = Mock(return_value=NS(arms={"left": arm}))
    op = a._op("jog", "left", steps=48)
    feedback = a._manual_feedback(op)
    error = np.array([0.01, -0.01, 0])
    np.testing.assert_allclose(a._tip_drive(error, feedback), error * 1.35)
    error *= 0.5
    np.testing.assert_allclose(a._tip_drive(error, a._manual_feedback(op)), error * 0.70)
    a.get_robot_state.assert_called_once()
    click = dict(a._op("move", "left"), manual=True)
    np.testing.assert_allclose(a._tip_drive(error, a._manual_feedback(click)), error * 1.35)
    assert a._manual_feedback(dict(click, tracker=object())) is None
    assert a._manual_feedback(a._op("move", "left")) is None
    arm.gripper_open = 0.5
    assert a._manual_feedback(a._op("jog", "left", steps=48)) is None
    np.testing.assert_allclose(a._tip_drive(error, None), error * 1.25)
    a._interactive = False
    assert a._manual_feedback(op) is None
    a._interactive, a._realtime_stream = True, False
    assert a._manual_feedback(op) is None


def test_robodojo_braking_is_directional_and_bounded_around_zero():
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    drive = RealRoboDojoAdapter._tip_drive
    tip = np.array([0.009, 0, 0])
    for x in [-0.010, 0.003, 0.006, 0.015]:
        prev = tip + [x, 0.007, 0]
        original = drive(tip, {"previous": prev})
        result = drive(tip, {"previous": prev, "brake": True})
        np.testing.assert_allclose(original - result, [1.1 * max(0, x - 0.006), 0, 0], atol=1e-12)
    assert np.isfinite(drive(np.zeros(3), {"previous": tip, "brake": True})).all()


@pytest.mark.parametrize(
    "distance,brake,remaining,calls",
    [(0.002, True, 16, 6), (0.002, True, 4, 4), (0.004, True, 16, 3), (0.002, False, 16, 3), (0.0002, True, 16, 3)],
)
def test_robodojo_last_corrections_bounded_by_goal_and_budget(distance, brake, remaining, calls):
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    a = RealRoboDojoAdapter.__new__(RealRoboDojoAdapter)
    a._armed = True
    a._e_hold = a._dry_run = False
    a.step_index = 0
    a._step_ik_once = Mock(return_value=False)
    a._update_reward = Mock()
    a._pinch_pose = Mock(return_value=(np.zeros(3), [1, 0, 0, 0]))
    a._manual_feedback = Mock(return_value={"brake": brake})
    a._fast_finish = True
    op = a._op("jog", "right", np.array([distance, 0, 0]), steps=48, tol=0.0003)
    op.update(rotation=np.eye(3), remaining=remaining)
    a._rt_ops = [op]
    assert a.step_rtc_tick()
    assert a._step_ik_once.call_count == calls and op["remaining"] == remaining - calls
    assert bool(a._rt_ops) == (distance > 0.0003 and remaining > calls)
    if calls == 6:
        assert a.step_rtc_tick()
        assert a._step_ik_once.call_count == 9
        del a._fast_finish
        del op["finishing"]
        assert a.step_rtc_tick()
        assert a._step_ik_once.call_count == 12


@pytest.mark.parametrize(
    "key,value",
    [
        ("robot0_gripper_qpos", None),
        ("robot0_gripper_qpos", [0.01, np.nan]),
        ("robot0_joint_pos", [1.0]),
        ("robot0_eef_pos", [0.0, 0.0, np.inf]),
        ("robot0_eef_quat", None),
        ("robot0_eef_quat", [0, 0, 0, 0]),
    ],
)
def test_libero_reports_missing_robot_feedback(arm, key, value):
    if value is None:
        del arm.obs[key]
    else:
        arm.obs[key] = np.array(value)
    with pytest.raises(RuntimeError, match="invalid LIBERO"):
        arm.get_state()


def test_libero_lost_feedback_cancels_motion(arm, libero_sdk):
    arm.set_realtime_stream(True)
    arm.execute_macro("close")
    assert arm.rtc_status()["queue_depth"] > 0
    before = arm.step_index
    gripper = arm.obs.pop("robot0_gripper_qpos")
    with pytest.raises(RuntimeError, match="invalid LIBERO"):
        arm.step_rtc_tick()
    assert arm.step_index == before and not arm.rtc_status()["queue_depth"]
    arm.obs["robot0_gripper_qpos"] = gripper
    assert arm.get_state().e_hold
    assert not arm.execute_macro("close")["ok"]
    assert arm.step_index == before
    arm.set_e_hold(False)
    assert arm.execute_macro("open")["ok"]
    assert arm.step_index == before + 1


def test_libero_lost_feedback_during_gripper_macro(arm, libero_sdk):
    step = libero_sdk.step

    def lose_feedback(action):
        obs, reward, done, info = step(action)
        del obs["robot0_eef_quat"]
        return obs, reward, done, info

    libero_sdk.step = Mock(side_effect=lose_feedback)
    with pytest.raises(RuntimeError, match="invalid LIBERO"):
        arm.execute_macro("close")
    assert libero_sdk.step.call_count == 1 and arm._e_hold


def test_robot_api_separates_operator_verdict_from_feedback(libero_sdk):
    from starlette.testclient import TestClient
    from freefall.sim.cockpit_server import create_cockpit_app

    a = RealLiberoAdapter("libero_object:0")
    with TestClient(create_cockpit_app(adapter=a)) as c:
        before = c.get("/api/observation").json()
        libero_sdk.check_success.return_value = True
        assert c.get("/api/state").json()["state"]["success"]
        assert c.get("/api/observation").json() == before
        assert set(before) == {"state", "rtc"}
        assert c.post("/api/observation/benchmark", json={}).status_code == 404
        assert (
            c.post(
                "/api/observation/click_steer",
                json=dict(camera="head", u=48, v=24),
                headers={"Origin": "https://other.invalid"},
            ).status_code
            == 403
        )
        for command, body in [
            ("click_steer", dict(camera="head", u=48, v=24)),
            ("polar_step", dict(pad="reach_lateral", x_norm=0.2, y_norm=0)),
            ("action", dict(action="set_scale", value="micro")),
            ("srl", dict(command="right 1")),
        ]:
            res = c.post("/api/observation/" + command, json=body)
            assert res.status_code == 200, res.text
            assert "success" not in res.text and "link_positions" not in res.text and "providers" not in res.text
            assert res.json()["results" if command == "srl" else "result"]["ok"]
        assert c.post("/api/observation/action", json=dict(action="e_hold")).json()["state"]["e_hold"]
        for action, value in [
            ("arm", True),
            ("toggle_arm", None),
            ("toggle_e_hold", None),
            ("e_hold", False),
            ("dry_run", False),
        ]:
            res = c.post("/api/observation/action", json=dict(action=action, value=value))
            assert res.status_code == 400 and a.get_state().e_hold
        assert not c.post("/api/action", json=dict(action="e_hold", value=False)).json()["state"]["e_hold"]
        del a.obs["robot0_gripper_qpos"]
        failed = c.get("/api/observation")
        assert failed.status_code == 503 and failed.json() == {"error": "Robot feedback unavailable"}


@pytest.mark.parametrize("dirty", [False, True])
def test_robotwin_always_reads_encoders_independently_of_camera_cache(dirty):
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter

    a = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    a._rt_steps, a._rt_fns = [1], [1]
    a._obs_dirty = dirty
    a.obs = {"joint_action": {"left_arm": [99] * 6}}
    read = Mock(side_effect=[[0.1] * 6 + [1], [0.2] * 6 + [0], [np.nan] * 6 + [1]])
    a.env = NS(robot=NS(get_left_arm_real_jointState=read, left_arm_joints=[None] * 6))
    assert a._arm_positions("left") == [0.1] * 6
    assert a._arm_positions("left") == [0.2] * 6
    with pytest.raises(RuntimeError, match="joint feedback"):
        a._arm_positions("left")
    assert a._e_hold and not a._rt_steps and not a._rt_fns


@pytest.mark.parametrize("closed,opened,position", [(0.0, 1.0, 0.4), (1.0, 0.0, 0.6)])
def test_gripper_encoder_rejects_invalid_reading_before_clipping(closed, opened, position):
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter, _measured_opening

    a = RealRoboDojoAdapter.__new__(RealRoboDojoAdapter)
    a._rt_ops = [1]
    assert _measured_opening(a, position, closed, opened) == pytest.approx(0.4)
    with pytest.raises(RuntimeError, match="gripper feedback"):
        _measured_opening(a, np.inf, closed, opened)
    assert a._e_hold and not a._rt_ops


def test_robot_feedback_and_bundled_motion_do_not_read_operator_data(native_rpc, libero_sdk):
    from freefall.sim.skydive_bridge import SimFrameSource
    from freefall.sim.observation import robot_packet

    c, calls = native_rpc
    libero_sdk.check_success.side_effect = AssertionError("queried evaluator")
    libero_sdk.sim.data.get_body_xpos = Mock(side_effect=AssertionError("queried diagnostic skeleton"))
    assert SimFrameSource(c).newest().jpeg
    assert "success" not in robot_packet(c.feedback())["state"]
    calls.reset_mock()
    result, sample = c.robot_motion("click_steer", dict(camera="head", u=48, v=24))
    assert result["ok"]
    packet = robot_packet(c._publish(sample, response=True, robot_view=True))
    assert packet["state"]["step_index"] == 1 and "success" not in packet["state"]
    calls.assert_called_once()
    assert calls.call_args.args[1]["robot_view"]
    assert c.adapter.stream_tick(images=False, robot_view=True)["stepped"]
    assert c.robot_motion("polar_step", dict(pad="reach_lateral", x_norm=0.2, y_norm=0))[0]["ok"]
    libero_sdk.sim.data.get_body_xpos.assert_not_called()


def test_http_robot_feedback_never_queries_verdict(libero_sdk):
    from starlette.testclient import TestClient
    from freefall.sim.cockpit_server import create_cockpit_app

    a = RealLiberoAdapter("libero_object:0")
    with TestClient(create_cockpit_app(adapter=a)) as c:
        libero_sdk.check_success.side_effect = AssertionError("queried evaluator")
        state = c.get("/api/observation").json()["state"]
        assert not {"backend", "benchmark", "task_name", "success"}.intersection(state)
        for command, params in [
            ("action", {"action": "set_scale", "value": "micro"}),
            ("click_steer", {"camera": "head", "u": 48, "v": 24}),
            ("polar_step", {"pad": "reach_lateral", "x_norm": 0.5, "y_norm": 0}),
        ]:
            reply = c.post("/api/observation/" + command, json=params)
            assert reply.json()["result"]["ok"]
        libero_sdk.check_success.side_effect = None
        libero_sdk.check_success.return_value = True
        assert c.get("/api/state").json()["state"]["success"]


@pytest.mark.parametrize("name", ["robotwin", "robodojo"])
def test_dual_arm_robot_state_skips_evaluation_and_skeleton(name):
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter, RealRoboTwinAdapter
    from freefall.sim.observation import robot_state

    cls = RealRoboTwinAdapter if name == "robotwin" else RealRoboDojoAdapter
    a = cls.__new__(cls)
    a.arm_ids = ("left", "right")
    a.benchmark = name
    a.task_name = "test"
    a.step_index = 0
    a._armed = a._click_to_steer = True
    a._dry_run = a._e_hold = a._show_segmentation = False
    a.last_command, a.last_delta_cm, a.target_world_pos = "reset", None, {}
    a.set_step_scale("med")
    a._active_arm = "right"
    a.rtc_status = lambda: {"hz": 20}
    a._measured_links = Mock(side_effect=AssertionError("queried diagnostic skeleton"))
    if name == "robotwin":
        a.env = NS(check_success=Mock(side_effect=AssertionError("queried evaluator")))
        a._endpose = lambda side: np.array([0, 0, 1, 1, 0, 0, 0])
        a._arm_positions = lambda side: [0.1]
        a._opening = lambda side: 0.5
    else:
        # Neither the reward nor the score is initialized in this test.
        a._cached_obs = None
        a._pinch_pose = lambda side: (np.array([0, 0, 1]), np.array([1, 0, 0, 0]))
        robot = NS(arm_joint_indices=[0], gripper_joint_indices=[1], gripper_scale=[0, 1], gripper_move={"sign": 1})
        art = NS(data=NS(joint_pos=np.array([[0.1, 0.5]])), joint_names=["joint"])
        a._arm_pair = lambda side: (robot, art)
    feedback = robot_state(a.get_robot_state())
    assert feedback["arms"]["left"]["gripper_open"] == 0.5
    assert feedback["arms"]["right"]["joint_positions"] == [0.1]
    assert not {"backend", "benchmark", "meta", "success"}.intersection(feedback)


def test_libero_horizon_stops_without_checking_task_verdict(arm, libero_sdk):
    arm.step_index = arm._horizon - arm._warmup_steps - 1
    step = libero_sdk.step = Mock(wraps=libero_sdk.step)
    libero_sdk.check_success.reset_mock()
    arm._step(np.zeros(7))
    with pytest.raises(RuntimeError, match="episode ended"):
        arm._step(np.zeros(7))
    assert step.call_count == 1 and not arm.rtc_status()["queue_depth"]
    libero_sdk.check_success.assert_not_called()


@pytest.mark.parametrize("action,step", [("up", 0.002), ("down", -0.002)])
def test_vertical_buttons_cross_worker_json_boundary(native_rpc, action, step):
    import json

    controller, rpc = native_rpc
    controller.action("set_scale", "micro")
    assert controller.action(action)["ok"]
    [arguments] = [call.args[1] for call in rpc.call_args_list if call.args[0] == "delta_move"]
    packet = json.loads(json.dumps(arguments, allow_nan=False))
    assert packet["dz_m"] == step and packet["dyaw_deg"] == 0


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_drag_preserves_grip_for_every_tick(arm, closed, stream):
    arm.set_realtime_stream(stream)
    if closed:
        arm.execute_macro("close")
        while arm.step_rtc_tick():
            pass
    arm._step = Mock(wraps=arm._step)
    arm.execute_macro = Mock(side_effect=AssertionError("unexpected gripper action"))
    arm.execute_srl("drag head 30 24 -> 80 24")
    while arm.step_rtc_tick():
        pass
    assert arm._step.call_count > 0
    assert all(c.args[0][-1] == (1 if closed else -1) for c in arm._step.call_args_list)
    assert arm._last_visual_gesture["kind"] == "drag"


def test_sky_drag_preserves_held_arm_and_feedback(arm):
    from freefall.commands import Command
    from freefall.sim.cockpit_server import CockpitController
    from freefall.sim.skydive_bridge import SimCommandSink

    c = CockpitController(arm, realtime=False)
    sink = SimCommandSink(c, Mock())
    arm.execute_macro("close")
    c.last_pick_feedback = {"possible_hold": True, "arm": "right"}
    arm.drag_move = Mock(wraps=arm.drag_move)
    arm.execute_macro = Mock(side_effect=AssertionError("drag changed grip"))
    cmd = Command("drag", dict(x1=272, y1=230, x2=656, y2=280), "drag 272 230 656 280")
    result, _, picking = sink._issue(cmd, None)
    assert result["ok"] and not picking
    assert arm.drag_move.call_args.kwargs["arm"] == "right"
    assert c.last_pick_feedback == {"possible_hold": True, "arm": "right"}


@pytest.mark.parametrize("active", ["left", "right"])
def test_drag_uses_active_arm_and_only_endpoint(active, monkeypatch):
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter, RealRoboDojoAdapter
    from freefall.sim import camera_math

    project = Mock(return_value=(np.array([0.45, 0.35, 0.09]), 0.5))
    monkeypatch.setattr(camera_math, "camera_target", project)
    for cls in (RealRoboTwinAdapter, RealRoboDojoAdapter):
        robot = object.__new__(cls)
        frame = object()
        robot._gesture_frame = Mock(return_value=frame)
        robot.get_robot_state = Mock(
            return_value=NS(
                active_arm=active,
                arms={active: NS(eef_pos=(0.2, 0.1, 0.3))},
                meta={"camera_shapes": {"head": (360, 640)}},
                e_hold=False,
                dry_run=False,
                click_to_steer=True,
                armed=True,
            )
        )
        robot.delta_move = Mock()
        robot.drag_move("head", 220, 125, 315, 288)
        project.assert_called_with(frame, 315, 288)
        robot.delta_move.assert_called_once_with(dx_m=pytest.approx(0.25), dy_m=pytest.approx(0.25), arm=active)
        robot.delta_move.reset_mock()
        robot.drag_move("head", 235, 220, 415, 100, axis="z")
        robot.delta_move.assert_called_once_with(dz_m=pytest.approx(0.1), arm=active)
        robot._gesture_frame.assert_called_once_with("head")


def test_toggle_wide_grip_is_independent_of_arm_motion(arm):
    from freefall.sim.cockpit_server import CockpitController

    c = CockpitController(arm, realtime=False)
    before = arm.get_robot_state().arms["right"].eef_pos
    c.action("toggle_grip")
    assert arm._gripper_cmd == 1
    arm.obs["robot0_gripper_qpos"][:] = [0.031, -0.031]
    assert arm.get_robot_state().arms["right"].gripper_open > 0.75
    c.action("toggle_grip")
    assert arm._gripper_cmd == -1
    np.testing.assert_allclose(before, arm.get_robot_state().arms["right"].eef_pos)


def test_z_drag_does_not_open_or_lift_on_close(arm):
    from freefall.sim.cockpit_server import CockpitController

    c = CockpitController(arm, realtime=False)
    p = np.array(arm.get_robot_state().arms["right"].eef_pos)
    c.robot_action("grasp")
    np.testing.assert_allclose(arm.get_robot_state().arms["right"].eef_pos, p)
    arm.get_frames = Mock(side_effect=AssertionError("Z drag should not render cameras"))
    arm.drag_move("head", 20, 24, 26, 8, axis="z")
    assert arm._gripper_cmd == 1
    np.testing.assert_allclose(arm.get_robot_state().arms["right"].eef_pos, p + [0, 0, 0.1], atol=0.001)
    arm.drag_move("head", 20, 8, 26, 24, axis="z")
    np.testing.assert_allclose(arm.get_robot_state().arms["right"].eef_pos, p, atol=0.001)
