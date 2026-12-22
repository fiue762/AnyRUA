from sim_support.sandbox_base import SandboxSimAdapter
import os
import threading
import numpy as np
import pytest
from freefall.sim.adapters import create_adapter
from freefall.sim.camera_math import project_world_to_pixel
from freefall.sim.adapters.worker import make_server


@pytest.mark.parametrize("benchmark", ["libero", "robotwin", "robodojo"])
def test_click_and_safety(benchmark):
    env = SandboxSimAdapter(benchmark)
    frames = env.get_frames()
    assert set(frames) == {"head", "left_wrist", "right_wrist"}
    obj = env.scene.objects[0]
    u, v, _ = project_world_to_pixel(obj.pos, frames["head"].calibration)
    before = env.q["right"].copy()
    env.set_dry_run(True)
    result = env.click_steer("head", u, v)
    assert result.ok and result.dry_run
    np.testing.assert_array_equal(before, env.q["right"])
    assert env.target_uv_proj
    env.set_dry_run(False)
    result = env.click_steer("head", u, v)
    assert result.ok
    assert np.linalg.norm(np.array(result.world_target_m) - obj.pos) < 0.04
    assert np.linalg.norm(np.array(result.eef_after_m) - obj.pos) < np.linalg.norm(
        np.array(result.eef_before_m) - obj.pos
    )
    env.execute_macro("grasp_lift")
    assert env.get_state().arms["right"].grasp_locked
    env.execute_macro("place_bin")
    env.execute_macro("release")
    assert env.get_state().success
    env.polar_step("reach_lateral", 0.1, 0.1)
    env.polar_step("elevation_yaw", 0.1, 0.1)
    env.execute_srl("r fwd 8 up 4; r open")
    env.execute_macro("disturb")
    env.execute_macro("randomize")
    env.set_show_segmentation(True)
    env.get_frames()
    env.set_e_hold(True)
    assert not env.click_steer("head", u, v).ok
    env.close()


def test_http_bridge():
    local = SandboxSimAdapter("robodojo")
    try:
        server = make_server(local)
    except PermissionError:
        pytest.skip("Environment prohibits loopback socket binding")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    remote = create_adapter("robodojo", backend="remote", remote_url="http://127.0.0.1:" + str(server.server_port))
    try:
        frames = remote.get_frames()
        u, v, _ = project_world_to_pixel(local.scene.objects[0].pos, frames["head"].calibration)
        assert remote.click_steer("head", u, v).ok
        res = remote.execute_srl("r open")
        assert res["ok"] and res["steps"] == 1
    finally:
        remote.close()
        server.shutdown()
        server.server_close()
        thread.join()
        local.close()


def test_compressed_frame_dispatch_roundtrip():
    from freefall.sim.adapters.worker import dispatch, encode_frame
    from freefall.sim.adapters.remote_client import decode_frame

    env = SandboxSimAdapter("libero")
    try:
        assert len(env.scene.objects) >= 4
        original = env.get_frames()["head"]
        decoded = decode_frame(encode_frame(original))
        assert decoded.rgb.dtype == np.uint8
        assert decoded.rgb.shape == (270, 480, 3)
        np.testing.assert_array_equal(decoded.depth, original.depth)
        np.testing.assert_array_equal(decoded.segmentation, original.segmentation)
        result = dispatch(env, {"method": "get_frames"})
        assert "rgb_jpeg_b64" in result["result"]["head"]
        assert "error" in dispatch(env, {"method": "unknown"})
        original.depth = original.segmentation = None
        decoded = decode_frame(encode_frame(original))
        assert decoded.depth is None and decoded.segmentation is None
    finally:
        env.close()


def test_real_libero_mujoco_subprocess():
    from pathlib import Path

    worker = os.environ.get("ANYRUA_LIBERO_PYTHON") or os.environ.get("LIBERO_PYTHON")
    if not worker:
        pytest.skip("LIBERO worker not configured (set ANYRUA_LIBERO_PYTHON)")
    binary = Path(worker)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        pytest.skip("LIBERO environment unavailable")
    env = create_adapter("libero", task="libero_spatial:0", backend="real")
    try:
        frames = env.get_frames()
        assert frames["head"].depth is not None
        assert frames["head"].segmentation is None
        assert env.get_state().objects == []
        frame = frames["head"]
        h, w = frame.rgb.shape[:2]
        result = env.click_steer("head", w * 0.47, h * 0.60)
        goal = np.asarray(result.eef_before_m) + result.requested_delta_m
        assert np.linalg.norm(np.asarray(result.eef_after_m) - goal) < np.linalg.norm(result.requested_delta_m)
    finally:
        env.close()


def test_real_robotwin_mock_camera_and_motion(tmp_path):
    from types import SimpleNamespace
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter

    adapter = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    adapter.robotwin_root = tmp_path
    adapter._ArmTag = str
    adapter.step_index = 0
    adapter.obs = {"endpose": {"left_endpose": [-0.1, 0, 1, 1, 0, 0, 0]}}
    camera = dict(
        rgb=np.zeros((2, 3, 3), dtype=np.uint8),
        depth=np.full((2, 3), 1500),
        intrinsic_cv=np.eye(3),
        extrinsic_cv=np.c_[np.eye(3), [1, 0, 0]],
    )
    adapter.obs["observation"] = {name: camera for name in ("head_camera", "left_camera", "right_camera")}

    def move(action):
        arm, pose = action
        adapter.obs["endpose"][arm + "_endpose"] = pose
        adapter.env.plan_success = False

    adapter.env = SimpleNamespace(move_to_pose=lambda arm, pose: (arm, pose), move=move, get_obs=lambda: adapter.obs)
    frame = adapter.get_frames()["head"]
    assert frame.depth.dtype == np.float32
    np.testing.assert_allclose(frame.depth, 1.5)
    assert frame.segmentation is None
    np.testing.assert_allclose(frame.calibration.extrinsics_world_from_cam[:3, 3], [-1, 0, 0])
    assert adapter._choose_arm([-1, 0, 0], None) == "left"
    assert adapter._move_arm_to("left", [-0.2, 0, 1]) == 0
    assert adapter.env.plan_success
    np.testing.assert_array_equal(adapter._endpose("left")[3:], [1, 0, 0, 0])


def test_real_robotwin_missing_dependency(monkeypatch):
    import importlib
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter

    original = importlib.import_module

    def load(name, *args, **kwargs):
        if name == "sapien":
            raise ImportError("mock missing simulator")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", load)
    with pytest.raises(ImportError, match="RoboTwin/SAPIEN not installed"):
        RealRoboTwinAdapter()


def test_real_robodojo_missing_dependency(monkeypatch):
    import importlib
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    original = importlib.import_module

    def load(name, *args, **kwargs):
        if name == "isaaclab":
            raise ImportError("mock missing simulator")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", load)
    with pytest.raises(ImportError, match="RoboDojo/IsaacLab not installed"):
        RealRoboDojoAdapter()


def test_real_robodojo_frames_and_state():
    from types import SimpleNamespace
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter
    from freefall.sim.adapters.base import NativeSimAdapter

    adapter = RealRoboDojoAdapter.__new__(RealRoboDojoAdapter)
    adapter._rt_ops, adapter._active_chunk_id = [], 3
    adapter._score, adapter._success = 25.0, False
    adapter._pinch_local = {side: np.array([0.02, 0.0, 0.0]) for side in ("left", "right")}
    art = SimpleNamespace(
        body_names=["base_link", "link2", "link3", "link5", "link6"],
        joint_names=[f"joint_{i}" for i in range(7)],
        data=SimpleNamespace(
            joint_pos=np.ones((1, 7)) * 0.5,
            body_link_pos_w=np.arange(15).reshape(1, 5, 3) * 0.01,
            body_link_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (1, 5, 1)),
        ),
    )
    robot = SimpleNamespace(
        robot_key="dual_x5",
        arm_joint_indices=list(range(6)),
        gripper_joint_indices=[6],
        gripper_scale=[0.0, 1.0],
        gripper_move={"sign": 1.0},
    )
    obj = SimpleNamespace(get_world_pose=lambda: (np.array([0.1, 0.2, 0.8]), None))
    objects = {"block_a": obj, "block_alias": obj, "dynamic_block": obj, "camera_stand": obj}
    adapter.env = SimpleNamespace(
        robot_manager=SimpleNamespace(robot_list=[robot, robot]),
        scene={"dual_x5": art},
        scene_manager=SimpleNamespace(get_objects=lambda **kw: objects),
    )
    intrinsic = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
    depth = np.ones((480, 640), dtype=np.float32)
    depth[50, 0] = np.nan
    vis = dict(
        color=np.zeros((480, 640, 3), dtype=np.uint8),
        depth=depth,
        intrinsic_matrix=intrinsic,
        extrinsic_matrix=np.eye(4),
    )
    obs = {"vision": {key: vis for key in ("cam_head", "cam_left_wrist", "cam_right_wrist")}}
    captures = []
    adapter.env.sim = SimpleNamespace(render=lambda: captures.append(True))
    adapter.obs_mgr = SimpleNamespace(get_obs=lambda: [obs])
    adapter._cached_obs, adapter._obs_dirty = None, True
    frames = adapter.get_frames()
    assert frames["head"].rgb.shape == (360, 640, 3)
    assert frames["left_wrist"].rgb.shape == (400, 640, 3)
    preview = adapter.get_frames(include_arrays=False)
    assert preview["left_wrist"].rgb.shape == (200, 320, 3)
    assert frames["head"].calibration.convention == "opengl"
    assert frames["head"].calibration.intrinsics[1, 2] == 190
    assert intrinsic[1, 2] == 240
    assert frames["head"].depth[0, 0] == 0
    adapter.get_frames()
    assert len(captures) == 2
    # Initialize only the base UI state; the simulator is supplied by the fake.
    adapter.reset = adapter._reset_state
    NativeSimAdapter.__init__(adapter, "robodojo", "stack_blocks")
    state = adapter.get_state()
    assert state.objects == []
    assert state.meta["control_source"] == "rgbd"
    from freefall.sim.cockpit_server import CockpitController
    from freefall.sim.compositor import resolve_cockpit_click

    controller = CockpitController(adapter)
    shapes = controller.camera_shapes(state, preview)
    center = controller.layout.left_wrist.center()
    hit = resolve_cockpit_click(controller.layout, *center, shapes=shapes)
    assert (hit["camera"], hit["u"], hit["v"]) == ("left_wrist", 320, 200)
    assert len(captures) == 2
    np.testing.assert_allclose(state.arms["left"].link_positions[:-1], art.data.body_link_pos_w[0])
    np.testing.assert_allclose(state.arms["left"].link_positions[-1], [0.14, 0.13, 0.14])
    assert state.arms["left"].gripper_open == 0.5
    assert state.meta["robodojo_score"] == 25.0
    assert adapter._choose_arm([-0.1, 0, 0]) == "left"
    assert adapter._choose_arm([0.1, 0, 0]) == "right"
    assert adapter._choose_arm([-0.1, 0, 0], "right") == "right"
    assert adapter.rtc_status() == dict(
        hz=20.0, queue_depth=0, active_chunk_id=3, fixed_prefix=0, blend_horizon=0, mode="ik", current_tick=0
    )


def test_worker_srl_gesture_stays_in_sync():
    from freefall.sim.adapters.remote_client import WorkerClientAdapter
    from freefall.sim.adapters.worker import dispatch
    from freefall.sim.dsl import record_visual_gesture

    env = SandboxSimAdapter("libero")

    class Transport:
        def call(self, method, params):
            return dispatch(env, {"method": method, "params": params})["result"]

    try:
        remote = WorkerClientAdapter(Transport())
        remote.execute_srl("click 240 135")
        remote.rtc_status()
        assert remote._last_visual_gesture["u1"] == 0.5
        record_visual_gesture(remote, "click", 120, 135)
        remote.rtc_status()
        assert remote._last_visual_gesture["seq"] == 2
        assert remote._last_visual_gesture["u1"] == 0.25
        remote.execute_srl("click 240 135")
        remote.rtc_status()
        assert remote._last_visual_gesture["seq"] == 3
        remote.reset()
        assert env._last_visual_gesture is None
    finally:
        env.close()


@pytest.mark.parametrize("dirty,missing", [(False, False), (True, False), (False, True)])
def test_robotwin_only_reuses_depth_from_complete_current_capture(dirty, missing):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter

    a = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    names = ["left_camera", "head_camera", "right_camera"]
    a.obs = dict(observation={k: dict(rgb=np.zeros((2, 3, 3))) for k in names})
    depths = {k: dict(depth=np.ones((2, 3))) for k in names}
    if missing:
        del depths["right_camera"]
    a._in_root = nullcontext
    a._obs_dirty, a._obs_has_arrays = dirty, False
    get_depth = Mock(return_value=depths)
    get_obs = Mock(return_value={"new": True})
    a.env = SimpleNamespace(cameras=SimpleNamespace(get_depth=get_depth), data_type={}, get_obs=get_obs)
    a._refresh_obs()
    a._refresh_obs()
    assert get_depth.call_count == int(not dirty)
    assert get_obs.call_count == int(dirty or missing)
    if dirty or missing:
        assert a.obs == {"new": True}
    else:
        assert all(a.obs["observation"][k]["depth"] is depths[k]["depth"] for k in names)
    assert not a._obs_dirty and a._obs_has_arrays and a.env.data_type == {}


def test_robodojo_only_counts_display_render_for_unchanged_pose():
    from unittest.mock import Mock
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    a = RealRoboDojoAdapter.__new__(RealRoboDojoAdapter)
    a._render_once, a.obs_mgr = Mock(), Mock()
    a.obs_mgr.get_obs.return_value = [{}]
    a._obs_dirty, a._cached_obs = True, None
    a._refresh_obs(False)
    a._refresh_obs()
    a._refresh_obs()
    assert a._render_once.call_count == 2
    a._obs_dirty = True
    a._refresh_obs()
    assert a._render_once.call_count == 4


@pytest.mark.parametrize(
    ("name", "height", "top"), [("head", 240, 0), ("left_wrist", 200, 20), ("right_wrist", 200, 20)]
)
def test_robotwin_gesture_reads_only_selected_sensor_and_matches_crop(tmp_path, name, height, top):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter

    a = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    a.robotwin_root = tmp_path
    a._obs_dirty = a._obs_has_arrays = False
    rgba = np.ones((240, 320, 4), dtype=np.float32)
    rgba[:, :2, 3] = [0, 0.5]
    position = np.zeros_like(rgba)
    position[:, :, 2] = -np.arange(1, 241)[:, None] * 0.005
    sensors = [SimpleNamespace(get_picture=Mock(side_effect=[rgba, position])) for _ in range(3)]
    rig = SimpleNamespace(
        static_camera_name=["head_camera"],
        static_camera_list=sensors[:1],
        left_camera=sensors[1],
        right_camera=sensors[2],
    )
    a.env = SimpleNamespace(cameras=rig)
    views = {
        k: dict(rgb=np.zeros((240, 320, 3), dtype=np.uint8), intrinsic_cv=np.eye(3), extrinsic_cv=np.eye(4))
        for k in ("head_camera", "left_camera", "right_camera")
    }
    a.obs = dict(observation=views)
    frame = a._gesture_frame(name)
    assert not a._obs_has_arrays
    for view, sensor in zip(("head", "left_wrist", "right_wrist"), sensors):
        assert sensor.get_picture.call_count == (2 if view == name else 0)
    assert frame.rgb.shape[:2] == frame.depth.shape == (height, 320)
    assert frame.calibration.intrinsics[1, 2] == -top
    np.testing.assert_allclose(frame.depth[:, 2], -position[top : top + height, 2, 2], rtol=1e-6)
    np.testing.assert_allclose(frame.depth[:, 1], frame.depth[:, 2] * (127 / 255), rtol=1e-6)
    assert not frame.depth[:, 0].any()


@pytest.mark.parametrize(
    ("enabled", "times", "complete", "renders"),
    [
        (True, [1, 2], True, 1),
        (False, [], True, 2),
        (True, [2, 2, 2, 3], True, 2),
        (True, [None, None], True, 2),
        (True, [1, 2, 2, 3], False, 2),
    ],
)
def test_robodojo_depth_reuse_requires_current_delivery_and_three_views(enabled, times, complete, renders):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    a = RealRoboDojoAdapter.__new__(RealRoboDojoAdapter)
    a._render_sync = SimpleNamespace(zero_delay_active=lambda: enabled, dispatcher_time=Mock(side_effect=times))
    a._render_once, a.obs_mgr = Mock(), Mock()
    views = {
        k: dict(color=np.zeros((4, 5, 3)), depth=np.ones((4, 5)))
        for k in ("cam_head", "cam_left_wrist", "cam_right_wrist")
    }
    first = dict(views)
    if not complete:
        first["cam_right_wrist"] = dict(color=np.zeros((4, 5, 3)), depth=None)
    a.obs_mgr.get_obs.side_effect = [[{"vision": first}], [{"vision": views}]]
    a._obs_dirty, a._cached_obs = True, None
    a._refresh_obs(False)
    a._refresh_obs()
    assert a._render_once.call_count == a.obs_mgr.get_obs.call_count == renders
    assert a._obs_has_arrays and a._cached_obs["vision"]["cam_right_wrist"]["depth"] is not None


def test_robotwin_gpu_readback_falls_back_on_same_capture(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from freefall.sim.adapters.real_backends import RealRoboTwinAdapter

    a = RealRoboTwinAdapter.__new__(RealRoboTwinAdapter)
    a.robotwin_root = tmp_path
    a._cuda_display = a._obs_dirty = True
    names = ("head_camera", "left_camera", "right_camera")
    rgb = {key: dict(rgb=np.full((4, 6, 3), i, dtype=np.uint8)) for i, key in enumerate(names)}
    cam = SimpleNamespace(get_picture_cuda=Mock(side_effect=RuntimeError("no interop")))
    rig = SimpleNamespace(
        get_rgb=Mock(return_value=rgb),
        static_camera_name=["head_camera"],
        static_camera_list=[cam],
        left_camera=cam,
        right_camera=cam,
    )
    settings = dict(rgb=True, depth=True)

    def capture():
        assert not settings["rgb"] and not settings["depth"]
        return dict(observation={key: {} for key in names})

    a.env = SimpleNamespace(cameras=rig, data_type=settings, get_obs=Mock(side_effect=capture))
    a._refresh_obs(False)
    assert settings == dict(rgb=True, depth=True)
    assert not a._cuda_display and not a._obs_dirty and not a._obs_has_arrays
    a.env.get_obs.assert_called_once()
    rig.get_rgb.assert_called_once()
    assert a.obs["observation"]["right_camera"]["rgb"] is rgb["right_camera"]["rgb"]


def test_worker_drains_feedback_even_after_viewer_disconnect():
    from io import StringIO
    from types import SimpleNamespace
    from freefall.sim.adapters.remote_client import SubprocessTransport

    t = SubprocessTransport.__new__(SubprocessTransport)
    t.lock = threading.Lock()
    t.process = SimpleNamespace(
        stdin=StringIO(), stdout=StringIO('{"pose":1}\n{"pose":2}\n{"result":3}\n{"result":4}\n')
    )

    def gone(pose):
        assert pose == 1
        raise RuntimeError("event loop closed")

    t.on_pose = gone
    assert t.call("stream_tick", {}) == 3
    assert t.call("get_state", {}) == 4
    first, second = t.process.stdin.getvalue().splitlines()
    assert "pose_stream" in first and "pose_stream" not in second


@pytest.mark.parametrize("delivered,dirty,expected", [(True, False, 1), (False, False, 2), (True, True, 2)])
def test_robodojo_preview_never_reuses_stale_depth(delivered, dirty, expected):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    a = RealRoboDojoAdapter.__new__(RealRoboDojoAdapter)
    a._interactive = a._obs_dirty = True
    a._cameras = {"head": "cam_head"}
    rgb = np.full((1, 5, 7, 4), 29, dtype=np.uint8)
    camera = Mock()
    camera.get_data.return_value = (SimpleNamespace(numpy=lambda: rgb), None)
    a.env = SimpleNamespace(
        camera_manager=SimpleNamespace(camera_names=[["cam_head"]]),
        capture_manager=SimpleNamespace(tiled_cameras=[camera], _output_buffers=[{"rgb": object()}]),
    )
    a._render_capture = Mock(side_effect=[delivered, True])
    a._crop = lambda name, img: slice(None)
    a._cached_obs = {"depth": "old"}
    a.obs_mgr = Mock()
    a.obs_mgr.get_obs.return_value = [{"depth": "current"}]
    np.testing.assert_array_equal(a.stream_rgb()["head"], rgb[0, :, :, :3])
    a.obs_mgr.get_obs.assert_not_called()
    a._obs_dirty = dirty
    a._refresh_obs(True)
    assert a._cached_obs["depth"] == "current"
    assert a._preview_current is None and a._render_capture.call_count == expected
    a._refresh_obs(True)
    a.obs_mgr.get_obs.assert_called_once()


def test_terminal_scoring_is_explicit():
    from types import SimpleNamespace
    from freefall.sim.adapters.real_backends import RealRoboDojoAdapter

    calls = []
    manager = SimpleNamespace(get_reward=lambda **kw: calls.append(kw) or [1.0])
    env = SimpleNamespace(reward_manager=manager)
    adapter = SimpleNamespace(env=env, _rt_ops=[object()])
    with pytest.raises(RuntimeError):
        RealRoboDojoAdapter.evaluate_episode(adapter)
    assert not calls
    adapter._rt_ops.clear()
    assert RealRoboDojoAdapter.evaluate_episode(adapter)
    assert calls == [dict(final_check=True, env_idx_list=[0])]
