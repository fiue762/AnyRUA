from sim_support.sandbox_base import SandboxSimAdapter
from io import BytesIO
import time
from PIL import Image
from starlette.testclient import TestClient
from freefall.sim.compositor import CockpitLayout, resolve_cockpit_click, render_cockpit_composite
from freefall.sim.cockpit_server import create_cockpit_app


def test_composite():
    a = SandboxSimAdapter("robodojo")
    f = a.get_frames()
    s = a.get_state()
    l = CockpitLayout()
    start = time.perf_counter()
    data = render_cockpit_composite(s, f)
    elapsed = time.perf_counter() - start
    assert Image.open(BytesIO(data)).size == (1280, 720)
    assert elapsed < 0.08
    for name, r in [("head", l.head_cam), ("left_wrist", l.left_wrist), ("right_wrist", l.right_wrist)]:
        hit = resolve_cockpit_click(l, *r.center(), f)
        assert hit["camera"] == name
        assert hit["u"] == f[name].rgb.shape[1] / 2
    for r in [l.pad_reach, l.pad_elev]:
        assert resolve_cockpit_click(l, *r.center(), f)["kind"] == "polar_pad"
    for key, r in l.buttons.items():
        assert resolve_cockpit_click(l, *r.center(), f) == {"kind": "button", "id": key}
    a.close()


def test_model_landmarks_exclude_overlays_and_include_neutral_surfaces():
    from freefall.sim.rgb_points import head_rgb_points

    adapter = SandboxSimAdapter("robotwin")
    try:
        frames = adapter.get_frames()
        state = adapter.get_state()
        head = CockpitLayout().head_cam
        rgb = frames["head"].rgb
        rgb[:] = 245

        def points():
            jpeg = render_cockpit_composite(
                state, frames, cursor_xy=(228, 180), last_click_xy=(230, 150), robot_view=True
            )
            return head_rgb_points(jpeg, head)

        assert points() == []
        height, width = rgb.shape[:2]
        rgb[height // 3 : height // 2, width // 3 : width // 2] = 153
        [(x, y, *_)] = points()
        assert head.x + head.w / 3 < x < head.x + head.w / 2
        assert head.y + head.h / 3 < y < head.y + head.h / 2
    finally:
        adapter.close()


def test_http_and_websocket(sim_fixtures):
    with TestClient(create_cockpit_app(adapter=SandboxSimAdapter())) as c:
        for path in [
            "/",
            "/static/cockpit.css",
            "/static/cockpit.js",
            "/static/twin_motion.js",
            "/api/state",
            "/api/frame/head.jpg",
            "/api/frame/composite.jpg",
            "/api/layout",
        ]:
            assert c.get(path).status_code == 200
        for path, data in (
            [
                ("click_steer", dict(camera="head", u=192, v=120)),
                ("polar_step", dict(pad="reach_lateral", x_norm=0, y_norm=0.1)),
                ("srl", dict(command="r fwd 6 up 2; r open")),
            ]
            + [("action", dict(action=a)) for a in ["grasp_lift", "up", "release", "down", "e_hold", "dry_run"]]
            + [("cockpit_click", dict(x=400, y=200))]
            + [("benchmark", dict(benchmark=b, backend="real")) for b in ["robodojo", "robotwin", "libero"]]
        ):
            r = c.post("/api/" + path, json=data)
            assert r.status_code == 200, r.text
        with c.websocket_connect("/ws/cockpit") as ws:
            p = ws.receive_json()
            assert p["type"] == "frame"
            assert set(p["frames"]) == {"head", "left_wrist", "right_wrist"}


def test_click_pipeline_snapshot():
    with TestClient(create_cockpit_app(adapter=SandboxSimAdapter())) as client:
        initial = client.get("/api/state").json()
        assert initial["models"] and initial["last_click_result"] is None
        response = client.post("/api/click_steer", json=dict(camera="head", u=192, v=120))
        assert response.status_code == 200
        result = response.json()["result"]
        assert client.get("/api/state").json()["last_click_result"] == result
        with client.websocket_connect("/ws/cockpit") as ws:
            packet = ws.receive_json()
            assert packet["models"] == initial["models"]
            assert packet["last_click_result"] == result


def test_eval_matrix_drawer(tmp_path, monkeypatch, sim_fixtures):
    monkeypatch.chdir(tmp_path)
    with TestClient(create_cockpit_app(adapter=SandboxSimAdapter())) as client:
        response = client.post(
            "/api/eval/run",
            json=dict(provider="fake:sim-demo", benchmarks=["robodojo", "libero"], backend="real", episodes=1),
        )
        assert response.status_code == 200
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            result = client.get("/api/eval/status").json()
            if result["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert result["status"] == "done", result
        assert len(result["summary"]["cells"]) == 2
        assert all(c["success_rate"] == 1 for c in result["summary"]["cells"])
        assert result["leaderboard_md"]


def test_perf_and_binary_video():
    app = create_cockpit_app(adapter=SandboxSimAdapter())
    with TestClient(app) as client:
        metrics = client.get("/api/perf").json()
        for key in ("fps", "tick_ms", "render_ms", "encode_ms", "srl_batches", "video_streams"):
            assert isinstance(metrics[key], (int, float))
            assert metrics[key] >= 0
        with client.websocket_connect("/ws/video/head") as video:
            data = video.receive_bytes()
            assert data[:2] == b"\xff\xd8"
            Image.open(BytesIO(data)).verify()
            assert client.get("/api/perf").json()["video_streams"] == 1
            with client.websocket_connect("/ws") as telemetry:
                packet = telemetry.receive_json()
                assert packet["type"] == "state"
                assert "frames" not in packet
                assert "perf" in packet
            client.post("/api/action", json={"action": "reset"})
            assert video.receive_bytes()[:2] == b"\xff\xd8"
        with client.websocket_connect("/ws") as telemetry:
            assert telemetry.receive_json()["type"] == "frame"


def test_manual_input_does_not_create_a_virtual_cursor():
    adapter = SandboxSimAdapter()
    adapter.set_dry_run(True)
    with TestClient(create_cockpit_app(adapter=adapter)) as client:
        for command, params in [
            ("click_steer", dict(u=100, v=100)),
            ("double_pick", dict(u=120, v=100)),
            ("drag_pick_place", dict(u1=100, v1=100, u2=150, v2=140)),
        ]:
            response = client.post("/api/" + command, json=dict(camera="head", **params))
            assert response.status_code == 200
            agent = response.json()["agent"]
            assert agent["gesture"] is None
            assert agent["last_cursor_xy"] is agent["last_click_xy"] is None
        reset = client.post("/api/action", json=dict(action="reset")).json()
        assert reset["agent"]["gesture"] is None
        assert reset["agent"]["last_srl"] == ""


def test_cockpit_javascript_syntax():
    import shutil
    import subprocess
    from pathlib import Path
    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    root = Path(__file__).resolve().parents[1]
    motion = root / "src/freefall/sim/static/twin_motion.js"
    subprocess.run(
        [
            node,
            "-e",
            motion.read_text()
            + """
const assert=require("node:assert/strict");
const m=new TwinMotion(), pts=x=>({left:[[x,0,0]]}), x=t=>m.at(t).left[0][0];
m.reset(pts(0));
m.accept(pts(.01),1,500,true,false);
assert(x(510)>0 && x(510)<.01);
const prev=x(512);
m.accept(pts(.02),1,512,true,false);
assert.equal(x(512),prev);
m.accept(pts(.02),1,518,false,false);
m.accept(pts(.05),0,519,false,false);
assert.equal(x(600),.02);
m.accept(pts(1),2,610,false,false);
assert.equal(x(610),1);
m.accept(pts(.98),3,620,true,true);
assert.equal(x(620),.98);
assert.equal(m.rate(630),0);
""",
        ],
        check=True,
    )
    for script in ("src/freefall/sim/static/cockpit.js", "src/freefall/sim/static/twin_motion.js"):
        subprocess.run([node, "--check", str(root / script)], check=True)


def test_browser_origin_and_worker_settings():
    from starlette.websockets import WebSocketDisconnect
    import pytest

    foreign = {"origin": "https://unrelated.invalid"}
    with TestClient(create_cockpit_app(adapter=SandboxSimAdapter())) as client:
        assert client.get("/api/state", headers=foreign).status_code == 403
        assert client.get("/api/state", headers={"origin": "http://testserver"}).status_code == 200
        assert client.post("/api/action", json={"action": "reset"}, headers=foreign).status_code == 403
        assert client.post("/api/action", content="{}").status_code == 415
        for ws_path in ("/ws", "/ws/pose", "/ws/video/head"):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect(ws_path, headers=foreign):
                    pytest.fail("cross-origin socket was accepted")
        for option in ("sim_python", "robotwin_root", "remote_url"):
            payload = {"benchmark": "libero", "backend": "real", option: "ignored"}
            assert client.post("/api/benchmark", json=payload).status_code == 400


def test_held_pad_one_pending_sample_expires_and_release_discards_it(monkeypatch):
    from freefall.sim.cockpit_server import CockpitController
    from unittest.mock import Mock

    a = SandboxSimAdapter("robotwin")
    c = CockpitController(a)
    a.polar_step = Mock(return_value={"ok": True})
    args = ("reach_lateral", 0.0, 0.5)
    assert c.stream_pad("start", "hold", *args)["ok"]
    assert c.stream_pad("update", "hold", *args)["buffered"]
    assert c.stream_pad("update", "hold", "reach_lateral", 0.0, -0.5)["buffered"]
    assert c.perf_snapshot()["pad_replaced"] == 1
    a.polar_step.assert_called_once()
    assert c.advance()
    a.polar_step.assert_called_with("reach_lateral", 0.0, -0.5)
    assert not c.perf_snapshot()["pad_buffered"]
    with monkeypatch.context() as m:
        m.setattr(time, "monotonic", lambda: 10.0)
        c.stream_pad("update", "hold", *args)
        m.setattr(time, "monotonic", lambda: 10.3)
        c.advance()
    assert a.polar_step.call_count == 2
    c.stream_pad("update", "hold", *args)
    assert c.stream_pad("stop", "hold")["ok"]
    assert not c.stream_pad("update", "hold", *args)["ok"]
    c.advance()
    assert a.polar_step.call_count == 2
    c.stream_pad("start", "second", *args)
    c.stream_pad("update", "second", *args)
    c.action("e_hold", True)
    assert not c.perf_snapshot()["pad_buffered"]
    assert not c.stream_pad("update", "second", *args)["ok"]


def test_pose_arrives_before_command_reply_without_a_camera_viewer():
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from threading import Event

    a = SandboxSimAdapter("robotwin")
    a.pose_stream = a.bundled_commands = True
    a.transport = SimpleNamespace(on_pose=None)
    release = Event()
    pose = dict(tick=1, chunk=1, benchmark="robotwin", task=a.get_state().task_name, links={"right": [[0, 0, 0.1]]})

    def sample(command, arguments, *, images):
        assert command == "polar_step" and not images
        a.transport.on_pose(pose)
        assert release.wait(3)
        return dict(result={"ok": True}, start_step=0, state=a.get_state(), rtc=a.rtc_status())

    a.command_sample = sample
    with TestClient(create_cockpit_app(adapter=a)) as c, ThreadPoolExecutor(2) as pool:
        assert c.get("/api/perf").json()["pose_stream"]
        with c.websocket_connect("/ws/pose") as ws:
            incoming = pool.submit(ws.receive_json)
            response = pool.submit(c.post, "/api/polar_step", json=dict(pad="reach_lateral", x_norm=0.2, y_norm=0))
            try:
                assert incoming.result(timeout=2) == pose
                assert not response.done()
            finally:
                release.set()
            assert response.result().json()["result"]["ok"]
            assert a.transport.on_pose is None


def test_head_gestures_do_not_combine_arm_and_gripper():
    import shutil
    import subprocess
    from pathlib import Path

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    script = (Path(__file__).resolve().parents[1] / "src/freefall/sim/static/cockpit.js").read_text()
    # Drive the browser handlers with a deterministic clock and record outgoing commands.
    handlers = script[script.index("let headDown=") :]
    harness = """
const assert=require("node:assert/strict"), sent=[], callbacks={};
let heightMode=false, timer=null;
const state={active_arm:"left",meta:{camera_shapes:{head:[360,640]}}};
const surface={setPointerCapture(){},setAttribute(){},classList:{toggle(){}}};
const $=id=>surface, cameraPixel=(cam,e)=>({u:e.clientX,v:e.clientY});
const post=(route,data)=>sent.push([route,data]),action=name=>sent.push(name);
const window={addEventListener:(name,fn)=>callbacks[name]=fn}, document=window;
const setTimeout=fn=>timer=fn, clearTimeout=()=>timer=null, pipelineHint=()=>"";
"""
    sequence = """
const event=(x,y,shift=false)=>({button:0,isPrimary:true,pointerId:1,clientX:x,clientY:y,shiftKey:shift});
const tap=()=>{surface.onpointerdown(event(40,60));surface.onpointerup(event(40,60))};
tap();tap();tap();timer?.();
assert.deepEqual(sent.splice(0),["toggle_grip"]);
tap();tap();timer?.();
assert.deepEqual(sent,[]);
tap();callbacks.keydown({key:"g"});timer?.();
assert.deepEqual(sent,[]);
tap();timer?.();
assert.deepEqual(sent.splice(0),[["click_steer",{camera:"head",u:40,v:60}]]);
surface.onpointerdown({...event(44,52),altKey:true});surface.onpointerup(event(44,52));timer?.();
assert.deepEqual(sent.splice(0),[["click_steer",{camera:"head",u:44,v:52,track:true}]]);
surface.onpointerdown(event(30,70));surface.onpointerup(event(140,60));
surface.onpointerdown(event(30,270,true));surface.onpointerup(event(50,10,true));
surface.onclick();
surface.onpointerdown(event(30,20));surface.onpointerup(event(30,80));
assert.deepEqual(sent,[
 ["drag_move",{camera:"head",axis:"xy",u1:30,v1:70,u2:140,v2:60}],
 ["drag_move",{camera:"head",axis:"z",u1:30,v1:270,u2:50,v2:90}],
 ["drag_move",{camera:"head",axis:"z",u1:30,v1:20,u2:30,v2:80}]
]);
"""
    subprocess.run([node, "-e", harness + handlers + sequence], check=True)
