from sim_support.sandbox_base import SandboxSimAdapter
import asyncio
import json
import subprocess
import sys
import pytest
from freefall.providers import get_provider
from freefall.sim.skydive_bridge import SimNormalizedProvider, run_sim_autopilot
from freefall.sim.cockpit_server import CockpitController, create_cockpit_app
from freefall.sim.adapters.registry import create_adapter
from freefall.sim.eval_runner import run_eval


@pytest.mark.parametrize("spec", ["zhipu:glm-4.6v", "glm:glm-4.5v", "zhipu:"])
def test_zhipu(spec, monkeypatch):
    monkeypatch.delenv("ANYRUA_ZHIPU_THINKING", raising=False)
    monkeypatch.setenv("ZHIPU_API_KEY", "test-key")
    p = get_provider(spec)
    assert p.headers()["authorization"] == "Bearer test-key"
    assert p.payload([], [], 100)["thinking"] == {"type": "disabled"}


@pytest.mark.parametrize(
    "source,expected",
    [
        ("click(x=0.5, y=0.5)", "click 640 360"),
        ("click(300, 200)", "click 300 200"),
        ("```", ""),
        ("`click 412 230`", "click 412 230"),
    ],
)
def test_normalize(source, expected):
    assert SimNormalizedProvider.normalize(source) == expected


@pytest.mark.parametrize("benchmark", ["robodojo", "robotwin", "libero"])
def test_scripted_actions(benchmark, sim_fixtures):
    a = create_adapter(benchmark, backend="real")
    try:
        r = asyncio.run(run_sim_autopilot(CockpitController(a), provider="fake:sim-demo"))
        assert r.success and r.clicks >= 1
        assert r.mean_ik_residual_mm < 5
    finally:
        a.close()


def test_eval(tmp_path, sim_fixtures):
    r = asyncio.run(run_eval("robodojo", "fake:sim-demo", episodes=2, backend="real", record_dir=tmp_path))
    assert r["success_rate"] == 1
    assert (tmp_path / "summary.json").exists() and (tmp_path / "report.md").exists()
    assert len(list(tmp_path.glob("episode_*"))) == 2


def test_http(sim_fixtures):
    import time
    from starlette.testclient import TestClient

    with TestClient(create_cockpit_app(backend="real")) as c:
        assert c.post("/api/agent/run", json={"provider": "fake:sim-demo"}).status_code == 200
        for _ in range(150):
            s = c.get("/api/state").json()
            if s["agent"]["status"] == "done":
                break
            time.sleep(0.1)
        assert s["state"]["success"]


def test_doctor():
    assert subprocess.run([sys.executable, "-m", "freefall.sim.cli", "doctor"], capture_output=True).returncode == 0


@pytest.mark.parametrize("mode", ["disabled", "enabled"])
def test_zhipu_stream(monkeypatch, mode):
    monkeypatch.setenv("ANYRUA_ZHIPU_THINKING", mode)
    import httpx
    from freefall.providers import _http
    from freefall.types import Message

    monkeypatch.setenv("ZHIPU_API_KEY", "test-key")

    def respond(request):
        assert str(request.url) == "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions"
        assert json.loads(request.content)["thinking"] == {"type": mode}
        return httpx.Response(
            200,
            content='data: {"choices":[{"delta":{"reasoning_content":"untrusted diagnostic"}}]}\n\ndata: {"choices":[{"delta":{"content":"click 300 200\\n"}}]}\n\ndata: [DONE]\n\n',
            headers={"content-type": "text/event-stream"},
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            monkeypatch.setattr(_http, "client", lambda *a, **kw: client)
            return "".join([s async for s in get_provider("zhipu:").stream([Message("user", "click")])])

    assert asyncio.run(run()) == "click 300 200\n"


@pytest.mark.parametrize("space,expected", [("pixels", "click 640 360"), ("norm1000", "click 500 500")])
@pytest.mark.parametrize(
    "line", ["click [0.5, 0.5]", "click <|begin_of_box|>(0.5, 0.5)<|end_of_box|>", "click 0.5 0.5"]
)
def test_grounding_spaces(space, expected, line):
    assert SimNormalizedProvider.normalize(line, space) == expected


@pytest.mark.parametrize(
    "source,expected",
    [
        ("click 385 275, wait 500", ["click 385 275", "wait 500"]),
        ("press n, press v", ["press n", "press v"]),
        ("press n; press v", ["press n", "press v"]),
        ("click (0.5, 0.5)", ["click 640 360"]),
        ('done "task completed, ok"', ['done "task completed, ok"']),
        ('say "stay, wait 500; press v", press n', ['say "stay, wait 500; press v"', "press n"]),
    ],
)
def test_normalize_lines(source, expected):
    assert SimNormalizedProvider.normalize_lines(source) == expected
    assert SimNormalizedProvider.normalize(source) == "\n".join(expected)

    class Provider:
        name = "test"

        async def stream(self, messages, **kwargs):
            yield source[:8]
            yield source[8:]

    async def collect():
        return [chunk async for chunk in SimNormalizedProvider(Provider()).stream([])]

    assert asyncio.run(collect()) == [line + "\n" for line in expected]


@pytest.mark.parametrize("space", ["norm1000", "pixels"])
def test_turn_ignores_hidden_scene_and_evaluation_data(space):
    from freefall.sim.skydive_bridge import build_sim_turn_context
    from freefall.sim.compositor import render_cockpit_composite

    adapter = SandboxSimAdapter("robodojo")
    try:
        controller = CockpitController(adapter)
        state = adapter.get_state()
        frames = adapter.get_frames()

        def observe():
            return (
                build_sim_turn_context(state, controller.layout, "Move the bottle", space),
                render_cockpit_composite(state, frames, controller.layout, robot_view=True),
            )

        before = observe()
        state.objects = [{"name": "hidden", "pos": [999, 998, 997]}]
        state.success = not state.success
        state.meta["score"] = 42
        a = state.arms[state.active_arm]
        a.grasp_locked = a.alignment_ready = True
        a.grasped_object = a.aligned_object = "hidden"
        a.link_positions = [[99, 12, 47], [1, 0, 0]]
        a.margin_mm = 1234
        a.tau_score = 123
        state.meta["robodojo_score"] = 1
        state.target_uv_proj = {"right": {"head": [30, 40]}}
        state.last_command = "hidden"
        assert observe() == before
        picked = build_sim_turn_context(
            state,
            controller.layout,
            "Move the bottle",
            space,
            pick={"arm": "right", "possible_hold": True, "secret": "hidden"},
        )
        assert "hidden" not in picked and json.loads(picked)["last_pick"]["possible_hold"]
        ctx = json.loads(before[0])
        assert set(ctx) == {"task", "coordinate_space", "camera_boxes", "buttons", "active_arm", "arms"}
        assert set(ctx["arms"]["right"]) == {"gripper_open_pct", "tcp_mm"}
        assert ctx["camera_boxes"]["HEAD CAM"] == ([12, 119, 612, 653] if space == "norm1000" else [16, 86, 784, 470])
    finally:
        adapter.close()


@pytest.mark.parametrize(
    "space,expected",
    [
        ("pixels", "drag 256 216 768 360"),
        ("norm1000", "drag 200 300 600 500"),
    ],
)
@pytest.mark.parametrize(
    "line",
    [
        "drag [0.2, 0.3] [0.6, 0.5]",
        "drag (0.2, 0.3) (0.6, 0.5)",
        "drag 0.2 0.3 0.6 0.5",
    ],
)
def test_drag_grounding_spaces(space, expected, line):
    assert SimNormalizedProvider.normalize(line, space) == expected


@pytest.mark.parametrize("space", ["pixels", "norm1000"])
def test_drag_comma_coordinates(space):
    assert SimNormalizedProvider.normalize("drag 200,300 600,500", space) == "drag 200 300 600 500"


@pytest.mark.parametrize("benchmark", ["libero", "robotwin", "robodojo"])
def test_agent_observation_ignores_hidden_data_in_images_and_nested_results(benchmark, monkeypatch):
    from freefall.sim.skydive_bridge import SimFrameSource
    from freefall.sim.mcp_tools import register_sim_tools
    from freefall.sim.observation import execution_feedback

    class Tools:
        def tool(self):
            def register(fn):
                setattr(self, fn.__name__, fn)
                return fn

            return register

    a = SandboxSimAdapter(benchmark)
    try:
        controller = CockpitController(a)
        state = a.get_state()
        views = a.get_frames()
        monkeypatch.setattr(a, "get_state", lambda: state)
        monkeypatch.setattr(a, "get_frames", lambda **kwargs: views)
        tools = Tools()
        register_sim_tools(tools, {"controller": controller})

        def observe():
            text, image = asyncio.run(tools.sim_observe())
            return text.text, image.data, SimFrameSource(controller).newest().jpeg

        before = observe()
        state.success = not state.success
        state.benchmark = state.backend = state.task_name = state.engine_label = "hidden-engine"
        state.meta.update(robodojo_score=45, reward=0.7, hidden="decoy")
        state.objects = [{"id": "decoy"}]
        state.target_world_pos["right"] = [51, 52, 53]
        for arm in state.arms.values():
            arm.grasp_locked = arm.alignment_ready = True
            arm.grasped_object = arm.aligned_object = "decoy"
            arm.margin_mm = 500
            arm.link_positions = [[4, 5, 6], [1, 2, 3]]
        assert observe() == before
        state.arms["right"].gripper_open = 0.137
        after = observe()
        assert all(x != y for x, y in zip(before, after))
        result = execution_feedback(
            {"ok": True, "score": 999, "executed": [{"ok": True, "reward": 1, "message": "decoy", "success": True}]}
        )
        assert result == {"ok": True, "executed": [{"ok": True}]}
    finally:
        a.close()
