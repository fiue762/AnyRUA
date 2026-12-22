"""Receipts describe control execution independently of the evaluator."""

import asyncio
import time
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from freefall.sim import motion_status
from freefall.sim.cockpit_server import CockpitController, create_cockpit_app
from freefall.sim.observation import robot_packet
from sim_support.sandbox_base import SandboxSimAdapter


class QueuedArm(SandboxSimAdapter):
    """Deterministic worker with a queue, a stop and an optional failed tick."""

    def __init__(self):
        self.remaining = self.commands = 0
        self.failure = None
        super().__init__("libero")

    def get_state(self):
        state = super().get_state()
        state.meta["camera_shapes"] = dict(
            head=(270, 480), right_wrist=[180, 320], secret=[1, 2], left_wrist=[1, "secret"]
        )
        return state

    def polar_step(self, pad, x_norm, y_norm):
        self.commands += 1
        if self._e_hold:
            return {"ok": False}
        if self._dry_run or not self._armed:
            return {"ok": True, "dry_run": True}
        self.remaining = 2 if y_norm < 1 else 1000
        return {"ok": True, "private": "secret"}

    def step_rtc_tick(self):
        if not self.remaining:
            return False
        if self.failure:
            raise self.failure
        self.remaining -= 1
        self.step_index += 1
        return True

    def rtc_status(self):
        return {"queue_depth": self.remaining, "current_tick": self.step_index}

    def set_e_hold(self, hold):
        super().set_e_hold(hold)
        if hold:
            self.remaining = 0


OBS = "/api/observation"
JOG = dict(pad="reach_lateral", x_norm=0, y_norm=1)


def receipt(client, motion_id):
    return client.get(OBS + "/motion/" + motion_id).json()["motion"]


def wait_for_terminal(client, motion_id):
    limit = time.monotonic() + 3
    while time.monotonic() < limit:
        motion = receipt(client, motion_id)
        if motion["status"] != "running":
            return motion
        time.sleep(0.01)
    pytest.fail("motion did not finish")


def test_polling_completes_without_privileged_fields_or_replay():
    arm = QueuedArm()
    with TestClient(create_cockpit_app(adapter=arm)) as client:
        reply = client.post(OBS + "/polar_step", json=dict(JOG, y_norm=0.5, if_idle=True))
        assert reply.status_code == 200 and "secret" not in reply.text and "success" not in reply.text
        motion = reply.json()["motion"]
        assert motion["status"] == "running" and motion["code"] == "pending"
        assert reply.json()["state"]["camera_shapes"] == {"head": [270, 480], "right_wrist": [180, 320]}
        terminal = wait_for_terminal(client, motion["id"])
        assert terminal == dict(id=motion["id"], status="completed", code="completed")
        assert client.get(OBS).json()["motion"] == terminal
        assert client.get("/api/state").json()["motion"] == terminal
        assert client.get(OBS + "/motion/unknown").status_code == 404
        assert arm.commands == 1 and arm.step_index == 2


def test_conflict_and_invalid_input_do_not_displace_pending_work():
    arm = QueuedArm()
    with TestClient(create_cockpit_app(adapter=arm)) as client:
        first = client.post(OBS + "/polar_step", json=JOG).json()["motion"]
        busy = client.post(OBS + "/polar_step", json=dict(JOG, if_idle=True))
        assert busy.status_code == 409
        assert busy.json()["motion"]["code"] == "busy"
        assert receipt(client, busy.json()["motion"]["id"]) == busy.json()["motion"]
        malformed = client.post(OBS + "/polar_step", json=dict(JOG, x_norm=2))
        assert malformed.status_code == 400
        assert malformed.json()["motion"]["code"] == "invalid_action"
        setting = client.post(OBS + "/action", json=dict(action="set_scale", value="micro"))
        assert setting.json()["motion"]["status"] == "completed"
        assert client.get(OBS).json()["motion"] == first
        assert receipt(client, first["id"]) == first and arm.commands == 1
        stopped = client.post(OBS + "/action", json=dict(action="e_hold", if_idle=True))
        expected = dict(id=first["id"], status="interrupted", code="interrupted")
        assert stopped.json()["motion"] == expected
        assert receipt(client, first["id"]) == expected
        assert arm._e_hold and arm.remaining == 0
        assert client.post(OBS + "/polar_step", json=JOG).json()["motion"]["code"] == "held"
        assert receipt(client, first["id"]) == expected


@pytest.mark.parametrize(
    "command,data",
    [
        ("action", {"action": "reset"}),
        ("action", {"action": "toggle_click_steer"}),
        ("action", {"action": "e_hold", "value": False}),
        ("srl", {"command": "up 0.2; reset"}),
        ("srl", {"command": "up 0.2; steer on"}),
        ("srl", {"command": "up 0.2; click 480 0"}),
        ("polar_step", dict(JOG, timeout_s=0)),
        ("polar_step", dict(JOG, if_idle="yes")),
    ],
)
def test_robot_api_rejects_entire_invalid_batch(command, data):
    arm = QueuedArm()
    with TestClient(create_cockpit_app(adapter=arm)) as client:
        reply = client.post(OBS + "/" + command, json=data)
        assert reply.status_code == 400
        assert reply.json()["motion"]["status"] == "rejected" and "secret" not in reply.text
        assert arm.step_index == arm.commands == 0


@pytest.mark.parametrize(
    "exc,status,code",
    [
        (RuntimeError("RoboTwin could not plan the requested tool pose secret"), "failed", "planning_failed"),
        (RuntimeError("LIBERO episode ended secret"), "failed", "episode_ended"),
        (TimeoutError("secret"), "timeout", "timeout"),
        (OSError("secret"), "failed", "execution_failed"),
    ],
)
def test_worker_exception_is_filtered_and_recorded(monkeypatch, exc, status, code):
    arm = QueuedArm()

    def fail(**kwargs):
        raise exc

    monkeypatch.setattr(arm, "polar_step", fail)
    with TestClient(create_cockpit_app(adapter=arm)) as client:
        reply = client.post(OBS + "/polar_step", json=JOG)
        assert reply.status_code == 400 and "secret" not in reply.text
        motion = reply.json()["motion"]
        assert motion == dict(id=motion["id"], status=status, code=code)
        assert receipt(client, motion["id"]) == motion
        assert client.get(OBS).json()["motion"] == motion


def test_planning_error_on_later_tick_stops_tail():
    arm = QueuedArm()
    arm.failure = RuntimeError("RoboTwin could not plan the requested tool pose secret")
    with TestClient(create_cockpit_app(adapter=arm)) as client:
        first = client.post(OBS + "/polar_step", json=JOG).json()["motion"]
        motion = wait_for_terminal(client, first["id"])
        assert motion == dict(id=first["id"], status="failed", code="planning_failed")
        assert arm._e_hold and not arm.remaining
        assert "secret" not in client.get(OBS).text


def test_execution_deadline_holds_and_cannot_become_completed(monkeypatch):
    now = [10.0]
    monkeypatch.setattr(motion_status, "time", SimpleNamespace(monotonic=lambda: now[0]))
    arm = QueuedArm()
    with TestClient(create_cockpit_app(adapter=arm)) as client:
        first = client.post(OBS + "/polar_step", json=dict(JOG, timeout_s=0.1)).json()["motion"]
        assert first["status"] == "running"
        now[0] += 1
        terminal = wait_for_terminal(client, first["id"])
        assert terminal == dict(id=first["id"], status="timeout", code="timeout")
        assert arm._e_hold and not arm.remaining
        client.post("/api/action", json={"action": "e_hold", "value": False})
        assert receipt(client, first["id"]) == terminal


def test_agent_receipt_tracks_queue_and_stale_callbacks_are_ignored():
    controller = CockpitController(QueuedArm())
    history = controller.motions
    previous = history.begin()
    current = history.begin()
    assert history.get(previous)["status"] == "interrupted"
    history.fail(previous, RuntimeError("private"))
    arm = controller.adapter
    result = arm.polar_step("reach_lateral", 0, 0.5)
    history.ack(current, result, arm.rtc_status())
    asyncio.run(controller.advance_async(display=False))
    assert history.get()["status"] == "running"
    asyncio.run(controller.advance_async(display=False))
    assert history.get(current)["status"] == "completed"
    assert history.get(previous)["status"] == "interrupted"
    for _ in range(128):
        history.control()
    assert history.get(current) is None


def test_measured_click_outcome_only_exports_allowed_fields():
    controller = CockpitController(QueuedArm())
    controller.last_click_result = dict(goal_error_m=0.002, world_target_m=[1, 2, 3], score="secret")
    packet = robot_packet(controller.feedback())
    assert packet["last_click_result"] == {"goal_error_m": 0.002}


@pytest.mark.parametrize("mode", ["e_hold", "dry_run", "disarm"])
def test_disabled_srl_never_queues_dormant_steps(mode, monkeypatch):
    from unittest.mock import Mock

    arm = QueuedArm()
    send = Mock(side_effect=AssertionError("queued while disabled"))
    monkeypatch.setattr(arm, "execute_srl", send)
    with TestClient(create_cockpit_app(adapter=arm)) as client:
        client.post("/api/action", json={"action": mode})
        reply = client.post(OBS + "/srl", json={"command": "up 1"})
        assert reply.json()["motion"]["status"] == "rejected"
        assert not reply.json()["results"]["ok"]
        send.assert_not_called()


def test_mcp_validates_all_operands_and_cannot_release_hold(monkeypatch):
    import json
    from unittest.mock import Mock
    from freefall.sim import mcp_tools

    class Tools:
        def tool(self):
            def bind(fn):
                setattr(self, fn.__name__, fn)
                return fn

            return bind

    arm = QueuedArm()
    controller = CockpitController(arm, realtime=False)
    tools = Tools()
    mcp_tools.register_sim_tools(tools, {"controller": controller})
    monkeypatch.setattr(arm, "get_frames", lambda **kwargs: {})
    monkeypatch.setattr(mcp_tools, "render_cockpit_composite", lambda *args, **kwargs: b"image")
    factory = Mock(side_effect=AssertionError("unexpected adapter switch"))
    monkeypatch.setattr(mcp_tools, "create_adapter", factory)
    reset = Mock(side_effect=AssertionError("unexpected reset"))
    monkeypatch.setattr(arm, "reset", reset)

    async def invoke(tool, *args, **kwargs):
        text, frame = await tool(*args, **kwargs)
        assert frame.mimeType == "image/jpeg" and "secret" not in text.text
        return json.loads(text.text)

    async def run():
        for tool, args in [
            (tools.sim_click_steer, ("head", 480, 0)),
            (tools.sim_polar_step, ("reach_lateral", -2, 0)),
            (tools.sim_srl, ("up 0.1; reset",)),
            (tools.sim_srl, ("up 0.1; click 4 -1",)),
            (tools.sim_action, ("reset",)),
            (tools.sim_action, ("place_bin",)),
            (tools.sim_switch_benchmark, ("libero", None, "remote", "https://invalid.example")),
        ]:
            reply = await invoke(tool, *args)
            assert reply["motion"]["status"] == "rejected" and not reply["result"]["ok"]
        assert (await invoke(tools.sim_action, "e_hold"))["state"]["e_hold"]
        for tool, args in [
            (tools.sim_action, ("toggle_e_hold",)),
            (tools.sim_action, ("e_hold", "false")),
            (tools.sim_reset, ()),
            (tools.sim_switch_benchmark, ("libero",)),
        ]:
            reply = await invoke(tool, *args)
            assert reply["state"]["e_hold"] and reply["motion"]["status"] == "rejected"
        assert arm.commands == arm.step_index == 0
        factory.assert_not_called()
        reset.assert_not_called()

    asyncio.run(run())


def test_delayed_failure_cannot_hold_a_newer_command():
    arm = QueuedArm()
    controller = CockpitController(arm)
    old = controller.motions.begin()
    current = controller.motions.begin()
    controller._fail_motion(old, TimeoutError())
    assert controller.motions.active == current and not arm._e_hold
