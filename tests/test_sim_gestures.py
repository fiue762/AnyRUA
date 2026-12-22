"""Test one model turn, one gesture, and the camera pixels delivered to the adapter."""

import asyncio
import json
from unittest.mock import Mock

import pytest
from starlette.testclient import TestClient

from freefall.commands import LineParser
from freefall.sim.cockpit_server import CockpitController, create_cockpit_app
from freefall.sim.skydive_bridge import (
    SIM_SYSTEM_PROMPT,
    SimCommandSink,
    SimFrameSource,
    SimNormalizedProvider,
)
from sim_support.sandbox_base import SandboxSimAdapter


@pytest.mark.parametrize(
    "line,expected",
    [
        ("Tap(25,110)", "click 25 110"),
        ("DOUBLE-CLICK 45 120", "double 45 120"),
        ("double_tap (100, 180)", "double 100 180"),
        ("drag (200,180) -> (400,290)", "drag 200 180 400 290"),
        ("DRAG [200,180] → [400,290]", "drag 200 180 400 290"),
        ("drag 200 180 to 400 290", "drag 200 180 400 290"),
        ("grasp_lift", "press g"),
        ("GRASP LIFT", "press g"),
        ("release", "press v"),
        ("Triple-click", "press space"),
        ("drag_z (290,330) -> (290,275)", "drag_z 290 330 290 275"),
        ("do not release", "do not release"),
        ('done "do not click"', 'done "do not click"'),
    ],
)
def test_unambiguous_aliases(line, expected):
    assert SimNormalizedProvider.normalize(line) == expected


def test_system_prompt_is_internal():
    app = create_cockpit_app(adapter=SandboxSimAdapter("libero"))
    with TestClient(app) as client:
        html = client.get("/").text
        assert "gesture-open" not in html and "gesture-dialog" not in html
        assert "drag X1 Y1 X2 Y2" not in html
        assert client.get("/static/gestures.txt").status_code == 404


@pytest.mark.parametrize("space,units", [("norm1000", "0-1000 normalized grid"), ("pixels", "1280x720 pixels")])
def test_system_prompt_reaches_model_before_each_action(space, units):
    guide = SIM_SYSTEM_PROMPT.format(coordinate_space=units)
    assert "Drag never grasps or releases" in guide
    assert "drag X1 Y1 X2 Y2" in guide and "press g" in guide and "press v" in guide
    arm = SandboxSimAdapter("libero")
    try:
        controller = CockpitController(arm, realtime=False)
        for holding in (False, True):
            controller.last_pick_feedback = {"possible_hold": holding}
            _, messages = asyncio.run(turn(controller, "click scale_micro", space))
            assert [message.role for message in messages] == ["system", "user"]
            assert messages[0].content.startswith(guide)
            context = json.loads(messages[1].content)
            assert context["coordinate_space"] == units and context["task"] == "move"
            assert ("Possible payload." in messages[0].content) == holding
    finally:
        arm.close()


async def turn(controller, reply, space):
    captured = []

    class Provider:
        name = "test"
        coordinate_space = space

        async def stream(self, messages, **kwargs):
            captured.extend(messages)
            yield reply[:5]
            yield reply[5:] + "\n"

    source = SimFrameSource(controller)
    frame = source.newest()
    bridge = SimNormalizedProvider(Provider(), controller, "move")
    lines = [chunk async for chunk in bridge.stream([], images=[frame])]
    [cmd] = LineParser(width=1280, height=720, space=space).feed("".join(lines))
    return await SimCommandSink(controller, source).execute(cmd, frame), captured


@pytest.mark.parametrize(
    "space,reply,expected",
    [
        ("pixels", "drag 272 230 -> 656 374", (320, 202.5, 800, 405)),
        ("norm1000", "drag 200 300 500 500", (300, 182.8125, 780, 385.3125)),
    ],
)
def test_single_action_from_scaled_preview(space, reply, expected):
    arm = SandboxSimAdapter("libero")
    try:
        arm.drag_move = Mock(return_value={"ok": True})
        arm.drag_pick_place = Mock(side_effect=AssertionError("unexpected automatic transfer"))
        arm.execute_macro = Mock()
        controller = CockpitController(arm, realtime=False)
        controller.camera_shapes = Mock(return_value={"head": (540, 960)})
        res, _ = asyncio.run(turn(controller, reply + "\npress v", space))
        assert res.injected
        arm.drag_move.assert_called_once_with(camera="head", **dict(zip(("u1", "v1", "u2", "v2"), expected)))
        arm.execute_macro.assert_not_called()
        assert controller.motions.get()["status"] == "completed"
        _, messages = asyncio.run(turn(controller, "click scale_micro", space))
        context = json.loads(messages[1].content)
        assert context["motion"] == {"status": "completed", "code": "completed"}
        assert arm.get_state().step_scale_cm == pytest.approx(0.2)
    finally:
        arm.close()


def test_cross_camera_drag_requests_a_new_point_without_disguising_it_as_two_clicks():
    arm = SandboxSimAdapter("libero")
    try:
        arm.click_steer, arm.drag_move = Mock(), Mock()
        controller = CockpitController(arm, realtime=False)
        res, _ = asyncio.run(turn(controller, "drag 280 210 420 535", "pixels"))
        assert not res.injected and res.error == "invalid_action"
        arm.click_steer.assert_not_called()
        arm.drag_move.assert_not_called()
        _, messages = asyncio.run(turn(controller, "wait 1", "pixels"))
        assert json.loads(messages[1].content)["motion"] == {"status": "rejected", "code": "invalid_action"}
    finally:
        arm.close()


@pytest.mark.parametrize("value", [True, "12", -0.01, 480, None])
@pytest.mark.parametrize("command", ["drag_move", "drag_pick_place"])
def test_http_drag_checks_both_points_before_dispatch(value, command):
    arm = SandboxSimAdapter("libero")
    issue = Mock(return_value={"ok": True})
    setattr(arm, command, issue)
    with TestClient(create_cockpit_app(adapter=arm)) as client:
        payload = dict(camera="head", u1=24, v1=132, u2=value, v2=150)
        response = client.post("/api/observation/" + command, json=payload)
        assert response.status_code == 400 and response.json()["motion"]["code"] == "invalid_action"
        issue.assert_not_called()
        payload["u2"] = 221.25
        response = client.post("/api/observation/" + command, json=payload)
        assert response.json()["motion"]["status"] == "completed"
        issue.assert_called_once_with(**payload)


@pytest.mark.parametrize(
    "reply,macro", [("press g", "grasp"), ("grasp_lift", "grasp"), ("press v", "release"), ("triple click", "close")]
)
def test_model_grip_without_automatic_motion(reply, macro):
    arm = SandboxSimAdapter("libero")
    try:
        arm.execute_macro = Mock(return_value={"ok": True})
        arm.drag_move = Mock(side_effect=AssertionError("unexpected move"))
        controller = CockpitController(arm, realtime=False)
        res, _ = asyncio.run(turn(controller, reply, "pixels"))
        assert res.injected
        arm.execute_macro.assert_called_once_with(macro)
    finally:
        arm.close()


def test_model_z_drag_is_scoped_to_one_frame():
    arm = SandboxSimAdapter("libero")
    try:
        arm.drag_move = Mock(return_value={"ok": True})
        arm.execute_macro = Mock(side_effect=AssertionError("unexpected grip"))
        controller = CockpitController(arm, realtime=False)
        controller.camera_shapes = Mock(return_value={"head": (540, 960)})
        coords = "272 230 272 302"
        for verb, axis in [("drag_z", {"axis": "z"}), ("drag", {})]:
            res, _ = asyncio.run(turn(controller, f"{verb} {coords}", "pixels"))
            assert res.injected
            arm.drag_move.assert_called_once_with(camera="head", u1=320, v1=202.5, u2=320, v2=303.75, **axis)
            arm.drag_move.reset_mock()
    finally:
        arm.close()


def test_model_remembers_only_its_own_recent_gesture_requests():
    captured = []
    replies = [
        "click 220 410",
        "drag_z 300 310 300 370",
        "press g",
        "drag 240 340 370 400",
        "press v",
        "l up 1.29",
        "press w",
        'type "unknown private reply"',
        'done "stopping"',
    ]

    class Provider:
        name = "test"
        coordinate_space = "norm1000"

        async def stream(self, messages, **kwargs):
            captured.append(json.loads(messages[-1].content))
            yield replies[len(captured) - 1] + "\n"

    async def exercise():
        controller = CockpitController(arm, realtime=False)
        controller.agent_state["action_log"] = ["private operator log"]
        frame = SimFrameSource(controller).newest()
        provider = Provider()
        bridge = SimNormalizedProvider(provider, controller, "move")
        for _ in replies:
            [chunk async for chunk in bridge.stream([], images=[frame])]
        other = SimNormalizedProvider(provider, controller, "next task")
        provider.stream = Mock(return_value=empty_stream())
        [chunk async for chunk in other.stream([], images=[frame])]
        assert "recent_requests" not in json.loads(provider.stream.call_args.args[0][-1].content)

    async def empty_stream():
        yield "wait 200\n"

    arm = SandboxSimAdapter("libero")
    try:
        asyncio.run(exercise())
        assert "recent_requests" not in captured[0]
        assert "measured_delta_mm" not in captured[0]
        assert captured[1]["measured_delta_mm"]["right"] == [0, 0, 0]
        assert "input_error" in captured[-1]
        assert captured[2]["recent_requests"] == replies[:2]
        assert captured[-1]["recent_requests"] == replies[1:7]
        assert "private" not in json.dumps(captured)
        assert captured[1]["z_units_per_mm"] == pytest.approx(1.78)
    finally:
        arm.close()


def test_surface_gap_requires_a_finished_rgbd_click():
    from freefall.sim.skydive_bridge import build_sim_turn_context

    arm = SandboxSimAdapter("libero")
    try:
        controller = CockpitController(arm, realtime=False)
        state = arm.get_state()
        side = state.active_arm
        state.last_command = "click"
        state.meta["control_source"] = "rgbd"
        click = dict(arm=side, remaining_delta_m=[0, 0, 0], world_target_m=[0, 0, state.arms[side].eef_pos[2] - 0.06])

        def context():
            return json.loads(build_sim_turn_context(state, controller.layout, "move", click=click))

        assert context()["surface_gap_mm"] == 60.0
        click["motion_pending"] = True
        assert "surface_gap_mm" not in context()
        click["motion_pending"] = False
        state.meta["control_source"] = "unavailable"
        assert "surface_gap_mm" not in context()
    finally:
        arm.close()


@pytest.mark.parametrize("command", ["l down 3.16", "r fwd 1.25 left 2 yaw -3.4"])
def test_model_supplies_srl_operands_verbatim(command):
    arm = SandboxSimAdapter("robotwin")
    try:
        c = CockpitController(arm, realtime=False)
        c.execute_srl = Mock(return_value={"ok": True, "steps": 1})
        result, messages = asyncio.run(turn(c, command, "norm1000"))
        assert result.injected
        c.execute_srl.assert_called_once_with(command)
        assert c.agent_state["last_srl"] == command
        assert command not in messages[0].content
        assert "When to use SRL" in messages[0].content
    finally:
        arm.close()


@pytest.mark.parametrize("script", ["up 1", "r down 1; r grasp", "l grasp", "r click head 30 30", "r up nan"])
def test_agent_never_fills_in_or_expands_srl(script):
    arm = SandboxSimAdapter("robotwin")
    try:
        c = CockpitController(arm, realtime=False)
        c.execute_srl = Mock()
        asyncio.run(turn(c, f'type "{script}"', "pixels"))
        c.execute_srl.assert_not_called()
    finally:
        arm.close()


def test_rgb_points_ignore_other_cameras_and_empty_or_damaged_frames():
    from io import BytesIO

    from PIL import Image
    from freefall.sim.compositor import CockpitLayout
    from freefall.sim.rgb_points import head_rgb_points

    head = CockpitLayout().head_cam
    canvas = Image.new("RGB", (1280, 720), "#929292")
    canvas.paste("#ee3399", (100, 540, 155, 580))
    data = BytesIO()
    canvas.save(data, "JPEG")
    assert head_rgb_points(data.getvalue(), head) == []
    assert head_rgb_points(b"partial", head) == []
    canvas.paste("#ee3399", (100, 200, 155, 240))
    data = BytesIO()
    canvas.save(data, "JPEG")
    [(x, y, red, green, blue)] = head_rgb_points(data.getvalue(), head)
    assert 100 <= x < 155 and 200 <= y < 240
    assert red > blue > green


def test_reported_displacement_uses_measured_pose_not_the_requested_step():
    from freefall.sim.skydive_bridge import build_sim_turn_context
    from freefall.sim.compositor import CockpitLayout

    arm = SandboxSimAdapter("robotwin")
    try:
        state = arm.get_state()
        layout = CockpitLayout()
        current = json.loads(build_sim_turn_context(state, layout, "move"))
        previous = {name: entry["tcp_mm"] for name, entry in current["arms"].items()}
        previous["left"][2] += 17
        context = json.loads(
            build_sim_turn_context(
                state,
                layout,
                "move",
                previous_tcp_mm=previous,
                recent=["l down 3"],
                motion={"status": "failed", "code": "planning_failed"},
            )
        )
        assert context["measured_delta_mm"] == {"left": [0, 0, -17], "right": [0, 0, 0]}
        assert context["motion"]["code"] == "planning_failed"
    finally:
        arm.close()


def test_raw_srl_batch_never_executes_the_first_clause():
    arm = SandboxSimAdapter("robotwin")
    try:
        c = CockpitController(arm, realtime=False)
        c.execute_srl = Mock()
        asyncio.run(turn(c, "l up 1; press g", "pixels"))
        c.execute_srl.assert_not_called()
    finally:
        arm.close()
