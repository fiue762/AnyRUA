"""Turn-level checks from camera and measured robot feedback only."""

import pytest

from freefall.sim.skydive_bridge import SimNormalizedProvider
from freefall.sim.turn_feedback import TurnFeedback


def readings(*, x=55, z=120, change=(0, 0, 0), **extra):
    return {
        "active_arm": "left",
        "arms": {"left": {"tcp_mm": [x, 0, z]}},
        "measured_delta_mm": {"left": list(change)},
        **extra,
    }


def test_surface_memory_follows_the_same_arm_only():
    memory = TurnFeedback()
    assert memory.accept("click 234 361")
    frame = readings(surface_gap_mm=62.1, change=(0, 0, -43))
    memory.observe(frame)
    assert frame["last_surface"]["tool_minus_surface_z_cm"] == 6.21
    assert memory.accept("l down 2")
    next_frame = readings(z=100, change=(0, 0, -20))
    memory.observe(next_frame)
    assert next_frame["last_surface"]["tool_minus_surface_z_cm"] == 4.21
    assert "stopped_short" not in next_frame
    assert memory.accept("press g")
    grip = readings(x=58, z=100)
    memory.observe(grip)
    assert grip["last_surface"]["xy_travel_since_click_cm"] == 0.3
    other_arm = readings(active_arm="right")
    memory.observe(other_arm)
    assert "last_surface" not in other_arm
    frame = readings()
    memory.observe(frame)
    assert "last_surface" not in frame


def test_shortfall_is_along_requested_motion_and_blocks_repeated_push():
    memory = TurnFeedback()
    assert memory.accept("l down 2.7")
    frame = readings(change=(9, 0, -3))
    memory.observe(frame)
    assert frame["stopped_short"]["shortfall_mm"] == 24
    assert not memory.accept("left down 1")
    assert memory.recovery == "wait 100"
    retry = readings()
    memory.observe(retry)
    assert "input_error" in retry
    assert not memory.accept("l down 0.1")
    assert memory.recovery == "wait 100"
    assert memory.accept("press v")
    memory.observe(readings())
    assert not memory.accept("l down 1.7")
    assert memory.accept("r up 2")
    memory.observe(readings(measured_delta_mm={"left": [0, 0, 0], "right": [0, 0, 20]}))
    assert not memory.accept("l down 0.8")
    assert memory.accept("l up 0.8")
    memory.observe(readings(change=(0, 0, 8)))
    assert memory.accept("l down 0.8")


def test_no_block_for_rounding_or_rotation_and_no_synthetic_motion():
    memory = TurnFeedback()
    assert memory.accept("l down 1.1")
    frame = readings(change=(0, 0, -10))
    memory.observe(frame)
    assert "blocked_srl_directions" not in frame
    assert memory.accept("l yaw 2")
    memory.observe(readings())
    assert memory.accept("l yaw 2")
    assert TurnFeedback().accept("l down 1.1")


def test_failed_click_has_no_reference_and_unchanged_grip_is_rejected():
    memory = TurnFeedback()
    memory.accept("click 334 218")
    frame = readings(surface_gap_mm=45, motion={"status": "failed"})
    memory.observe(frame)
    assert "last_surface" not in frame
    assert not memory.accept("click 334 218")
    assert memory.accept("press g")
    memory.observe(readings())
    assert not memory.accept("press g")
    assert memory.accept("press v")


@pytest.mark.parametrize("prefix", ["SRL ", "srl: ", ""])
def test_srl_label_preserves_all_model_operands(prefix):
    assert SimNormalizedProvider.normalize(prefix + "l down 6.21 yaw -1") == 'type "l down 6.21 yaw -1"'
    assert not SimNormalizedProvider.normalize(prefix + "l down 1; press g").startswith("type ")


def test_agent_reviews_short_motion_before_executing_a_second_push():
    import asyncio
    import json

    from sim_support.sandbox_base import SandboxSimAdapter
    from freefall.sim.cockpit_server import CockpitController
    from freefall.sim.skydive_bridge import RESISTANCE_PROMPT, SimFrameSource

    captured = []
    replies = iter(["SRL r down 2.75", "r down 2", 'done "Unable to verify"'])

    class Provider:
        name = "test"

        async def stream(self, messages, **kwargs):
            captured.append(messages)
            yield next(replies)

    async def session(adapter):
        controller = CockpitController(adapter, realtime=False)
        frame = SimFrameSource(controller).newest()
        bridge = SimNormalizedProvider(Provider(), controller, "move")
        results = []
        for _ in range(3):
            # The stub robot stays still, irrespective of the command returned.
            results.extend([part.strip() async for part in bridge.stream([], images=[frame])])
        return results

    adapter = SandboxSimAdapter("robotwin")
    try:
        assert asyncio.run(session(adapter)) == ['type "r down 2.75"', "wait 100", 'done "Unable to verify"']
        assert captured[1][0].content == RESISTANCE_PROMPT.format(coordinate_space="1280x720 pixels")
        assert json.loads(captured[1][1].content)["stopped_short"]["shortfall_mm"] == 27.5
        assert "input_error" in json.loads(captured[2][1].content)
    finally:
        adapter.close()


def test_surface_guidance_is_independent_of_the_goal_and_preserves_model_choice():
    import asyncio
    import json
    from unittest.mock import Mock

    from sim_support.sandbox_base import SandboxSimAdapter
    from freefall.sim.cockpit_server import CockpitController
    from freefall.sim.skydive_bridge import SURFACE_PROMPT, SimFrameSource

    captured = []

    class Provider:
        name = "test"

        async def stream(self, messages, **kwargs):
            captured.append(messages)
            yield "r up 1.34"

    async def session(adapter):
        controller = CockpitController(adapter, realtime=False)
        frame = SimFrameSource(controller).newest()
        state = adapter.get_robot_state()
        state.last_command = "click"
        state.meta["control_source"] = "rgbd"
        state.active_arm = "right"
        adapter.get_robot_state = Mock(return_value=state)
        controller.last_click_result = dict(
            arm="right",
            remaining_delta_m=[0, 0, 0],
            world_target_m=[0, 0, state.arms["right"].eef_pos[2] - 0.058],
        )
        for goal in ("Touch the surface", "Move away"):
            bridge = SimNormalizedProvider(Provider(), controller, goal)
            lines = [line.strip() async for line in bridge.stream([], images=[frame])]
            assert lines == ['type "r up 1.34"']

    adapter = SandboxSimAdapter("robotwin")
    try:
        asyncio.run(session(adapter))
        for system, user in captured:
            assert system.content == SURFACE_PROMPT.format(coordinate_space="1280x720 pixels")
            assert json.loads(user.content)["last_surface"]["tool_minus_surface_z_cm"] == 5.8
    finally:
        adapter.close()


def test_failed_tracking_does_not_count_as_a_click_or_authorize_a_fallback():
    import asyncio
    import json
    from unittest.mock import Mock

    from sim_support.sandbox_base import SandboxSimAdapter
    from freefall.sim.cockpit_server import CockpitController
    from freefall.sim.skydive_bridge import SimFrameSource

    captured = []
    replies = iter(["track 210 352", "click 220 350"])

    class Provider:
        name = "test"

        async def stream(self, messages, **kwargs):
            captured.append(json.loads(messages[1].content))
            yield next(replies)

    async def session(adapter):
        controller = CockpitController(adapter, realtime=False)
        frame = SimFrameSource(controller).newest()
        bridge = SimNormalizedProvider(Provider(), controller, "move")
        bridge._resolve_motion = Mock(side_effect=["wait 100", "click 220 350"])
        results = []
        for _ in range(2):
            results.extend([line.strip() async for line in bridge.stream([], images=[frame])])
        return results

    adapter = SandboxSimAdapter("robotwin")
    try:
        assert asyncio.run(session(adapter)) == ["wait 100", "click 220 350"]
        assert "Tracking failed" in captured[1]["input_error"]
        assert "recent_requests" not in captured[1]
        assert "last_surface" not in captured[1]
    finally:
        adapter.close()
