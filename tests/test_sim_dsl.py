import pytest
from freefall.sim.dsl import parse_srl, execute_srl_plan
from sim_support.sandbox_base import SandboxSimAdapter


@pytest.mark.parametrize(
    "text,kind",
    [
        ("drag head 509 217 -> 449 245", "drag"),
        ("drag (509, 217) -> (449, 245)", "drag"),
        ("click (509, 217)", "click"),
        ("pick (509, 217)", "double_pick"),
    ],
)
def test_parse(text, kind):
    assert parse_srl(text).steps[0].kind == kind


@pytest.mark.parametrize(
    "command",
    [
        "pick bottle",
        "place center",
        "stack block_1 on block_2",
        "l pick left_bottle",
        "drag soup can to basket",
        "bin",
        "place_bin",
        "scan",
        "segment on",
    ],
)
def test_no_scene_queries_even_after_valid_prefix(command):
    class NoActions:
        def execute_macro(self, *args):
            pytest.fail("Part of a rejected plan was executed")

    with pytest.raises(ValueError):
        execute_srl_plan(NoActions(), "r open; " + command)


def test_classic():
    plan = parse_srl("l open; l fwd 12 up 4; l grasp; l release")
    assert len(plan.steps) == 4
    assert plan.steps[1].dx_m == 0.12
    assert plan.steps[1].dz_m == 0.04


def test_execute():
    result = execute_srl_plan(SandboxSimAdapter(), "r open; home")
    assert result["ok"] and result["steps"] == 2


def test_visual_gesture_normalized_and_lazy():
    from freefall.sim.dsl import record_visual_gesture

    a = SandboxSimAdapter()
    h, w = a.get_frames()["head"].rgb.shape[:2]
    record_visual_gesture(a, "drag", -1, h / 2, w * 2, h)
    assert a._last_visual_gesture == dict(seq=1, kind="drag", u1=0.0, v1=0.5, u2=1.0, v2=1.0, label="")
    a._realtime_stream = True
    a._rt_ops = []
    execute_srl_plan(a, f"click {w / 2} {h / 2}; click 0 0")
    assert a._visual_gesture_seq == 1
    # Execute the deferred resolutions independently of the motion queue.
    pending = list(a._rt_ops)
    pending[0]["fn"]()
    assert a._last_visual_gesture["seq"] == 2
    assert a._last_visual_gesture["u1"] == 0.5
    pending[1]["fn"]()
    assert a._last_visual_gesture["seq"] == 3
    assert a._last_visual_gesture["u1"] == 0.0
    a.close()
