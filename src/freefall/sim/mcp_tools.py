"""MCP tools isolated to simulator actions."""

import base64
import json
from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent
from .action_validation import validate_pad, validate_robot_srl, validate_screen_action
from .adapters.registry import create_adapter
from .cockpit_server import CockpitController
from .compositor import render_cockpit_composite
from .observation import execution_feedback, robot_state


def register_sim_tools(mcp_server, adapter_holder):
    controller = adapter_holder["controller"]

    def observation(result=None, state=None):
        adapter = controller.adapter
        try:
            state = state or adapter.get_robot_state()
            data = render_cockpit_composite(
                state, adapter.get_frames(include_arrays=False), controller.layout, robot_view=True
            )
            payload = {"state": robot_state(state), "result": execution_feedback(result)}
            if motion := controller.motions.get():
                payload["motion"] = motion
            return [
                TextContent(type="text", text=json.dumps(payload, allow_nan=False)),
                ImageContent(type="image", data=base64.b64encode(data).decode(), mimeType="image/jpeg"),
            ]
        except Exception:
            raise RuntimeError("Robot feedback unavailable") from None

    def execute(operation):
        # MCP has no cockpit tick loop. Its native adapter executes synchronously.
        motion_id = controller.motions.begin()
        state = None
        try:
            result = operation()
            controller.check_motion_timeout()
            state = controller.adapter.get_robot_state()
            controller.motions.ack(motion_id, result, controller.adapter.rtc_status(), state=state)
        except Exception as exc:
            controller._fail_motion(motion_id, exc)
            result = {"ok": False}
            state = None
        return observation(result, state)

    def check_episode_control():
        # Lifecycle tools must never be an alternate route to release a stop,
        # re-arm a disabled adapter or silently exit dry run.
        adapter = controller.adapter
        state = adapter.get_robot_state()
        if (
            state.e_hold
            or not state.armed
            or state.dry_run
            or not state.click_to_steer
            or adapter.rtc_status()["queue_depth"]
        ):
            raise ValueError("Operator intervention required")

    @mcp_server.tool()
    async def sim_observe():
        async with controller.lock:
            return observation()

    @mcp_server.tool()
    async def sim_click_steer(camera: str, u: float, v: float, arm: str | None = None, direct: bool = True):
        def click():
            args = dict(camera=camera, u=u, v=v, arm=arm, direct=direct)
            validate_screen_action("click_steer", args, controller.camera_shapes())
            return controller.adapter.click_steer(**args)

        async with controller.lock:
            return execute(click)

    @mcp_server.tool()
    async def sim_polar_step(pad: str, x_norm: float, y_norm: float, arm: str | None = None):
        def jog():
            args = dict(pad=pad, x_norm=x_norm, y_norm=y_norm, arm=arm)
            validate_pad(args)
            return controller.adapter.polar_step(**args)

        async with controller.lock:
            return execute(jog)

    @mcp_server.tool()
    async def sim_srl(command: str):
        def run():
            validate_robot_srl(command, controller.camera_shapes)
            return controller.execute_srl(command)

        async with controller.lock:
            return execute(run)

    @mcp_server.tool()
    async def sim_action(action: str, value: str | None = None):
        async with controller.lock:
            return execute(lambda: controller.robot_action(action, value))

    @mcp_server.tool()
    async def sim_reset(seed: int | None = None, task_name: str | None = None):
        def reset():
            check_episode_control()
            controller.adapter.reset(seed, task_name)

        async with controller.lock:
            return execute(reset)

    @mcp_server.tool()
    async def sim_switch_benchmark(
        benchmark: str, task: str | None = None, backend: str = "real", remote_url: str | None = None
    ):
        def switch():
            check_episode_control()
            configured_url = adapter_holder.get("remote_url")
            if remote_url and remote_url != configured_url:
                raise ValueError("Configure the worker address at startup")
            new = create_adapter(benchmark, task, backend, remote_url=configured_url if backend == "remote" else None)
            try:
                new.set_realtime_stream(False)
            except Exception:
                new.close()
                raise
            old = controller.adapter
            controller.adapter = new
            old.close()

        async with controller.lock:
            return execute(switch)


def build_sim_mcp(benchmark="robodojo", backend="real", *, task=None, sim_python=None, remote_url=None, **kwargs):
    server = FastMCP("AnyRUA", **kwargs)
    controller = CockpitController(create_adapter(benchmark, task, backend, sim_python, remote_url), realtime=False)
    register_sim_tools(server, {"controller": controller, "remote_url": remote_url})
    return server
