"""Standard-library HTTP and newline JSON simulation worker."""

from __future__ import annotations
import argparse
import os
import base64
import io
import zlib
from contextlib import redirect_stdout
import numpy as np
from PIL import Image
from ..types import CameraFrame
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

METHODS = {
    "set_realtime_stream",
    "double_pick",
    "drag_move",
    "drag_pick_place",
    "step_rtc_tick",
    "stream_tick",
    "command_sample",
    "step_idle_physics",
    "rtc_status",
    "reset",
    "get_frames",
    "get_state",
    "evaluate_episode",
    "get_robot_state",
    "click_steer",
    "polar_step",
    "delta_move",
    "execute_macro",
    "execute_srl",
    "set_active_arm",
    "set_step_scale",
    "set_armed",
    "set_dry_run",
    "set_e_hold",
    "set_click_to_steer",
    "set_show_segmentation",
}


def _jpeg(rgb, quality):
    # Camera crops often retain the alpha stride of the original RGBA image.
    # Convert that view without a Python strided copy when OpenCV is present.
    if quality == 65 or not rgb.flags.c_contiguous:
        try:
            import cv2
        except ImportError:
            pass
        else:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:
                return base64.b64encode(encoded).decode("ascii")
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def encode_frame(frame, include_arrays=True):
    result = dict(
        name=frame.name,
        rgb_jpeg_b64=_jpeg(frame.rgb, 88 if include_arrays else 65),
        calibration=frame.calibration.to_dict(),
        timestamp_s=float(frame.timestamp_s),
    )
    for key, array, dtype in (("depth", frame.depth, np.float32), ("seg", frame.segmentation, np.int32)):
        result[key + "_shape"] = None if not include_arrays or array is None else list(array.shape)
        result[key + "_z_b64"] = (
            None
            if not include_arrays or array is None
            else base64.b64encode(zlib.compress(np.asarray(array, dtype=dtype).tobytes())).decode("ascii")
        )
    return result


def serialize(value, include_arrays=True):
    if isinstance(value, CameraFrame):
        return encode_frame(value, include_arrays=include_arrays)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {k: serialize(v, include_arrays=include_arrays) for k, v in value.items()}
    return value


def stream_tick(adapter, advance=True, idle=False, final=False, images=True, robot_view=False):
    """Return a consistent presentation sample with one RPC and one JPEG encode."""
    start = time.perf_counter()
    stepped = advance and adapter.step_rtc_tick()
    if advance and idle and not stepped:
        stepped = adapter.step_idle_physics()
    result = dict(stepped=bool(stepped), tick_ms=(time.perf_counter() - start) * 1000)
    if advance and not (stepped or final):
        return result
    if images:
        start = time.perf_counter()
        preview = getattr(adapter, "stream_rgb", None)
        rgb = preview() if callable(preview) else None
        if rgb is None:
            rgb = {name: frame.rgb for name, frame in adapter.get_frames(include_arrays=False).items()}
        result["render_ms"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        result["images"] = {name: _jpeg(image, 65) for name, image in rgb.items()}
        result["encode_ms"] = (time.perf_counter() - start) * 1000
    result["state"] = (adapter.get_robot_state() if robot_view else adapter.get_state()).to_dict()
    result["rtc"] = adapter.rtc_status()
    if getattr(adapter, "_last_visual_gesture", None):
        result["rtc"]["gesture"] = adapter._last_visual_gesture
    return result


def dispatch(adapter, request):
    try:
        method = request["method"]
        if method not in METHODS:
            raise ValueError("Unknown RPC method")
        params = dict(request.get("params", {}))
        if method == "command_sample":
            # Keep the action allowlist separate from control and lifecycle RPCs.
            command = params["command"]
            if command not in ("click_steer", "double_pick", "drag_move", "drag_pick_place", "polar_step"):
                raise ValueError("Unsupported stream command")
            start_step = adapter.step_index if hasattr(adapter, "step_index") else adapter.get_robot_state().step_index
            value = getattr(adapter, command)(**params["arguments"])
            sample = stream_tick(
                adapter, advance=False, images=params.get("images", True), robot_view=params.get("robot_view", False)
            )
            sample.update(result=serialize(value), start_step=start_step)
            return {"result": sample}
        if method == "stream_tick":
            return {"result": stream_tick(adapter, **params)}
        include_arrays = params.get("include_arrays", True) if method == "get_frames" else True
        result = serialize(getattr(adapter, method)(**params), include_arrays=include_arrays)
        if method == "get_state":
            result.setdefault("meta", {}).update(
                robot_state_v1=callable(getattr(adapter, "get_robot_state", None)),
                stream_tick_v1=True,
                command_sample_v1=True,
                pose_stream_v1=bool(
                    getattr(adapter, "_interactive", False) and callable(getattr(adapter, "_measured_links", None))
                ),
            )
        if method == "reset" or (method == "execute_macro" and params.get("macro") == "reset"):
            adapter._last_visual_gesture = None
        if method == "rtc_status" and getattr(adapter, "_last_visual_gesture", None):
            result["gesture"] = adapter._last_visual_gesture
        return {"result": result}
    except Exception as exc:
        return {"error": str(exc)}


def make_server(adapter, host="127.0.0.1", port=0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200 if self.path == "/health" else 404, {"ok": self.path == "/health"})

        def do_POST(self):
            if self.path != "/rpc":
                self.reply(404, {"error": "Not found"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size < 1000000:
                    raise ValueError("Invalid request size")
                request = json.loads(self.rfile.read(size))
                response = dispatch(adapter, request)
                self.reply(200, response)
            except (ValueError, TypeError) as exc:
                self.reply(400, {"error": str(exc)})

    return HTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--benchmark", default="robodojo")
    parser.add_argument("--task")
    parser.add_argument("--backend", choices=("real",), default="real")
    args = parser.parse_args()
    from .registry import create_adapter

    with redirect_stdout(sys.stderr):
        adapter = create_adapter(args.benchmark, task=args.task, backend=args.backend, allow_subprocess=False)
    try:
        if args.stdio:
            protocol = sys.stdout

            def send_pose(pose):
                print(json.dumps({"pose": pose}), file=protocol, flush=True)

            for line in sys.stdin:
                try:
                    request = json.loads(line)
                    if isinstance(request, dict) and request.pop("pose_stream", False):
                        adapter._pose_sink = send_pose
                    with redirect_stdout(sys.stderr):
                        response = dispatch(adapter, request)
                except ValueError as exc:
                    response = {"error": str(exc)}
                finally:
                    adapter._pose_sink = None
                print(json.dumps(response), flush=True)
        else:
            server = make_server(adapter, args.host, args.port)
            print(json.dumps({"port": server.server_port}), flush=True)
            try:
                server.serve_forever()
            finally:
                server.server_close()
    finally:
        adapter.close()


if __name__ == "__main__":
    if "--stdio" in sys.argv:
        # Keep native SDK diagnostics (including C writes to fd 1)
        # off the JSON-lines channel. Python prints use the duplicate.
        protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
        os.dup2(2, 1)
        with redirect_stdout(protocol):
            main()
    else:
        main()
