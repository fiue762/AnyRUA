"""Time a reproducible motion sequence in a fresh local AnyRUA simulator."""

import argparse
import asyncio
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import httpx
import websockets


def commands(u, v, shift):
    yield "approach", "click_steer", dict(camera="head", u=u, v=v)
    for x, y in [(-1, 0), (0, -1), (1, 0), (0, 1)] * 2:
        yield "square", "polar_step", dict(pad="reach_lateral", x_norm=x, y_norm=y)
    for delta in [shift, 0] * 3:
        yield "click", "click_steer", dict(camera="head", u=u + delta, v=v)
    yield "scale", "action", dict(action="set_scale", value="micro")
    for x, y in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        yield "micro", "polar_step", dict(pad="reach_lateral", x_norm=x, y_norm=y)


def check_scene(packet):
    state = packet["state"]
    if not state["backend"].startswith("real-") or state["benchmark"] not in ("libero", "robotwin", "robodojo"):
        raise RuntimeError("Use a native AnyRUA simulation")
    if packet["rtc"]["queue_depth"] or packet["agent"]["status"] == "running" or packet["perf"]["pad_buffered"]:
        raise RuntimeError("Use an idle cockpit without other controllers")
    if not state["armed"] or state["e_hold"] or state["dry_run"] or not state["click_to_steer"]:
        raise RuntimeError("The simulator is not accepting motion")
    if state["step_scale"] != "med":
        raise RuntimeError("Start with a fresh scene at the 6 cm step scale")


def summarize(label, method, body, start, frames, t0, ack):
    end = frames[-1][1]
    side = end["state"]["active_arm"]

    def xyz(state):
        return [x * 1000 for x in state["arms"][side]["eef_pos"]]

    initial = xyz(start)
    rows = [
        dict(ms=(at - t0) * 1000, tick=p["state"]["step_index"], tcp_mm=xyz(p["state"]), q=p["rtc"]["queue_depth"])
        for at, p in frames
    ]
    moved = next((r["ms"] for r in rows if math.dist(r["tcp_mm"], initial) >= 0.05), None)
    if label != "scale" and moved is None:
        raise RuntimeError(f"No measurable motion during {label}. Check the selected pixels and the reachable area.")
    error = None
    if method == "click_steer":
        error = 1000 * end["last_click_result"]["goal_error_m"]
    elif method == "polar_step":
        error = end["state"]["meta"]["jog"]["error_mm"]
    return dict(
        label=label,
        method=method,
        body=body,
        arm=side,
        start_mm=initial,
        ack_ms=(ack - t0) * 1000,
        first_ms=rows[0]["ms"],
        moved_ms=moved,
        complete_ms=rows[-1]["ms"],
        error_mm=error,
        profile=end["state"]["meta"].get("profile"),
        cuda_display=end["state"]["meta"].get("cuda_display"),
        rows=rows,
        perf=end["perf"],
    )


def motion_summary(trials):
    """Exclude initial approach, scale changes and duplicate stationary reports."""
    moves = [t for t in trials if t["label"] in ("square", "click", "micro")]
    gaps = sorted(b["ms"] - a["ms"] for t in moves for a, b in zip(t["rows"], t["rows"][1:]) if b["tick"] > a["tick"])
    return dict(
        motions=len(moves),
        mean_first_motion_ms=mean(t["moved_ms"] for t in moves),
        mean_finish_ms=mean(t["complete_ms"] for t in moves),
        max_error_mm=max(t["error_mm"] for t in moves),
        intervals=len(gaps),
        median_gap_ms=median(gaps) if gaps else None,
        p95_gap_ms=gaps[math.ceil(0.95 * len(gaps)) - 1] if gaps else None,
    )


def pose_summary(trials):
    """Count arrivals, including separate physics samples within one camera tick."""
    moves = [t for t in trials if t["label"] in ("square", "click", "micro")]
    first = []
    gaps = []
    for t in moves:
        trace = t.get("poses", [])
        gaps.extend(b["ms"] - a["ms"] for a, b in zip(trace, trace[1:]))
        moved = next((r["ms"] for r in trace if math.dist(r["tcp_mm"], t["start_mm"]) >= 0.05), None)
        if moved is not None:
            first.append(moved)
    gaps.sort()
    return dict(
        motions_with_movement=len(first),
        mean_first_motion_ms=mean(first) if first else None,
        intervals=len(gaps),
        median_gap_ms=median(gaps) if gaps else None,
        p95_gap_ms=gaps[math.ceil(0.95 * len(gaps)) - 1] if gaps else None,
    )


async def measure(args):
    host = f"127.0.0.1:{args.port}"
    async with (
        httpx.AsyncClient(base_url=f"http://{host}", trust_env=False, timeout=60) as client,
        websockets.connect(f"ws://{host}/ws/cockpit", max_size=8_000_000) as ws,
    ):
        # Timestamp arrivals while the HTTP response is still in flight.
        packets = asyncio.Queue()

        async def receive():
            try:
                async for message in ws:
                    at = perf_counter()
                    packet = json.loads(message)
                    packet.pop("frames", None)
                    packets.put_nowait((at, packet))
            finally:
                packets.put_nowait((None, None))

        async def next_packet():
            at, packet = await packets.get()
            if packet is None:
                raise RuntimeError("Cockpit socket closed")
            return at, packet

        poses = []

        async def receive_poses(socket):
            async for message in socket:
                poses.append((perf_counter(), json.loads(message)))

        pose_socket = pose_reader = None
        reader = asyncio.create_task(receive())
        try:
            _, current = await asyncio.wait_for(next_packet(), timeout=60)
            check_scene(current)
            if current["perf"].get("pose_stream"):
                pose_socket = await websockets.connect(f"ws://{host}/ws/pose")
                pose_reader = asyncio.create_task(receive_poses(pose_socket))
            state = current["state"]
            result = dict(task=state["task_name"], benchmark=state["benchmark"], trials=[])
            for label, method, body in commands(args.u, args.v, args.shift):
                await asyncio.sleep(0.06)
                poses.clear()
                t0 = perf_counter()
                response = await client.post("/api/" + method, json=body)
                ack = perf_counter()
                response.raise_for_status()
                data = response.json()
                if isinstance(data.get("result"), dict) and data["result"].get("ok") is False:
                    raise RuntimeError(f"{label} was rejected")
                chunk = data["rtc"]["active_chunk_id"]
                frames = []
                async with asyncio.timeout(90):
                    while True:
                        at, p = await next_packet()
                        if at < t0 or p["rtc"]["active_chunk_id"] != chunk:
                            continue
                        frames.append((at, p))
                        if not p["rtc"]["queue_depth"]:
                            break
                trial = summarize(label, method, body, current["state"], frames, t0, ack)
                if pose_reader:
                    # Only arrivals up to the complete camera snapshot count.
                    trial["poses"] = [
                        dict(
                            ms=(at - t0) * 1000, tick=p["tick"], tcp_mm=[v * 1000 for v in p["links"][trial["arm"]][-1]]
                        )
                        for at, p in poses
                        if t0 <= at <= frames[-1][0] and p["chunk"] == chunk
                    ]
                result["trials"].append(trial)
                current = frames[-1][1]
                print(f"{label:9} {trial['complete_ms']:7.1f} ms")
            if pose_reader:
                result["pose_summary"] = pose_summary(result["trials"])
            return result
        finally:
            if pose_socket:
                await pose_socket.close()
            if pose_reader:
                await asyncio.gather(pose_reader, return_exceptions=True)
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("u", type=float, help="Head-camera column of the starting approach")
    parser.add_argument("v", type=float, help="Head-camera row of the starting approach")
    parser.add_argument("shift", type=float, help="Horizontal pixel offset to the second approach")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.shift or not all(map(math.isfinite, (args.u, args.v, args.shift))):
        parser.error("Use finite coordinates and a nonzero offset")
    result = asyncio.run(measure(args))
    result["summary"] = motion_summary(result["trials"])
    print("Motion summary", json.dumps(result["summary"]))
    if "pose_summary" in result:
        print("Pose summary", json.dumps(result["pose_summary"]))
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    for label in ("square", "click", "micro"):
        group = [r for r in result["trials"] if r["label"] == label]
        print(
            label,
            "mean first movement / finish (ms)",
            *(round(mean(r[k] for r in group), 1) for k in ("moved_ms", "complete_ms")),
        )


if __name__ == "__main__":
    main()
