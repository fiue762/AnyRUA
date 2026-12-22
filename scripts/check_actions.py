"""Measure one visible approach and six small relative moves through the robot HTTP API."""

import argparse
import json
import math
from pathlib import Path
import time

import httpx

OBS = "/api/observation"


def observe(client):
    res = client.get(OBS)
    res.raise_for_status()
    packet = res.json()
    state = packet["state"]
    if not state["armed"] or state["e_hold"] or state["dry_run"] or packet["rtc"]["queue_depth"]:
        raise RuntimeError("Expected an armed, unoccupied simulator with motion enabled")
    return packet


def issue(client, path, **body):
    """Never resend an uncertain action. Poll its receipt without fetching images."""
    start = time.monotonic()
    response = client.post(f"{OBS}/{path}", json=dict(if_idle=True, **body))
    data = response.json()
    if "motion" not in data:
        raise RuntimeError(f"Missing receipt (HTTP {response.status_code})")
    receipt = data["motion"]
    motion_id = receipt["id"]
    while receipt["status"] == "running":
        if time.monotonic() - start > 65:
            raise TimeoutError(f"Check motion {motion_id} before sending another command")
        time.sleep(0.04)
        check = client.get(f"{OBS}/motion/{motion_id}")
        check.raise_for_status()
        receipt = check.json()["motion"]
        if receipt["id"] != motion_id:
            raise RuntimeError("Mismatched receipt")
    if receipt["status"] != "completed":
        raise RuntimeError(f"{path} {motion_id}: {receipt['status']} / {receipt['code']}")
    elapsed = time.monotonic() - start
    packet = observe(client)
    if packet.get("motion", {}).get("id") != motion_id:
        raise RuntimeError("Another command intervened")
    return packet, dict(id=motion_id, elapsed_s=round(elapsed, 3), status=receipt["status"])


def measure(client, u, v, tolerance_mm=1.0):
    """Select a reachable surface with clearance and an empty gripper in a dedicated session."""
    packet = observe(client)
    state = packet["state"]
    height, width = state["camera_shapes"]["head"]
    if not (0 <= u < width and 0 <= v < height and state["click_to_steer"]):
        raise ValueError("Select a point inside the calibrated head camera and enable click steering")
    if any(arm["gripper_open"] < 0.9 for arm in state["arms"].values()):
        raise RuntimeError("Start with an empty, open gripper")
    packet, approach = issue(client, "click_steer", camera="head", u=u, v=v)
    click = packet["last_click_result"]
    if click["motion_pending"] or (click["u"], click["v"]) != (u, v):
        raise RuntimeError("Click was not delivered at the selected pixel")
    side = packet["state"]["active_arm"]

    def tcp(packet):
        return [1000 * x for x in packet["state"]["arms"][side]["eef_pos"]]

    goal = [1000 * (x + dx) for x, dx in zip(click["eef_before_m"], click["requested_delta_m"], strict=True)]
    approach.update(pixel=[u, v], goal_mm=goal, tcp_mm=tcp(packet), error_mm=math.dist(goal, tcp(packet)))
    report = dict(arm=side, head_hw=[height, width], approach=approach, jogs=[], tolerance_mm=tolerance_mm)
    if not math.isfinite(approach["error_mm"]):
        raise RuntimeError("Invalid position feedback")
    if approach["error_mm"] > tolerance_mm:
        return dict(report, passed=False)
    start = tcp(packet)
    for direction, axis, sign in (
        ("up", 2, 1),
        ("down", 2, -1),
        ("fwd", 0, 1),
        ("back", 0, -1),
        ("left", 1, 1),
        ("right", 1, -1),
    ):
        before = tcp(packet)
        expected = before.copy()
        expected[axis] += sign * 2
        command = f"{side} {direction} 0.2"
        packet, row = issue(client, "srl", command=command)
        after = tcp(packet)
        error = math.dist(expected, after)
        if not math.isfinite(error):
            raise RuntimeError("Invalid position feedback")
        row.update(command=command, before_mm=before, after_mm=after, error_mm=error)
        report["jogs"].append(row)
        if error > tolerance_mm:
            break
    report.update(
        return_error_mm=math.dist(start, tcp(packet)),
        passed=len(report["jogs"]) == 6 and all(r["error_mm"] <= tolerance_mm for r in report["jogs"]),
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument(
        "--pixel",
        nargs=2,
        type=float,
        required=True,
        metavar=("U", "V"),
        help="A clear, reachable head-camera point in calibrated pixels. This moves the simulated arm.",
    )
    parser.add_argument(
        "--tolerance-mm", type=float, default=1.0, help="Maximum error for the approach and each 2 mm jog"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 < args.tolerance_mm < math.inf:
        parser.error("Expected a finite positive tolerance")
    with httpx.Client(base_url=args.url, timeout=70, trust_env=False) as client:
        report = measure(client, *args.pixel, args.tolerance_mm)
    text = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
