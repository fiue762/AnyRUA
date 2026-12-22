"""Measure native tool motion from an image-selected starting pose."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from freefall.sim.adapters.registry import create_adapter


def motion_groups(seed, mixed):
    """Yield independent command sets in millimetres and world XYZ degrees."""
    if mixed:
        rng = np.random.default_rng(seed)
        directions = rng.normal(size=(mixed, 2, 3))
        directions /= np.linalg.norm(directions, axis=2, keepdims=True)
        lengths = rng.uniform([2, 1], [8, 4], size=(mixed, 2))
        yield "mixed", directions * lengths[..., None]
        return
    axes = np.eye(3, dtype=int)
    zero = np.zeros(3, dtype=int)
    square = [axes[1], -axes[0], -axes[1], axes[0]] * 2
    short = [direction * sign for direction in axes for sign in (1, -1)]
    yield "square", [(60 * d, zero) for d in square]
    yield "micro", [(2 * d, zero) for d in short]
    yield "rotate", [(zero, 3 * d) for d in short]


def measure(adapter, u, v, seed, mixed=0):
    adapter.reset(seed=seed)
    adapter.set_realtime_stream(True)

    def drain():
        for _ in range(520):
            if not adapter.rtc_status()["queue_depth"]:
                return
            adapter.step_rtc_tick()
        adapter.set_e_hold(True)
        raise RuntimeError("Motion timeout")

    click = adapter.click_steer("head", u, v)
    if not click.ok or click.dry_run:
        raise RuntimeError("Starting click was blocked")
    drain()
    initial = adapter.get_state()
    side = initial.active_arm

    def pose():
        arm = adapter.get_state().arms[side]
        return np.array(arm.eef_pos) * 1000, Rotation.from_quat(np.roll(arm.eef_quat_wxyz, -1))

    def angle(rotation):
        return float(np.rad2deg(rotation.magnitude()))

    start, _ = pose()
    goal = np.add(click.eef_before_m, click.requested_delta_m) * 1000
    results = dict(
        benchmark=initial.benchmark,
        task=initial.task_name,
        backend=initial.backend,
        arm=side,
        seed=seed,
        pixel=[u, v],
        approach_error_mm=float(np.linalg.norm(goal - start)),
        trials=[],
    )
    for kind, steps in motion_groups(seed, mixed):
        expected, _ = pose()
        for delta, euler in steps:
            before, rotation = pose()
            expected += delta
            desired = Rotation.from_euler("xyz", euler, degrees=True) * rotation
            rejected = None
            try:
                response = adapter.delta_move(*(delta / 1000), *map(float, euler[::-1]), arm=side)
                drain()
                if not response.get("ok"):
                    rejected = "blocked"
            except RuntimeError as exc:
                if adapter.rtc_status()["queue_depth"]:
                    raise
                rejected = str(exc)
            after, observed = pose()
            row = dict(
                kind=kind,
                delta_mm=delta.tolist(),
                rotation_xyz_deg=euler.tolist(),
                before_mm=before.tolist(),
                after_mm=after.tolist(),
                rejected=rejected,
                step_error_mm=float(np.linalg.norm(after - before - delta)),
                path_error_mm=float(np.linalg.norm(after - expected)),
                angle_error_deg=angle(desired * observed.inv()),
            )
            results["trials"].append(row)
            print(
                kind, delta, euler, np.round(after - before, 3), round(row["angle_error_deg"], 3), rejected, flush=True
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["libero", "robotwin", "robodojo"])
    parser.add_argument("task")
    parser.add_argument("u", type=float)
    parser.add_argument("v", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mixed",
        type=int,
        default=0,
        metavar="N",
        help="Run N seeded combined translation and rotation commands instead of the standard sequence",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mixed < 0:
        parser.error("--mixed must be nonnegative")
    adapter = create_adapter(args.benchmark, task=args.task)
    try:
        results = measure(adapter, args.u, args.v, args.seed, args.mixed)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
