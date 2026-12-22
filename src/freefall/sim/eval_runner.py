"""Batch simulation evaluation and portable rollout recording."""

import json
import secrets
import shutil
import subprocess
import tempfile
from pathlib import Path
from io import BytesIO
from dataclasses import asdict
from PIL import Image
from .adapters.registry import create_adapter
from .cockpit_server import CockpitController
from .skydive_bridge import run_sim_autopilot


def save_rollout(frames, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        return None
    if path.suffix == ".mp4" and shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as tmp:
            for i, data in enumerate(frames):
                Path(tmp, f"{i:06}.jpg").write_bytes(data)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-framerate",
                    "20",
                    "-i",
                    str(Path(tmp, "%06d.jpg")),
                    "-pix_fmt",
                    "yuv420p",
                    str(path),
                ],
                check=True,
            )
    else:
        path = path.with_suffix(".gif")
        images = [Image.open(BytesIO(f)).convert("RGB") for f in frames]
        images[0].save(path, save_all=True, append_images=images[1:], duration=50, loop=0)
    return str(path)


async def run_eval(
    benchmark,
    provider,
    episodes=5,
    task=None,
    backend="real",
    prompt=None,
    max_turns=12,
    randomize=True,
    record_dir=None,
    sim_python=None,
    remote_url=None,
):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    rows = []
    for i in range(episodes):
        a = create_adapter(benchmark, task, backend, sim_python, remote_url)
        try:
            seed = secrets.randbelow(2**31) if randomize else 0
            a.reset(seed=seed)
            r = await run_sim_autopilot(CockpitController(a), provider, prompt, max_turns, record=bool(record_dir))
            row = asdict(r)
            row.pop("recorded_frames")
            row["seed"] = seed
            if record_dir:
                row["recording"] = save_rollout(r.recorded_frames, Path(record_dir) / f"episode_{i:03}.mp4")
            rows.append(row)
        finally:
            a.close()
    summary = dict(
        benchmark=benchmark, provider=provider, episodes=rows, success_rate=sum(r["success"] for r in rows) / episodes
    )
    for key in ("turns", "clicks", "mean_ik_residual_mm", "elapsed_s"):
        summary["mean_" + key.removeprefix("mean_")] = sum(r[key] for r in rows) / episodes
    if record_dir:
        d = Path(record_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "summary.json").write_text(json.dumps(summary, indent=2))
        (d / "report.md").write_text(
            "# AnyRUA evaluation\n\n" + "\n".join(f"- {k}: {v}" for k, v in summary.items() if k != "episodes")
        )
    return summary


async def run_eval_matrix(config_or_path, record_dir=None, on_progress=None):
    """Evaluate each provider × benchmark × task and write portable reports.

    The optional synchronous callback receives each completed cell.
    Recording controls video capture; JSON and Markdown are always written.
    """
    from .config_loader import load_eval_config, validate_eval_config
    from .adapters.registry import list_benchmarks

    cfg = (
        load_eval_config(config_or_path)
        if isinstance(config_or_path, (str, Path))
        else validate_eval_config(config_or_path)
    )
    metadata = list_benchmarks()
    for benchmark in cfg["benchmarks"]:
        if benchmark["name"] not in metadata:
            raise ValueError("Unknown benchmark: " + benchmark["name"])
    output = Path(record_dir or cfg["record_dir"])
    output.mkdir(parents=True, exist_ok=True)
    cells = []
    for provider in cfg["providers"]:
        for benchmark in cfg["benchmarks"]:
            name = benchmark["name"]
            meta = metadata[name]
            for task in benchmark.get("tasks", [benchmark.get("task", meta.get("default_task"))]):
                backend = benchmark.get("backend", meta.get("default_backend", "real"))
                cell = await run_eval(
                    name,
                    provider,
                    episodes=cfg["episodes"],
                    task=task,
                    backend=backend,
                    prompt=benchmark.get("prompt"),
                    max_turns=cfg.get("max_turns", meta.get("max_turns", 12)),
                    randomize=cfg["randomize"],
                    record_dir=output / f"cell_{len(cells):04}" if cfg["record"] else None,
                    sim_python=benchmark.get("sim_python"),
                    remote_url=benchmark.get("remote_url"),
                )
                cell.update(
                    task=task,
                    backend=backend,
                    passed=sum(r["success"] for r in cell["episodes"]),
                    episode_count=cfg["episodes"],
                    recordings=[r["recording"] for r in cell["episodes"] if r.get("recording")],
                )
                cells.append(cell)
                if on_progress:
                    on_progress(cell)

    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", " ")

    table = "| Model | Benchmark | Task | Backend | Passed / Episodes | Success | Mean turns | Mean clicks | IK residual (mm) | Elapsed (s) |\n"
    table += "|---|---|---|---|---:|---:|---:|---:|---:|---:|\n"
    for c in cells:
        values = [
            c["provider"],
            c["benchmark"],
            c["task"],
            c["backend"],
            f"{c['passed']}/{c['episode_count']}",
            f"{c['success_rate']:.0%}",
        ]
        values += [f"{c[k]:.3f}" for k in ("mean_turns", "mean_clicks", "mean_ik_residual_mm", "mean_elapsed_s")]
        table += "| " + " | ".join(map(escape, values)) + " |\n"
    result = dict(cells=cells, leaderboard=table)
    (output / "matrix_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / "leaderboard.md").write_text("# AnyRUA leaderboard\n\n" + table, encoding="utf-8")
    return result
