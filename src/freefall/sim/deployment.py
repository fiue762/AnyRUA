"""Local simulator worker configuration. Never search the current directory for executable paths."""

import json
import os
from pathlib import Path
import re
import subprocess
import tomllib

ENGINES = {
    "libero": ("libero", "mujoco", "robosuite"),
    "robotwin": ("sapien", "yaml", "torch"),
    "robodojo": ("isaaclab", "isaacsim", "omegaconf", "torch"),
}
ASSETS = {
    "libero": ("libero/libero/assets", "libero/libero/bddl_files"),
    "robotwin": ("envs", "assets/objects", "assets/embodiments"),
    "robodojo": ("env_cfg", "Assets/Robots", "Assets/Eval_Layout", "Assets/Object"),
}


def _validate_task(name, task):
    if task is None:
        return
    if name == "libero":
        if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z_]\w*(?::[0-9]+)?", task):
            raise ValueError("Invalid LIBERO task. Use a suite and a nonnegative index, such as libero_spatial:0.")
    elif not isinstance(task, str) or not task.isidentifier():
        raise ValueError(f"Invalid {name} task")


def _path(base, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty path")
    # Resolving a symlink to a venv's python would discard the selected environment.
    return (base / Path(value).expanduser()).absolute()


def _worker(name, row, base):
    keys = {"root", "python", "task"}
    if name != "libero":
        keys.add("profile")
    if name == "robodojo":
        keys.add("fast_finish")
    if not isinstance(row, dict) or set(row) - keys:
        raise ValueError(f"Unknown setting in [{name}]. Expected {', '.join(sorted(keys))}.")
    for key in ("root", "python"):
        if key not in row:
            raise ValueError(f"Missing [{name}] {key}")
    task = row.get("task")
    _validate_task(name, task)
    profile = row.get("profile", "default" if name == "libero" else "interactive")
    if name != "libero" and profile not in ("interactive", "quality"):
        raise ValueError(f"Invalid {name} profile. Choose interactive or quality.")
    worker = dict(root=_path(base, row["root"]), python=_path(base, row["python"]), task=task, profile=profile)
    if name == "robodojo":
        fast = row.get("fast_finish", False)
        if not isinstance(fast, bool) or (fast and profile != "interactive"):
            raise ValueError("Use fast_finish = true or false. Fast finish requires the interactive profile.")
        worker["fast_finish"] = fast
    return worker


def load_workers(config):
    path = Path(config).expanduser().resolve()
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    if not data or set(data) - ENGINES.keys():
        raise ValueError("Use [libero], [robotwin] or [robodojo] in the worker configuration")
    return {name: _worker(name, row, path.parent) for name, row in data.items()}


def check_worker(name, row):
    root, binary = row["root"], row["python"]
    problems = []
    for folder in ASSETS[name]:
        location = root / folder
        if not location.is_dir() or not any(location.iterdir()):
            problems.append(f"Missing or empty {location}")
    if name == "robotwin" and not any(
        (root / folder / "demo_clean.yml").is_file() for folder in ("env_cfg/task_config", "task_config")
    ):
        problems.append(f"Cannot find demo_clean.yml in the RoboTwin checkout at {root}")
    if name == "robodojo" and not (root / "env_cfg/arx_x5.yml").is_file():
        problems.append(f"Missing {root / 'env_cfg/arx_x5.yml'}")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        problems.append(f"No executable worker Python at {binary}")
    else:
        # Inspect imports without creating a GPU context or downloading assets.
        probe = (
            "import importlib.util,json,sys; "
            "specs = {m: importlib.util.find_spec(m) for m in sys.argv[1:]}; "
            "locations = getattr(specs.get('libero'), 'submodule_search_locations', None); "
            "print(json.dumps([sys.version.split()[0], [m for m,s in specs.items() if s is None],"
            "list(locations or [])]))"
        )
        try:
            result = subprocess.run(
                [str(binary), "-c", probe, "numpy", "scipy", "PIL", *ENGINES[name]],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            version, missing, paths = json.loads(result.stdout.splitlines()[-1])
            if tuple(map(int, version.split(".")[:2])) < (3, 10):
                problems.append(f"Worker Python {version} is too old. Use Python 3.10 or newer.")
            if missing:
                problems.append(f"Missing imports in {binary} ({version}): {', '.join(missing)}")
            if name == "libero" and "libero" not in missing:
                if (root / "libero").resolve() not in {Path(p).resolve() for p in paths}:
                    problems.append(f"LIBERO worker imports a different checkout. Install {root} editable in {binary}")
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            problems.append(f"Worker probe failed for {binary}: {exc}")
    if problems:
        raise ValueError(f"{name} setup failed. " + " | ".join(problems) + ". See docs/NATIVE_SETUP.md.")


def configure(args):
    name = args.benchmark
    if name not in ENGINES:
        raise ValueError("Use --benchmark libero, robotwin or robodojo with native worker settings")
    if args.config:
        rows = load_workers(args.config)
        if name not in rows:
            raise ValueError(f"Missing [{name}] in {args.config}")
    else:
        key = name.upper()
        binary = args.sim_python or os.environ.get(f"ANYRUA_{key}_PYTHON")
        if not binary:
            raise ValueError(f"Pass --sim-python or set ANYRUA_{key}_PYTHON for the native simulator")
        row = dict(root=args.root, python=binary)
        if name != "libero":
            row["profile"] = os.environ.get(f"ANYRUA_{key}_PROFILE", "interactive")
        if name == "robodojo":
            row["fast_finish"] = os.environ.get("ANYRUA_ROBODOJO_FAST_FINISH") == "1"
        rows = {name: _worker(name, row, Path.cwd())}
    selected = rows[name]
    if args.sim_python:
        if args.config:
            selected["python"] = _path(Path.cwd(), args.sim_python)
        args.sim_python = str(selected["python"])
    _validate_task(name, args.task)
    check_worker(name, selected)
    for name, row in rows.items():
        key = name.upper()
        os.environ[key + "_ROOT"] = str(row["root"])
        os.environ[f"ANYRUA_{key}_PYTHON"] = str(row["python"])
        if name != "libero":
            os.environ[f"ANYRUA_{key}_PROFILE"] = row["profile"]
        if name == "robodojo":
            os.environ["ANYRUA_ROBODOJO_FAST_FINISH"] = "1" if row["fast_finish"] else "0"
    args.task = args.task or selected["task"]
    return selected


def smoke(adapter, benchmark):
    import numpy as np

    state = adapter.get_state()
    if (
        state.benchmark != benchmark
        or not state.backend.startswith("real-")
        or state.meta.get("control_source") != "rgbd"
    ):
        raise ValueError("Unexpected simulator or control source")
    frames = adapter.get_frames()
    sizes = []
    # LIBERO has one wrist camera. Some workers mirror it into a second UI slot.
    cameras = ("head", "right_wrist") if benchmark == "libero" else ("head", "left_wrist", "right_wrist")
    for key in cameras:
        view = frames.get(key)
        if (
            view is None
            or view.depth is None
            or view.rgb.shape[:2] != view.depth.shape
            or not np.any(np.isfinite(view.depth) & (view.depth > 0))
        ):
            raise ValueError(f"No usable RGB-D capture from {key}")
        sizes.append(f"{key} {view.rgb.shape[1]}x{view.rgb.shape[0]}")
    return f"{state.benchmark} / {state.task_name} / {state.backend} / " + ", ".join(sizes)
