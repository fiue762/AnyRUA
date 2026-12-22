#!/usr/bin/env python3
"""Bootstrap isolated native environments for LIBERO, RoboTwin 2.0, and RoboDojo.

Examples:
  # Preview every command before modifying disk
  python3.12 scripts/setup_sim.py libero --dry-run
  python3.12 scripts/setup_sim.py all --dry-run

  # Install one simulator into an isolated environment and write anyrua.local.toml
  python3.12 scripts/setup_sim.py libero
  python3.12 scripts/setup_sim.py robotwin --download-assets
  python3.12 scripts/setup_sim.py robodojo --accept-nvidia-eula

  # Register an already-installed simulator checkout & Python without reinstalling
  python3.12 scripts/setup_sim.py libero --env-tool existing \
    --root ~/benchmarks/LIBERO --sim-python ~/envs/libero/bin/python
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SimulatorSpec:
    name: str
    display_name: str
    repo_url: str
    folder_name: str
    tested_commit: str | None
    python_version: str
    default_task: str
    docs_url: str
    has_profile: bool = False
    has_fast_finish: bool = False
    requires_nvidia_eula: bool = False


SIMULATORS: dict[str, SimulatorSpec] = {
    "libero": SimulatorSpec(
        name="libero",
        display_name="LIBERO (MuJoCo)",
        repo_url="https://github.com/Lifelong-Robot-Learning/LIBERO.git",
        folder_name="LIBERO",
        tested_commit=None,
        python_version="3.10",
        default_task="libero_spatial:9",
        docs_url="https://github.com/Lifelong-Robot-Learning/LIBERO",
    ),
    "robotwin": SimulatorSpec(
        name="robotwin",
        display_name="RoboTwin 2.0 (SAPIEN)",
        repo_url="https://github.com/RoboTwin-Platform/RoboTwin.git",
        folder_name="RoboTwin",
        tested_commit="11702113eb0e",
        python_version="3.10",
        default_task="place_empty_cup",
        docs_url="https://robotwin-platform.github.io/doc/usage/robotwin-install.html",
        has_profile=True,
    ),
    "robodojo": SimulatorSpec(
        name="robodojo",
        display_name="RoboDojo (Isaac Sim)",
        repo_url="https://github.com/RoboDojo-Benchmark/RoboDojo.git",
        folder_name="RoboDojo",
        tested_commit="1c1755931445",
        python_version="3.12",
        default_task="general_pickup",
        docs_url="https://github.com/RoboDojo-Benchmark/RoboDojo",
        has_profile=True,
        has_fast_finish=True,
        requires_nvidia_eula=True,
    ),
}

LIBERO_DEPS = (
    "numpy<2",
    "scipy",
    "pillow",
    "mujoco",
    "robosuite==1.4.1",
    "bddl",
    "easydict",
    "cloudpickle",
    "gym",
    "h5py",
    "hydra-core",
    "imageio",
    "opencv-python",
    "torch",
    "torchvision",
)

ROBOTWIN_FALLBACK_DEPS = (
    "numpy",
    "scipy",
    "pillow",
    "pyyaml",
    "sapien",
    "torch",
)

ROBODOJO_DEPS = (
    "numpy",
    "scipy",
    "pillow",
    "omegaconf",
)


def _fmt_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def run_step(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    dry_run: bool = False,
) -> None:
    prefix = f"[cwd={cwd}] " if cwd else ""
    print(f"  $ {prefix}{_fmt_cmd(cmd)}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def detect_env_tool(requested: str) -> str:
    if requested != "auto":
        return requested
    for tool in ("mamba", "conda"):
        if shutil.which(tool):
            return tool
    return "venv"


def env_python_path(env_dir: Path) -> Path:
    if sys.platform == "win32":
        return env_dir / "Scripts" / "python.exe"
    return env_dir / "bin" / "python"


def ensure_repo(
    spec: SimulatorSpec,
    checkout_dir: Path,
    *,
    use_latest: bool = False,
    dry_run: bool = False,
) -> None:
    if (checkout_dir / ".git").exists():
        print(f"• Found existing {spec.display_name} checkout at {checkout_dir}", flush=True)
        return
    if not dry_run:
        checkout_dir.parent.mkdir(parents=True, exist_ok=True)
    run_step(["git", "clone", spec.repo_url, str(checkout_dir)], dry_run=dry_run)
    if spec.tested_commit and not use_latest:
        run_step(
            ["git", "-C", str(checkout_dir), "checkout", spec.tested_commit],
            dry_run=dry_run,
        )


def ensure_python_env(
    spec: SimulatorSpec,
    env_dir: Path,
    *,
    env_tool: str,
    dry_run: bool = False,
) -> Path:
    py_bin = env_python_path(env_dir)
    if py_bin.is_file():
        print(f"• Reusing existing Python environment at {env_dir}", flush=True)
        return py_bin
    if not dry_run:
        env_dir.parent.mkdir(parents=True, exist_ok=True)
    if env_tool in ("mamba", "conda"):
        run_step(
            [
                env_tool,
                "create",
                "-y",
                "-p",
                str(env_dir),
                f"python={spec.python_version}",
                "pip",
            ],
            dry_run=dry_run,
        )
    elif env_tool == "venv":
        host_py = shutil.which(f"python{spec.python_version}") or sys.executable
        run_step([host_py, "-m", "venv", str(env_dir)], dry_run=dry_run)
    else:
        raise ValueError(f"Unsupported --env-tool: {env_tool}")
    return py_bin


def ensure_libero_config(checkout_dir: Path, *, config_path: Path | None = None, dry_run: bool = False) -> Path:
    """Create ~/.libero/config.yaml non-interactively so LIBERO imports never hang on stdin."""
    target = config_path or (Path.home() / ".libero" / "config.yaml")
    libero_pkg = (checkout_dir / "libero" / "libero").resolve()
    datasets_dir = (checkout_dir / "datasets").resolve()
    content = (
        f"benchmark_root: {libero_pkg}\n"
        f"bddl_files: {libero_pkg / 'bddl_files'}\n"
        f"init_states: {libero_pkg / 'init_files'}\n"
        f"datasets: {datasets_dir}\n"
        f"assets: {libero_pkg / 'assets'}\n"
    )
    if target.is_file():
        print(f"• Keeping existing LIBERO config at {target}", flush=True)
        return target
    print(f"• Writing non-interactive LIBERO config to {target}", flush=True)
    if not dry_run:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return target


def install_libero(checkout_dir: Path, py_bin: Path, *, dry_run: bool = False) -> None:
    run_step([str(py_bin), "-m", "pip", "install", "--upgrade", "pip"], dry_run=dry_run)
    run_step([str(py_bin), "-m", "pip", "install", *LIBERO_DEPS], dry_run=dry_run)
    run_step([str(py_bin), "-m", "pip", "install", "--no-deps", "-e", str(checkout_dir)], dry_run=dry_run)
    ensure_libero_config(checkout_dir, dry_run=dry_run)


def install_robotwin(
    checkout_dir: Path,
    py_bin: Path,
    *,
    download_assets: bool = False,
    dry_run: bool = False,
) -> None:
    env = os.environ.copy()
    env["PATH"] = f"{py_bin.parent}{os.pathsep}{env.get('PATH', '')}"
    install_sh = checkout_dir / "script" / "_install.sh"
    if install_sh.is_file() or dry_run:
        print("• Running RoboTwin 2.0 upstream installer (script/_install.sh)", flush=True)
        run_step(["bash", "script/_install.sh"], cwd=checkout_dir, env=env, dry_run=dry_run)
    else:
        run_step([str(py_bin), "-m", "pip", "install", "--upgrade", "pip"], dry_run=dry_run)
        req_file = checkout_dir / "requirements.txt"
        if req_file.is_file():
            run_step([str(py_bin), "-m", "pip", "install", "-r", str(req_file)], dry_run=dry_run)
        run_step([str(py_bin), "-m", "pip", "install", *ROBOTWIN_FALLBACK_DEPS], dry_run=dry_run)

    assets_sh = checkout_dir / "script" / "_download_assets.sh"
    if download_assets:
        if assets_sh.is_file() or dry_run:
            print("• Downloading RoboTwin 2.0 robot & object assets (script/_download_assets.sh)", flush=True)
            run_step(["bash", "script/_download_assets.sh"], cwd=checkout_dir, env=env, dry_run=dry_run)
        else:
            print(
                f"• Note: {assets_sh} was not found; follow {SIMULATORS['robotwin'].docs_url} to fetch assets.",
                flush=True,
            )
    else:
        print(
            "• Skipping multi-GB RoboTwin asset download. Re-run with --download-assets "
            "or run `bash script/_download_assets.sh` inside the RoboTwin checkout.",
            flush=True,
        )


def install_robodojo(
    checkout_dir: Path,
    py_bin: Path,
    *,
    accept_nvidia_eula: bool = False,
    dry_run: bool = False,
) -> None:
    if not accept_nvidia_eula and not dry_run:
        raise SystemExit(
            "RoboDojo requires NVIDIA Isaac Sim (https://pypi.nvidia.com). "
            "Review NVIDIA's Isaac Sim license and re-run with --accept-nvidia-eula, "
            "or pass --env-tool existing --sim-python /path/to/isaac/python to reuse an installed environment."
        )
    run_step([str(py_bin), "-m", "pip", "install", "--upgrade", "pip"], dry_run=dry_run)
    run_step(
        [
            str(py_bin),
            "-m",
            "pip",
            "install",
            "isaacsim[all,extscache]",
            "--extra-index-url",
            "https://pypi.nvidia.com",
        ],
        dry_run=dry_run,
    )
    run_step([str(py_bin), "-m", "pip", "install", "isaaclab", *ROBODOJO_DEPS], dry_run=dry_run)
    req_file = checkout_dir / "requirements.txt"
    if req_file.is_file():
        run_step([str(py_bin), "-m", "pip", "install", "-r", str(req_file)], dry_run=dry_run)
    print(
        f"• Download RoboDojo robot/layout/object assets into {checkout_dir / 'Assets'} "
        f"following {SIMULATORS['robodojo'].docs_url}.",
        flush=True,
    )


def _toml_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _format_toml(sections: dict[str, dict[str, object]]) -> str:
    lines = [
        "# Generated by scripts/setup_sim.py — keep credentials outside this file.",
    ]
    for name in ("libero", "robotwin", "robodojo"):
        if name not in sections:
            continue
        row = sections[name]
        lines.append("")
        lines.append(f"[{name}]")
        for key in ("root", "python", "task", "profile", "fast_finish"):
            if key not in row or row[key] is None:
                continue
            val = row[key]
            if isinstance(val, bool):
                rendered = "true" if val else "false"
            else:
                rendered = _toml_quote(str(val))
            lines.append(f"{key} = {rendered}")
    lines.append("")
    return "\n".join(lines)


def upsert_worker_config(
    config_path: Path,
    spec: SimulatorSpec,
    checkout_dir: Path,
    py_bin: Path,
    *,
    task: str | None = None,
    dry_run: bool = False,
) -> Path:
    existing: dict[str, dict[str, object]] = {}
    if config_path.is_file():
        with config_path.open("rb") as fh:
            loaded = tomllib.load(fh)
        for key, val in loaded.items():
            if key in SIMULATORS and isinstance(val, dict):
                existing[key] = dict(val)

    entry: dict[str, object] = {
        "root": str(checkout_dir.expanduser().absolute()),
        "python": str(py_bin.expanduser().absolute()),
        "task": task or spec.default_task,
    }
    if spec.has_profile:
        entry["profile"] = existing.get(spec.name, {}).get("profile", "interactive")
    if spec.has_fast_finish:
        entry["fast_finish"] = existing.get(spec.name, {}).get("fast_finish", False)

    existing[spec.name] = entry
    rendered = _format_toml(existing)
    print(f"• Updating worker config {config_path} with [{spec.name}]", flush=True)
    if dry_run:
        for ln in rendered.splitlines():
            print(f"    {ln}", flush=True)
        return config_path
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(rendered, encoding="utf-8")
    return config_path


def verify_worker(spec: SimulatorSpec, config_path: Path, *, dry_run: bool = False) -> bool:
    if dry_run:
        print(
            f"  $ {sys.executable} scripts/quickstart.py {spec.name} --config {config_path} --check",
            flush=True,
        )
        return True
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from freefall.sim.deployment import check_worker, load_workers

    workers = load_workers(config_path)
    try:
        check_worker(spec.name, workers[spec.name])
    except ValueError as exc:
        print(f"⚠ Verification incomplete for {spec.display_name}:\n  {exc}", flush=True)
        return False
    print(f"✓ {spec.display_name} verified and ready!", flush=True)
    return True


def setup_one(spec: SimulatorSpec, args: argparse.Namespace) -> bool:
    print(f"\n=== Setting up {spec.display_name} ===", flush=True)
    checkout_dir = (
        Path(args.root).expanduser().absolute()
        if args.root
        else (args.benchmarks_dir / spec.folder_name).expanduser().absolute()
    )
    env_tool = detect_env_tool(args.env_tool)

    if env_tool == "existing":
        if not args.sim_python:
            raise SystemExit(f"--env-tool existing requires --sim-python for {spec.name}")
        py_bin = Path(args.sim_python).expanduser().absolute()
        print(f"• Registering existing checkout={checkout_dir} python={py_bin}", flush=True)
    else:
        ensure_repo(spec, checkout_dir, use_latest=args.latest, dry_run=args.dry_run)
        if args.sim_python:
            py_bin = Path(args.sim_python).expanduser().absolute()
        else:
            env_dir = (args.envs_dir / f"anyrua-{spec.name}").expanduser().absolute()
            py_bin = ensure_python_env(spec, env_dir, env_tool=env_tool, dry_run=args.dry_run)
        if spec.name == "libero":
            install_libero(checkout_dir, py_bin, dry_run=args.dry_run)
        elif spec.name == "robotwin":
            install_robotwin(
                checkout_dir,
                py_bin,
                download_assets=args.download_assets,
                dry_run=args.dry_run,
            )
        elif spec.name == "robodojo":
            install_robodojo(
                checkout_dir,
                py_bin,
                accept_nvidia_eula=args.accept_nvidia_eula,
                dry_run=args.dry_run,
            )

    config_path = args.config.expanduser().absolute()
    upsert_worker_config(config_path, spec, checkout_dir, py_bin, task=args.task, dry_run=args.dry_run)

    ok = True
    if not args.skip_check:
        ok = verify_worker(spec, config_path, dry_run=args.dry_run)

    print(
        f"→ Launch command:\n  python3.12 scripts/quickstart.py {spec.name}"
        + (f" --config {args.config}" if args.config != Path("anyrua.local.toml") else ""),
        flush=True,
    )
    return ok


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deploy isolated LIBERO, RoboTwin 2.0, or RoboDojo environments for AnyRUA.",
    )
    parser.add_argument(
        "target",
        choices=("libero", "robotwin", "robodojo", "all"),
        help="Simulator to set up (or 'all' to set up all three in sequence).",
    )
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=REPO_ROOT / "third_party",
        help="Parent directory for cloned simulator repositories (default: ./third_party).",
    )
    parser.add_argument(
        "--envs-dir",
        type=Path,
        default=Path.home() / "envs",
        help="Parent directory for isolated simulator environments (default: ~/envs).",
    )
    parser.add_argument(
        "--env-tool",
        choices=("auto", "mamba", "conda", "venv", "existing"),
        default="auto",
        help="Environment creator (auto prefers mamba -> conda -> venv; 'existing' skips install).",
    )
    parser.add_argument("--root", type=Path, help="Override checkout path (single target only).")
    parser.add_argument("--sim-python", "--python", type=Path, help="Use an existing simulator Python binary.")
    parser.add_argument("--task", help="Default task written into the worker config (single target only).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("anyrua.local.toml"),
        help="Output worker TOML path (default: ./anyrua.local.toml).",
    )
    parser.add_argument("--latest", action="store_true", help="Track upstream default branch instead of tested commit.")
    parser.add_argument(
        "--download-assets",
        action="store_true",
        help="Also run RoboTwin 2.0 upstream asset download script (multi-GB).",
    )
    parser.add_argument(
        "--accept-nvidia-eula",
        action="store_true",
        help="Acknowledge NVIDIA Isaac Sim license terms when installing RoboDojo.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands and config without modifying disk.")
    parser.add_argument("--skip-check", action="store_true", help="Skip post-setup worker verification.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.target == "all" and (args.root or args.sim_python or args.task):
        parser.error("--root, --sim-python, and --task apply to a single simulator target.")

    targets = list(SIMULATORS.values()) if args.target == "all" else [SIMULATORS[args.target]]
    all_ok = True
    for spec in targets:
        if not setup_one(spec, args):
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
