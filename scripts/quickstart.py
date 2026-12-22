"""Install the cockpit into an isolated environment and run a native simulator."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import venv


def worker_options(args, parser):
    """Accept explicit paths, an existing local configuration or exported worker paths."""
    common = ["--benchmark", args.benchmark]
    config = args.config
    if config is None and args.root is None and Path("anyrua.local.toml").is_file():
        config = Path("anyrua.local.toml")
    if config is not None:
        config = config.expanduser()
        if not config.is_file():
            parser.error(f"No configuration file at {config}")
        common.extend(["--config", str(config.resolve())])
    else:
        key = args.benchmark.upper()
        root = args.root or os.environ.get(f"{key}_ROOT")
        if not root:
            parser.error(f"Provide --root and --sim-python, set {key}_ROOT and ANYRUA_{key}_PYTHON or use --config")
        if not (args.sim_python or os.environ.get(f"ANYRUA_{key}_PYTHON")):
            parser.error(f"Provide --sim-python or set ANYRUA_{key}_PYTHON for the native simulator")
        common.extend(["--root", root])
    if args.sim_python:
        common.extend(["--sim-python", args.sim_python])
    if args.task:
        common.extend(["--task", args.task])
    return common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("libero", "robotwin", "robodojo"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, help="Worker TOML file (default: anyrua.local.toml if present)")
    source.add_argument("--root", help="Native simulator checkout, bypassing the local TOML file")
    parser.add_argument("--sim-python", "--python", help="Python executable in the native simulator environment")
    parser.add_argument("--venv", type=Path, default=Path(".venv"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int, help="Initial native scene seed")
    parser.add_argument("--provider", help="Initial cockpit model, e.g. zhipu:glm-4.6v")
    parser.add_argument("--base-url", help="Provider API base URL, without credentials")
    parser.add_argument("--reinstall", action="store_true", help="Refresh cockpit dependencies")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Only check paths, assets and worker imports")
    mode.add_argument("--smoke", action="store_true", help="Start the native engine, verify RGB-D and exit")
    args = parser.parse_args()
    if sys.version_info[:2] not in ((3, 12), (3, 13)):
        parser.error("Use Python 3.12 or 3.13 for the cockpit")
    if (args.check or args.smoke) and (args.provider or args.base_url):
        parser.error("--provider and --base-url apply when launching the cockpit")
    if (args.check or args.smoke) and args.seed is not None:
        parser.error("--seed applies when launching the cockpit")
    if args.base_url and not args.provider:
        parser.error("Use --base-url with --provider")
    common = worker_options(args, parser)
    project = Path(__file__).resolve().parents[1]
    target = args.venv.expanduser().absolute()
    fresh = not target.exists() or (target.is_dir() and not any(target.iterdir()))
    if fresh:
        venv.EnvBuilder(with_pip=True).create(target)
    python = target / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not (target / "pyvenv.cfg").is_file() or not python.is_file():
        parser.error(f"Use an empty path or a cockpit virtual environment for --venv, got {target}")
    manifest = project / "pyproject.toml"
    editable = manifest.is_file()
    if not editable:
        wheels = list(project.glob("anyrua-*.whl"))
        if len(wheels) != 1:
            parser.error("Use the source checkout or a quickstart bundle with exactly one AnyRUA wheel")
        manifest = wheels[0]
    marker = target / ".anyrua-install"
    version = str(manifest) + " " + hashlib.sha256(manifest.read_bytes()).hexdigest()
    if args.reinstall or not marker.is_file() or marker.read_text() != version:
        pip = [str(python), "-m", "pip", "install", "--disable-pip-version-check", "-q"]
        install = ["-e", str(project) + "[sim]"] if editable else [str(manifest) + "[sim]"]
        subprocess.run(pip + install, check=True)
        if not editable and not fresh:
            # A local rebuild can have the same version with different code.
            subprocess.run(pip + ["--force-reinstall", "--no-deps", str(manifest)], check=True)
        marker.write_text(version)
    base = [str(python), "-m", "freefall.sim.cli"]
    if args.check or args.smoke:
        cmd = base + ["doctor"] + common + (["--smoke"] if args.smoke else [])
    else:
        cmd = base + ["cockpit"] + common + ["--port", str(args.port)]
        if args.seed is not None:
            cmd.extend(["--seed", str(args.seed)])
        if args.provider:
            cmd.extend(["--provider", args.provider])
        if args.base_url:
            cmd.extend(["--base-url", args.base_url])
        print(f"Starting {args.benchmark} at http://127.0.0.1:{args.port}", flush=True)
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
