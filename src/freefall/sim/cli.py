"""Unified AnyRUA command line."""

import argparse
import asyncio
import importlib.util
import json
import shutil
import os
from dataclasses import asdict
from .adapters.registry import create_adapter
from .cockpit_server import CockpitController, create_cockpit_app
from .skydive_bridge import run_sim_autopilot
from .eval_runner import run_eval, save_rollout, run_eval_matrix


def main():
    p = argparse.ArgumentParser(prog="anyrua")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("start", "cockpit", "autopilot", "eval", "sim-worker", "mcp", "doctor", "list"):
        s = sub.add_parser(name)
        s.add_argument("--benchmark", default="robodojo")
        s.add_argument("--task")
        s.add_argument("--backend", choices=["real", "remote"], default="real")
        s.add_argument("--sim-python")
        s.add_argument("--remote-url")
        s.add_argument("--host", default="127.0.0.1")
        s.add_argument("--port", type=int, default=8770 if name == "sim-worker" else 8765)
        if name in ("start", "cockpit", "autopilot", "eval"):
            s.add_argument("--api-key")
            s.add_argument("--base-url")
        if name in ("doctor", "cockpit", "start", "sim-worker"):
            source = s.add_mutually_exclusive_group()
            source.add_argument("--config", help="Explicit native worker TOML file")
            source.add_argument("--root", help="Native simulator checkout to use with --sim-python")
        if name == "doctor":
            s.add_argument(
                "--smoke", action="store_true", help="Load the selected native task and verify all RGB-D views"
            )
        if name == "start":
            s.add_argument("--open", action="store_true")
        if name in ("start", "cockpit", "autopilot", "eval"):
            s.add_argument("--provider", default="zhipu:glm-4.6v")
            s.add_argument("--text")
            s.add_argument("--max-turns", type=int, default=12)
        if name in ("start", "cockpit", "autopilot"):
            s.add_argument("--seed", type=int, help="Reset the initial native scene to this seed before control")
        if name == "autopilot":
            s.add_argument("--record")
        if name == "eval":
            s.add_argument("--episodes", type=int, default=5)
            s.add_argument("--record-dir")
        if name == "eval":
            s.add_argument("--config")
            s.add_argument("--benchmarks")
            s.add_argument("--providers")
        if name == "mcp":
            s.add_argument("--http")
    args = p.parse_args()
    selected = None
    if args.command in ("doctor", "cockpit", "start", "sim-worker") and (args.config or args.root):
        from .deployment import configure

        if args.backend != "real" or args.remote_url:
            p.error("Worker configuration applies on the simulator host only")
        try:
            selected = configure(args)
        except (ValueError, OSError) as exc:
            p.error(str(exc))
    kw = {k: getattr(args, k) for k in ("benchmark", "task", "backend", "sim_python", "remote_url")}
    if args.command in ("start", "cockpit", "autopilot", "eval"):
        from .api_keys import set_runtime_credential, normalize_vendor, provider_status_catalog

        vendor = normalize_vendor(args.provider.split(":", 1)[0])
        if args.command == "start" and not args.api_key:
            import sys
            import getpass

            if (
                sys.stdin.isatty()
                and not next(p for p in provider_status_catalog() if p["vendor"] == vendor)["configured"]
            ):
                args.api_key = getpass.getpass("API key (Enter to configure in Web UI): ") or None
        set_runtime_credential(vendor, args.api_key, args.base_url)
    if args.command == "list":
        from .adapters.registry import list_benchmarks
        from .config_loader import load_model_configs

        print("| Benchmark | Preset tasks | Embodiment | Supported backends |")
        print("|---|---|---|---|")
        for name, meta in list_benchmarks().items():
            print(
                f"| {name} | {', '.join(meta.get('tasks', []))} | {meta.get('embodiment', '')} | {', '.join(meta['backends'])} |"
            )
        print("\n| Model preset | Provider |")
        print("|---|---|")
        for model in load_model_configs():
            print(f"| {model['display_name']} | {model['provider']} |")
    elif args.command == "eval" and (args.config or args.benchmarks or args.providers):
        cfg = args.config or dict(
            providers=(args.providers or args.provider).split(","),
            benchmarks=[
                dict(name=n.strip(), backend=args.backend, **({"task": args.task} if args.task else {}))
                for n in (args.benchmarks or args.benchmark).split(",")
            ],
            episodes=args.episodes,
            max_turns=args.max_turns,
        )
        print(asyncio.run(run_eval_matrix(cfg, record_dir=args.record_dir))["leaderboard"])
    elif args.command == "doctor":
        if selected:
            print(f"{args.benchmark} preflight OK / {selected['python']} / {selected['root']} / {selected['profile']}")
        if args.smoke:
            from .deployment import ENGINES, smoke

            if args.benchmark not in ENGINES or args.backend != "real" or args.remote_url:
                p.error("--smoke requires a local LIBERO, RoboTwin or RoboDojo worker")
            try:
                a = create_adapter(**kw)
                try:
                    print(smoke(a, args.benchmark))
                finally:
                    a.close()
            except (ValueError, OSError, RuntimeError, ImportError) as exc:
                p.error(str(exc))
            return
        if selected:
            return
        from ..config import Config

        cfg = Config()
        for v in ("zhipu", "openai", "anthropic", "gemini", "openrouter"):
            print(v + ": " + ("configured" if cfg.api_key(v) else "no key"))
        print("Codex CLI:", shutil.which("codex") or "not installed")
        for m in ("libero", "mujoco", "sapien", "robotwin", "robodojo"):
            print(m + ": " + ("installed" if importlib.util.find_spec(m) else "not installed"))
        from .adapters.registry import BENCHMARKS

        for name in BENCHMARKS:
            variable = name.upper() + "_PYTHON"
            worker = os.environ.get("ANYRUA_" + variable) or os.environ.get(variable)
            if not worker:
                status = f"not configured (set ANYRUA_{variable})"
            else:
                status = worker if os.path.isfile(worker) and os.access(worker, os.X_OK) else "not detected"
            print(f"{name.upper()} worker: {status}")
        if args.remote_url:
            import httpx

            try:
                print("remote:", httpx.get(args.remote_url.rstrip("/") + "/health", timeout=5).status_code)
            except httpx.HTTPError as exc:
                print("remote:", str(exc))
    elif args.command in ("cockpit", "start"):
        import uvicorn

        app = create_cockpit_app(**kw)
        if args.seed is not None:
            adapter = app.state.controller.adapter
            try:
                adapter.reset(seed=args.seed)
            except Exception:
                adapter.close()
                raise
        app.state.controller.agent_state["provider"] = args.provider
        if getattr(args, "open", False):
            import threading
            import webbrowser

            timer = threading.Timer(1.0, lambda: webbrowser.open(f"http://{args.host}:{args.port}"))
            timer.daemon = True
            timer.start()
        uvicorn.run(app, host=args.host, port=args.port, ws_per_message_deflate=False)
    elif args.command == "eval":
        print(
            json.dumps(
                asyncio.run(
                    run_eval(
                        **kw,
                        provider=args.provider,
                        episodes=args.episodes,
                        prompt=args.text,
                        max_turns=args.max_turns,
                        record_dir=args.record_dir,
                    )
                ),
                indent=2,
            )
        )
    elif args.command == "mcp":
        from .mcp_tools import build_sim_mcp

        host, port = args.http.rsplit(":", 1) if args.http else (args.host, args.port)
        build_sim_mcp(
            args.benchmark,
            args.backend,
            task=args.task,
            sim_python=args.sim_python,
            remote_url=args.remote_url,
            host=host,
            port=int(port),
        ).run(transport="streamable-http" if args.http else "stdio")
    else:
        a = create_adapter(**kw)
        try:
            if args.command == "sim-worker":
                from .adapters.worker import make_server

                server = make_server(a, args.host, args.port)
                try:
                    server.serve_forever()
                finally:
                    server.server_close()
            else:
                if args.seed is not None:
                    a.reset(seed=args.seed)
                r = asyncio.run(
                    run_sim_autopilot(
                        CockpitController(a), args.provider, args.text, args.max_turns, record=bool(args.record)
                    )
                )
                if args.record:
                    save_rollout(r.recorded_frames, args.record)
                row = asdict(r)
                row.pop("recorded_frames")
                print(json.dumps(row, indent=2))
        finally:
            a.close()


if __name__ == "__main__":
    main()
