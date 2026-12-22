"""Smoke tests for native-only entry points, without a network or GPU."""

import io
import json
from pathlib import Path
import sys
from unittest.mock import AsyncMock, Mock

import pytest

from freefall.sim import cli
from freefall.sim.adapters import registry, worker
from freefall.sim.config_loader import validate_eval_config


@pytest.mark.parametrize("name", registry.BENCHMARKS)
def test_sdk_failure_has_no_synthetic_fallback(name, monkeypatch):
    from freefall.sim.adapters import real_backends

    cls = {"robotwin": "RealRoboTwinAdapter", "libero": "RealLiberoAdapter", "robodojo": "RealRoboDojoAdapter"}[name]
    monkeypatch.setattr(real_backends, cls, Mock(side_effect=ImportError("no engine")))
    with pytest.raises(RuntimeError, match=f"ANYRUA_{name.upper()}_PYTHON"):
        registry.create_adapter(name, allow_subprocess=False)
    with pytest.raises(ValueError, match="Unknown backend"):
        registry.create_adapter(name, backend="sandbox")
    with pytest.raises(ValueError, match="remote_url"):
        registry.create_adapter(name, backend="remote")


def test_worker_stdio_is_json_only(monkeypatch, capsys, sim_fixtures):
    monkeypatch.setattr(sys, "argv", ["worker", "--stdio", "--benchmark", "libero"])
    commands = [
        "invalid",
        '{"method":"unknown"}',
        '{"method":"get_state"}',
        '{"method":"get_frames","params":{"include_arrays":false}}',
    ]
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(commands)))
    worker.main()
    invalid, unknown, state, frames = map(json.loads, capsys.readouterr().out.splitlines())
    assert "error" in invalid and "error" in unknown
    assert state["result"]["benchmark"] == "libero"
    assert frames["result"]["head"]["depth_z_b64"] is None


@pytest.mark.parametrize("command", ["start", "cockpit", "autopilot", "eval", "sim-worker", "mcp"])
def test_cli_disallows_sandbox(command, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["anyrua", command, "--backend", "sandbox"])
    with pytest.raises(SystemExit) as info:
        cli.main()
    assert info.value.code == 2 and "--backend" in capsys.readouterr().err


def test_cli_doctor_reports_separate_interpreters(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["anyrua", "doctor"])
    monkeypatch.setenv("ANYRUA_LIBERO_PYTHON", sys.executable)
    monkeypatch.setenv("ANYRUA_ROBOTWIN_PYTHON", "missing")
    monkeypatch.delenv("ANYRUA_ROBODOJO_PYTHON", raising=False)
    monkeypatch.delenv("ROBODOJO_PYTHON", raising=False)
    cli.main()
    text = capsys.readouterr().out
    assert "LIBERO worker: " + sys.executable in text
    assert "ROBOTWIN worker: not detected" in text
    assert "ROBODOJO worker: not configured" in text


def test_cli_eval_and_matrix_select_native(monkeypatch, capsys):
    single = AsyncMock(return_value={"episodes": 1})
    matrix = AsyncMock(return_value={"leaderboard": "results"})
    monkeypatch.setattr(cli, "run_eval", single)
    monkeypatch.setattr(cli, "run_eval_matrix", matrix)
    args = ["anyrua", "eval", "--provider", "ollama:local", "--episodes", "1"]
    monkeypatch.setattr(sys, "argv", args + ["--benchmark", "libero", "--task", "libero_object:0"])
    cli.main()
    assert single.await_args.kwargs["task"] == "libero_object:0"
    assert single.await_args.kwargs["backend"] == "real"
    assert json.loads(capsys.readouterr().out)["episodes"] == 1
    monkeypatch.setattr(sys, "argv", args + ["--benchmarks", "libero,robotwin"])
    cli.main()
    cfg = validate_eval_config(matrix.await_args.args[0])
    assert [b["backend"] for b in cfg["benchmarks"]] == ["real", "real"]
    assert cfg["providers"] == ["ollama:local"]


@pytest.mark.parametrize(
    "override",
    [
        {"episodes": 0},
        {"max_turns": False},
        {"record": "true"},
        {"randomize": 1},
        {"record_dir": ""},
        {"benchmarks": []},
        {"benchmarks": [{}]},
        {"benchmarks": [{"name": "libero", "tasks": []}]},
        {"benchmarks": [{"name": "libero", "backend": "sandbox"}]},
        {"providers": [" "]},
    ],
)
def test_matrix_rejects_unusable_settings(override):
    with pytest.raises(ValueError):
        validate_eval_config({"providers": ["ollama:local"], "benchmarks": [{"name": "libero"}]} | override)


def test_gpu_profile_uses_explicit_paths_and_worker_python(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from freefall.sim import deployment
    from freefall.sim.adapters import discovery
    from freefall.sim.adapters.robotwin import RoboTwinAdapter

    profile = tmp_path / "gpu.toml"
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.symlink_to(sys.executable)
    root = tmp_path / "sim"
    for directory in deployment.ASSETS["robotwin"]:
        path = root / directory
        path.mkdir(parents=True)
        (path / "sample").touch()
    (root / "task_config").mkdir()
    (root / "task_config" / "demo_clean.yml").touch()
    profile.write_text('[robotwin]\nroot="sim"\npython="bin/python"\ntask="click_bell"\nprofile="quality"\n')
    args = SimpleNamespace(config=profile, benchmark="robotwin", task=None, sim_python=None)
    monkeypatch.setattr(deployment.subprocess, "run", Mock(return_value=SimpleNamespace(stdout='["3.10",[],[]]')))
    for key in ("ROBOTWIN_ROOT", "ANYRUA_ROBOTWIN_PYTHON", "ANYRUA_ROBOTWIN_PROFILE"):
        monkeypatch.setenv(key, "unused")
    selected = deployment.configure(args)
    assert selected["root"] == root and selected["python"] == python
    assert args.task == "click_bell" and selected["profile"] == "quality"
    ctor = Mock()
    monkeypatch.setattr(discovery, "SubprocessWorkerAdapter", ctor)
    assert RoboTwinAdapter(task_name=args.task) is ctor.return_value
    ctor.assert_called_once_with(str(python), "robotwin", "click_bell", "real")
    profile.write_text('[robotwin]\nroot="sim"\npython="bin/python"\nprofile="typo"\n')
    with pytest.raises(ValueError, match="profile"):
        deployment.configure(args)


def test_gpu_doctor_preflight_reports_both_assets_and_imports(tmp_path, monkeypatch):
    from freefall.sim import deployment
    from types import SimpleNamespace

    row = dict(root=tmp_path, python=tmp_path / "missing")
    with pytest.raises(ValueError, match="Assets/Robots.*No executable"):
        deployment.check_worker("robodojo", row)
    row["python"] = Path(sys.executable)
    monkeypatch.setattr(
        deployment.subprocess, "run", Mock(return_value=SimpleNamespace(stdout='["3.12",["isaaclab"],[]]'))
    )
    with pytest.raises(ValueError, match="Assets/Eval_Layout.*Missing imports.*isaaclab"):
        deployment.check_worker("robodojo", row)


def test_gpu_smoke_checks_native_views_without_motion():
    import numpy as np
    from types import SimpleNamespace
    from freefall.sim.deployment import smoke

    a = Mock()
    a.get_state.return_value = SimpleNamespace(
        benchmark="robodojo", task_name="example", backend="real-isaac", meta={"control_source": "rgbd"}
    )
    a.get_frames.return_value = {
        k: SimpleNamespace(rgb=np.zeros((4, 6, 3)), depth=np.ones((4, 6)))
        for k in ("head", "left_wrist", "right_wrist")
    }
    assert "right_wrist 6x4" in smoke(a, "robodojo")
    a.get_frames.return_value["left_wrist"].depth[:] = np.nan
    with pytest.raises(ValueError, match="left_wrist"):
        smoke(a, "robodojo")
    a.step_rtc_tick.assert_not_called()
    a.reset.assert_not_called()


def test_latency_summary_excludes_setup_and_never_bridges_separate_gestures():
    import runpy

    summary = runpy.run_path(str(Path(__file__).parents[1] / "scripts/measure_latency.py"))["motion_summary"]
    short = dict(label="micro", moved_ms=8, complete_ms=8, error_mm=0.2, rows=[dict(tick=9, ms=8)])
    assert summary([short])["median_gap_ms"] is None
    rows = [dict(tick=i, ms=t) for i, t in [(1, 10), (2, 26), (3, 56), (3, 71)]]
    click = dict(label="click", moved_ms=10, complete_ms=56, error_mm=0.4, rows=rows)
    report = summary([dict(label="approach"), click, dict(label="scale"), short])
    assert report["motions"] == 2 and report["intervals"] == 2
    assert (report["median_gap_ms"], report["p95_gap_ms"]) == (23, 30)
    assert report["mean_first_motion_ms"] == 9 and report["max_error_mm"] == 0.4


def test_latency_distinguishes_substeps_from_camera_frames():
    import runpy

    summarize = runpy.run_path(str(Path(__file__).parents[1] / "scripts/measure_latency.py"))["pose_summary"]
    poses = [dict(tick=8, ms=t, tcp_mm=[x, 0, 0]) for t, x in [(10, 0), (18, 0.01), (30, 0.06)]]
    result = summarize(
        [dict(label="scale"), dict(label="click", start_mm=[0, 0, 0], poses=poses), dict(label="micro", poses=[])]
    )
    assert result["motions_with_movement"] == 1 and result["mean_first_motion_ms"] == 30
    assert result["median_gap_ms"] == 10 and result["p95_gap_ms"] == 12 and result["intervals"] == 2


def test_robodojo_fast_finish_is_an_explicit_interactive_option(tmp_path, monkeypatch):
    import os
    import pytest
    from types import SimpleNamespace
    from freefall.sim import deployment

    config = tmp_path / "gpu.toml"
    args = SimpleNamespace(config=config, benchmark="robodojo", task=None, sim_python=None)
    monkeypatch.setattr(deployment, "check_worker", lambda *args: None)
    for key in ("ROBODOJO_ROOT", "ANYRUA_ROBODOJO_PYTHON", "ANYRUA_ROBODOJO_PROFILE", "ANYRUA_ROBODOJO_FAST_FINISH"):
        monkeypatch.setenv(key, "unused")
    header = '[robodojo]\nroot="sim"\npython="python"\n'
    for option, expected in [("fast_finish=true", "1"), ("", "0")]:
        config.write_text(header + option)
        deployment.configure(args)
        assert os.environ["ANYRUA_ROBODOJO_FAST_FINISH"] == expected
    for option in ['fast_finish="false"', 'profile="quality"\nfast_finish=true']:
        config.write_text(header + option)
        with pytest.raises(ValueError, match="fast_finish"):
            deployment.load_workers(config)


def test_worker_template_matches_packaged_copy():
    from importlib.resources import files
    from freefall.sim.deployment import load_workers

    template = Path(__file__).parents[1] / "configs" / "gpu.example.toml"
    assert template.read_bytes() == files("freefall.sim").joinpath("configs/gpu.example.toml").read_bytes()
    workers = load_workers(template)
    assert set(workers) == set(registry.BENCHMARKS)
    assert workers["libero"]["task"] == "libero_spatial:0"


@pytest.mark.parametrize("task", ["libero_spatial:-1", "libero_object:", "bad/path:0", "libero_goal:0:1"])
def test_libero_config_rejects_invalid_task(tmp_path, task):
    from freefall.sim.deployment import load_workers

    profile = tmp_path / "worker.toml"
    profile.write_text(f'[libero]\nroot="sim"\npython="bin/python"\ntask="{task}"\n')
    with pytest.raises(ValueError, match="LIBERO task"):
        load_workers(profile)


def test_libero_probe_checks_selected_checkout_without_imports(tmp_path, monkeypatch):
    from freefall.sim.deployment import ASSETS, check_worker

    # A module import would execute the simulator initializer. The preflight only checks availability.
    root = tmp_path / "sim"
    for folder in ASSETS["libero"]:
        path = root / folder
        path.mkdir(parents=True)
        (path / "sample").touch()
    for module in ("libero", "mujoco", "robosuite"):
        path = root / module
        path.mkdir(exist_ok=True)
        (path / "__init__.py").write_text("raise RuntimeError('unexpected import')")
    monkeypatch.setenv("PYTHONPATH", str(root))
    check_worker("libero", {"root": root, "python": Path(sys.executable)})
    with pytest.raises(ValueError, match="Missing or empty.*different checkout"):
        check_worker("libero", {"root": tmp_path, "python": Path(sys.executable)})


def test_libero_doctor_with_direct_paths_opens_only_native_views(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    import numpy as np
    from freefall.sim import deployment
    from freefall.sim.adapters import discovery, real_backends

    local = Mock()
    monkeypatch.setattr(real_backends, "RealLiberoAdapter", local)
    adapter = Mock()
    adapter.get_state.return_value = SimpleNamespace(
        benchmark="libero", backend="real-mujoco", task_name="libero_object:2", meta={"control_source": "rgbd"}
    )
    adapter.get_frames.return_value = {
        name: SimpleNamespace(rgb=np.zeros((4, 5, 3)), depth=np.ones((4, 5))) for name in ("head", "right_wrist")
    }
    ctor = Mock(return_value=adapter)
    monkeypatch.setattr(discovery, "SubprocessWorkerAdapter", ctor)
    monkeypatch.setattr(deployment, "check_worker", Mock())
    monkeypatch.setenv("ANYRUA_LIBERO_PYTHON", "unused")
    monkeypatch.setenv("LIBERO_ROOT", "unused")
    monkeypatch.chdir(tmp_path)
    binary = tmp_path / "worker-python"
    binary.symlink_to(sys.executable)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "anyrua",
            "doctor",
            "--smoke",
            "--benchmark",
            "libero",
            "--task",
            "libero_object:2",
            "--root",
            "sim",
            "--sim-python",
            "worker-python",
        ],
    )
    cli.main()
    output = capsys.readouterr().out
    assert "libero preflight OK" in output and "head 5x4, right_wrist 5x4" in output
    local.assert_not_called()
    ctor.assert_called_once_with(str(binary), "libero", "libero_object:2", "real")
    adapter.close.assert_called_once_with()
    adapter.step_rtc_tick.assert_not_called()


@pytest.mark.parametrize("bundle", [False, True], ids=["source", "wheel"])
@pytest.mark.parametrize("name", registry.BENCHMARKS)
def test_quickstart_paths_config_and_environment(tmp_path, monkeypatch, name, bundle):
    import runpy
    import subprocess
    import venv

    monkeypatch.chdir(tmp_path)
    launcher = tmp_path / "scripts" / "quickstart.py"
    launcher.parent.mkdir()
    launcher.write_bytes((Path(__file__).parents[1] / "scripts" / "quickstart.py").read_bytes())
    manifest = tmp_path / ("anyrua-0.1.0-py3-none-any.whl" if bundle else "pyproject.toml")
    manifest.write_bytes(b"test")
    target = tmp_path / ".venv"
    target.mkdir()
    python = target / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

    def create_env(directory):
        assert directory == target
        python.parent.mkdir()
        python.touch()
        (target / "pyvenv.cfg").touch()

    monkeypatch.setattr(venv, "EnvBuilder", Mock(return_value=Mock(create=create_env)))
    pip = Mock()
    command = Mock(return_value=0)
    monkeypatch.setattr(subprocess, "run", pip)
    monkeypatch.setattr(subprocess, "call", command)
    monkeypatch.setattr(sys, "version_info", (3, 12))

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", [str(launcher), name, *args])
        with pytest.raises(SystemExit) as exit_info:
            runpy.run_path(str(launcher), run_name="__main__")
        assert exit_info.value.code == 0
        return command.call_args.args[0]

    root = str(tmp_path / "native checkout")
    worker = str(tmp_path / "worker python")
    env = ["--root", root, "--sim-python", worker]
    base = [str(python), "-m", "freefall.sim.cli"]
    bench = ["--benchmark", name]
    monkeypatch.setenv(name.upper() + "_ROOT", root)
    monkeypatch.setenv(f"ANYRUA_{name.upper()}_PYTHON", worker)
    assert invoke("--check") == base + ["doctor"] + bench + ["--root", root]
    origin = manifest if bundle else tmp_path
    assert pip.call_count == 1
    assert str(origin) + "[sim]" in pip.call_args_list[0].args[0]
    pip.reset_mock()
    profile = tmp_path / "anyrua.local.toml"
    profile.touch()
    assert invoke("--smoke") == base + ["doctor"] + bench + ["--config", str(profile), "--smoke"]
    route = ["--provider", "openai-compatible:local", "--base-url", "http://127.0.0.1:8000/v1"]
    scene = ["--seed", "0"]
    assert invoke(*env, *scene) == base + ["cockpit"] + bench + env + ["--port", "8765"] + scene
    assert invoke(*env, *route) == base + ["cockpit"] + bench + env + ["--port", "8765"] + route
    pip.assert_not_called()
    if bundle:
        manifest.write_bytes(b"new build, same version")
        invoke("--check")
        assert "--force-reinstall" in pip.call_args.args[0]


def test_cli_resets_requested_seed(monkeypatch):
    import uvicorn

    app = Mock()
    app.state.controller.agent_state = {}
    launch = Mock()
    monkeypatch.setattr(cli, "create_cockpit_app", Mock(return_value=app))
    monkeypatch.setattr(uvicorn, "run", launch)
    monkeypatch.setattr(sys, "argv", ["anyrua", "cockpit", "--seed", "0"])
    cli.main()
    app.state.controller.adapter.reset.assert_called_once_with(seed=0)
    launch.assert_called_once()
