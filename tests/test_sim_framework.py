import asyncio
import importlib.util
import json
from pathlib import Path

from freefall.sim.config_loader import load_benchmark_configs, load_model_configs, load_eval_config
from freefall.sim.eval_runner import run_eval_matrix

ROOT = Path(__file__).resolve().parents[1]


def test_configs():
    assert len(load_benchmark_configs()) == 3
    assert len(load_model_configs()) == 11
    for path in (ROOT / "configs/eval").glob("*.toml"):
        assert load_eval_config(path)["episodes"] == 3


def test_plugin(monkeypatch):
    from freefall.sim.adapters import registry

    monkeypatch.setattr(registry, "CLASSES", registry.CLASSES.copy())
    monkeypatch.setattr(registry, "_METADATA", registry._METADATA.copy())
    spec = importlib.util.spec_from_file_location("custom_example", ROOT / "examples/add_custom_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "my_custom_env" in registry.list_benchmarks()
    assert registry.list_benchmarks()["my_custom_env"]["default_task"] == "libero_object:0"


def test_matrix(tmp_path, sim_fixtures):
    cfg = load_eval_config(ROOT / "configs/eval/zhipu_benchmark_suite.toml")
    cfg["providers"] = ["fake:sim-demo"]
    cfg["episodes"] = 1
    result = asyncio.run(run_eval_matrix(cfg, record_dir=tmp_path))
    assert {c["benchmark"] for c in result["cells"]} == {"libero", "robotwin", "robodojo"}
    assert all(c["success_rate"] == 1 for c in result["cells"])
    assert json.loads((tmp_path / "matrix_summary.json").read_text())["cells"]
    assert "| Model |" in (tmp_path / "leaderboard.md").read_text()


def test_list(monkeypatch, capsys):
    from freefall.sim.cli import main

    monkeypatch.setattr("sys.argv", ["anyrua", "list"])
    main()
    output = capsys.readouterr().out
    assert all(name in output for name in ("robodojo", "robotwin", "libero", "Zhipu"))


def test_native_only_defaults_and_packaged_presets():
    from freefall.sim.adapters import list_benchmarks, create_adapter
    from freefall.sim.config_loader import validate_eval_config
    import pytest

    for name, row in list_benchmarks().items():
        assert row["default_backend"] == "real"
        assert row["default_task"] in row["tasks"]
        assert row["backends"] == ["real", "remote"]
        with pytest.raises(ValueError, match="Unknown backend"):
            create_adapter(name, backend="sandbox")
        with pytest.raises(ValueError):
            validate_eval_config({"benchmarks": [{"name": name, "backend": "sandbox"}], "providers": ["qwen:vision"]})
    for base in ("configs", "src/freefall/sim/configs"):
        other = "configs" if base != "configs" else "src/freefall/sim/configs"
        for path in (ROOT / base).rglob("*.toml"):
            assert path.read_bytes() == (ROOT / other / path.relative_to(ROOT / base)).read_bytes()


def test_missing_simulator_is_an_error(monkeypatch):
    from freefall.sim.adapters.discovery import discover
    import pytest

    def missing(**kwargs):
        raise ImportError("simulator unavailable")

    monkeypatch.delenv("ANYRUA_LIBERO_PYTHON", raising=False)
    monkeypatch.delenv("LIBERO_PYTHON", raising=False)
    with pytest.raises(RuntimeError, match="ANYRUA_LIBERO_PYTHON"):
        discover("libero", missing)
