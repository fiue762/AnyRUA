"""Offline tests for scripts/setup_sim.py."""

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

from freefall.sim.deployment import load_workers

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "setup_sim.py"


def _load_setup_sim():
    spec = importlib.util.spec_from_file_location("anyrua_setup_sim", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["anyrua_setup_sim"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("target", ["libero", "robotwin", "robodojo", "all"])
def test_dry_run_exits_cleanly_without_touching_disk(tmp_path, target):
    cfg = tmp_path / "anyrua.local.toml"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            target,
            "--dry-run",
            "--benchmarks-dir",
            str(tmp_path / "third_party"),
            "--envs-dir",
            str(tmp_path / "envs"),
            "--config",
            str(cfg),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Launch command:" in result.stdout
    assert not cfg.exists()
    assert not (tmp_path / "third_party").exists()


def test_upsert_worker_config_merges_sections_and_loads(tmp_path):
    mod = _load_setup_sim()
    cfg = tmp_path / "anyrua.local.toml"
    libero_root = tmp_path / "LIBERO"
    robotwin_root = tmp_path / "RoboTwin"
    robodojo_root = tmp_path / "RoboDojo"
    py_a = tmp_path / "envs" / "libero" / "bin" / "python"
    py_b = tmp_path / "envs" / "robotwin" / "bin" / "python"
    py_c = tmp_path / "envs" / "robodojo" / "bin" / "python"

    mod.upsert_worker_config(cfg, mod.SIMULATORS["libero"], libero_root, py_a)
    mod.upsert_worker_config(cfg, mod.SIMULATORS["robotwin"], robotwin_root, py_b)
    mod.upsert_worker_config(cfg, mod.SIMULATORS["robodojo"], robodojo_root, py_c)

    workers = load_workers(cfg)
    assert set(workers) == {"libero", "robotwin", "robodojo"}
    assert workers["libero"]["root"] == libero_root.resolve()
    assert workers["libero"]["task"] == "libero_spatial:9"
    assert workers["robotwin"]["profile"] == "interactive"
    assert workers["robodojo"]["fast_finish"] is False


def test_libero_config_writer_creates_noninteractive_yaml(tmp_path):
    mod = _load_setup_sim()
    checkout = tmp_path / "LIBERO"
    cfg_yaml = tmp_path / ".libero" / "config.yaml"
    mod.ensure_libero_config(checkout, config_path=cfg_yaml)
    text = cfg_yaml.read_text(encoding="utf-8")
    assert "benchmark_root:" in text
    assert "bddl_files:" in text
    assert "assets:" in text


def test_robodojo_requires_explicit_nvidia_eula_outside_dry_run(tmp_path):
    mod = _load_setup_sim()
    with pytest.raises(SystemExit, match="accept-nvidia-eula"):
        mod.install_robodojo(tmp_path / "RoboDojo", tmp_path / "python", accept_nvidia_eula=False, dry_run=False)


def test_existing_mode_writes_config_without_reinstalling(tmp_path):
    cfg = tmp_path / "anyrua.local.toml"
    fake_root = tmp_path / "LIBERO"
    fake_py = tmp_path / "python"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "libero",
            "--env-tool",
            "existing",
            "--root",
            str(fake_root),
            "--sim-python",
            str(fake_py),
            "--config",
            str(cfg),
            "--skip-check",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Updating worker config" in result.stdout
    workers = load_workers(cfg)
    assert workers["libero"]["root"] == fake_root.resolve()
    assert workers["libero"]["python"] == fake_py.resolve()
