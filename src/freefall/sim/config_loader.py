"""Dependency-free TOML presets, with installed-package defaults."""

from pathlib import Path
from copy import deepcopy

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def _root(root=None):
    if root is not None:
        path = Path(root)
        return path / "configs" if (path / "configs").is_dir() else path
    repo = Path(__file__).resolve().parents[3] / "configs"
    return repo if repo.is_dir() else Path(__file__).parent / "configs"


def _load(group, section, root):
    rows = []
    for path in sorted((_root(root) / group).glob("*.toml")):
        if path.name.startswith("._"):
            continue
        with path.open("rb") as stream:
            rows.append(tomllib.load(stream)[section])
    return rows


def load_benchmark_configs(root=None):
    return {row["name"]: row for row in _load("benchmarks", "benchmark", root)}


def load_model_configs(root=None):
    return _load("models", "model", root)


def validate_eval_config(config):
    cfg = deepcopy(config.get("eval", config))
    for key, default in [("episodes", 3), ("randomize", True), ("record", True), ("record_dir", "runs/matrix")]:
        cfg.setdefault(key, default)
    for key in ("episodes", "max_turns"):
        if key in cfg and (type(cfg[key]) is not int or cfg[key] < 1):
            raise ValueError(key + " must be a positive integer")
    for key in ("randomize", "record"):
        if type(cfg[key]) is not bool:
            raise ValueError(key + " must be a boolean")
    if not isinstance(cfg["record_dir"], (str, Path)) or not str(cfg["record_dir"]):
        raise ValueError("record_dir must be a nonempty path")
    for key in ("benchmarks", "providers"):
        if not isinstance(cfg.get(key), list) or not cfg[key]:
            raise ValueError(key + " must be a nonempty list")
    if any(not isinstance(p, str) or not p.strip() for p in cfg["providers"]):
        raise ValueError("providers must contain nonempty strings")
    for row in cfg["benchmarks"]:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not row["name"]:
            raise ValueError("benchmarks require a name")
        if "tasks" in row and (
            not isinstance(row["tasks"], list)
            or not row["tasks"]
            or any(not isinstance(t, str) or not t for t in row["tasks"])
        ):
            raise ValueError("tasks must be a nonempty string list")
        if row.get("backend", "real") not in ("real", "remote"):
            raise ValueError("Unknown backend")
    return cfg


def load_eval_config(path):
    with Path(path).open("rb") as stream:
        return validate_eval_config(tomllib.load(stream))
