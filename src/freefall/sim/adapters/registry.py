"""Benchmark adapter factory."""

from .libero import LiberoAdapter
from .robotwin import RoboTwinAdapter
from .robodojo import RoboDojoAdapter
from .remote_client import WorkerClientAdapter, HttpTransport

BENCHMARKS = ("libero", "robotwin", "robodojo")
CLASSES = dict(zip(BENCHMARKS, (LiberoAdapter, RoboTwinAdapter, RoboDojoAdapter)))


def create_adapter(benchmark, task=None, backend="real", sim_python=None, remote_url=None, **kwargs):
    if benchmark not in CLASSES:
        raise ValueError("Unknown benchmark: " + benchmark)
    if backend not in ("real", "remote"):
        raise ValueError("Unknown backend")
    if backend == "remote":
        if not remote_url:
            raise ValueError("remote_url is required")
        return WorkerClientAdapter(HttpTransport(remote_url))
    return CLASSES[benchmark](task_name=task, backend=backend, sim_python=sim_python, remote_url=remote_url, **kwargs)


_METADATA = {}


def register_benchmark(name, factory=None, metadata=None):
    """Register a factory directly or as a decorator; return it unchanged."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Benchmark name must be nonempty")

    def register(value):
        if not callable(value):
            raise TypeError("factory must be callable")
        CLASSES[name] = value
        _METADATA[name] = dict(metadata or {})
        return value

    return register(factory) if factory is not None else register


def list_benchmarks():
    from ..config_loader import load_benchmark_configs

    configs = load_benchmark_configs()
    return {
        name: {
            **configs.get(name, {}),
            "backends": ["real", "remote"],
            **_METADATA.get(name, {}),
        }
        for name in CLASSES
    }
