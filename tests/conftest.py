"""Offline simulator fixtures."""

import pytest


@pytest.fixture
def sim_fixtures(monkeypatch):
    """Inject local test doubles into selected tests only. Never start a real provider here."""
    from functools import partial
    from types import SimpleNamespace
    from freefall.sim import skydive_bridge
    from freefall.sim.adapters import registry
    from freefall.sim.compositor import CockpitLayout
    from sim_support.provider import SimDemoProvider
    from sim_support.sandbox_base import SandboxSimAdapter

    context = SimpleNamespace(layout=CockpitLayout())

    def create(benchmark, task_name=None, **kwargs):
        context.adapter = SandboxSimAdapter(benchmark, task_name)
        return context.adapter

    def scripted(spec, config):
        assert spec == "fake:sim-demo"
        return SimDemoProvider(context)

    for name in registry.BENCHMARKS:
        monkeypatch.setitem(registry.CLASSES, name, partial(create, name))
    monkeypatch.setattr(skydive_bridge, "get_provider", scripted)
