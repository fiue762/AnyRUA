"""Native RoboTwin adapter factory."""

from .discovery import discover


def RoboTwinAdapter(task_name=None, backend="real", sim_python=None, remote_url=None, **kwargs):
    from .real_backends import RealRoboTwinAdapter

    return discover("robotwin", RealRoboTwinAdapter, task_name, backend, sim_python, remote_url, **kwargs)
