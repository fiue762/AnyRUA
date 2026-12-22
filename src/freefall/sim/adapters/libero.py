"""Native Libero adapter factory."""

from .discovery import discover


def LiberoAdapter(task_name=None, backend="real", sim_python=None, remote_url=None, **kwargs):
    from .real_backends import RealLiberoAdapter

    return discover("libero", RealLiberoAdapter, task_name, backend, sim_python, remote_url, **kwargs)
