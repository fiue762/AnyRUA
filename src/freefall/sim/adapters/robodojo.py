"""Native RoboDojo adapter factory."""

import importlib.util
import os
import sys

from .discovery import discover
from .remote_client import SubprocessWorkerAdapter


def RoboDojoAdapter(task_name=None, backend="real", sim_python=None, remote_url=None, **kwargs):
    from .real_backends import RealRoboDojoAdapter

    # Isaac Kit owns its event loop. Keep it off the ASGI loop even
    # when the desktop and simulator use the same interpreter.
    if (
        backend == "real"
        and not remote_url
        and kwargs.get("allow_subprocess", True)
        and not (kwargs.keys() - {"allow_subprocess"})
        and not (sim_python or os.environ.get("ANYRUA_ROBODOJO_PYTHON"))
        and importlib.util.find_spec("isaaclab") is not None
    ):
        return SubprocessWorkerAdapter(sim_python or sys.executable, "robodojo", task_name)
    return discover("robodojo", RealRoboDojoAdapter, task_name, backend, sim_python, remote_url, **kwargs)
