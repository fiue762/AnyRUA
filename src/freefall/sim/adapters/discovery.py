"""Use the native simulator directly or in a worker."""

from __future__ import annotations
import os
from .remote_client import HttpWorkerAdapter, SubprocessWorkerAdapter


def discover(
    benchmark,
    real_class,
    task_name=None,
    backend="real",
    sim_python=None,
    remote_url=None,
    allow_subprocess=True,
    **kwargs,
):
    if backend not in ("real", "remote"):
        raise ValueError("Expected a real or remote backend")
    if backend == "remote":
        if not remote_url:
            raise ValueError("remote_url is required")
        return HttpWorkerAdapter(remote_url)
    if remote_url:
        raise ValueError("Use backend='remote' with remote_url")
    if allow_subprocess and not kwargs and benchmark in ("libero", "robotwin", "robodojo"):
        binary = sim_python or os.environ.get(f"ANYRUA_{benchmark.upper()}_PYTHON")
        if binary:
            if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
                raise RuntimeError(f"Invalid {benchmark} worker Python: {binary}")
            return SubprocessWorkerAdapter(binary, benchmark, task_name, "real")
    errors = []
    try:
        return real_class(task_name=task_name, **kwargs)
    except (ImportError, RuntimeError, OSError) as exc:
        errors.append(str(exc))
    candidates = [
        sim_python,
        os.environ.get("ANYRUA_" + benchmark.upper() + "_PYTHON"),
        os.environ.get(benchmark.upper() + "_PYTHON"),
    ]
    if allow_subprocess:
        for binary in dict.fromkeys(candidates):
            if binary and os.path.isfile(binary) and os.access(binary, os.X_OK):
                try:
                    return SubprocessWorkerAdapter(binary, benchmark, task_name, "real")
                except (RuntimeError, OSError, ValueError) as exc:
                    errors.append(str(exc))
    raise RuntimeError(
        f"Install {benchmark} and its simulator dependencies or set ANYRUA_{benchmark.upper()}_PYTHON. "
        + "; ".join(errors)
    )
