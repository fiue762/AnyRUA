"""Register a task preset backed by native LIBERO. Try this launcher with 'list'."""

from freefall.sim.adapters.libero import LiberoAdapter
from freefall.sim.adapters.registry import register_benchmark


@register_benchmark(
    "my_custom_env",
    metadata={
        "display_name": "LIBERO basket task",
        "embodiment": "Franka Emika Panda",
        "tasks": ["libero_object:0"],
        "default_task": "libero_object:0",
        "default_backend": "real",
        "backends": ["real"],
    },
)
def create_basket_task(task_name=None, **kwargs):
    if task_name not in (None, "libero_object:0"):
        raise ValueError("This preset only supports libero_object:0")
    return LiberoAdapter(task_name="libero_object:0", **kwargs)


if __name__ == "__main__":
    from freefall.sim.cli import main

    main()
