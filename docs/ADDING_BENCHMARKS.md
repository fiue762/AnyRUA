# Adding a benchmark

Start with [the registration example](../examples/add_custom_benchmark.py). It exposes a single LIBERO basket task through the existing native adapter. Listing registrations needs no simulator. Launching the task requires [a working LIBERO environment](NATIVE_SETUP.md).

```bash
python examples/add_custom_benchmark.py list
python examples/add_custom_benchmark.py cockpit --benchmark my_custom_env
```

1. Implement [SimEnvAdapter](../src/freefall/sim/adapters/base.py) for a new engine. Keep heavy imports in the constructor and close the engine or worker in `close()`.
2. Return calibrated camera frames with depth in meters and poses in a consistent world frame. Test projection against unprojection for each camera. Support `include_arrays=False` for display frames.
3. Implement click steering, motion, grasp and release using calibrated RGB-D frames and robot proprioception. Keep object poses, masks, labels, reward signals and task-specific grasp planners out of agent inputs and motion targets. Vary hidden object metadata and scores while holding camera and robot readings constant. Check that the same commands produce identical targets, [model feedback](NATIVE_SETUP.md#feedback-for-decisions) and model images. Reject missing readings instead of inventing a pose or a closed gripper. Built-in native workers declare `meta["control_source"] = "rgbd"` and leave `objects` empty. Implement queue stepping and hold behavior if the engine supports streaming.
4. Implement `get_robot_state()` without reading the evaluator or diagnostic overlays. Build the operator’s `get_state()` from those readings and add the task verdict in `SimState.success`. Keep task scores distinct from execution status. Reset with a seed.
5. Register your factory with `register_benchmark`. Accept `task_name`, `backend`, `sim_python`, `remote_url` and keyword arguments. Import the registration module in every process that creates the adapter.
6. Keep [repository presets](../configs) and [packaged presets](../src/freefall/sim/configs) synchronized. Add a test for missing dependencies and verify a native reset, observation and action.

The evaluator accepts an `[eval]` table with `providers`, `benchmarks` and `episodes`. Each benchmark entry can supply `tasks`, `backend`, `remote_url`, `sim_python` and `prompt`. Omitted tasks use the benchmark default. Set `record=false` to retain JSON and Markdown reports without video.
