# Native simulators and GPU workers

## GPU quick start

Choose **one** simulator. You can either use `scripts/setup_sim.py` to clone the tested upstream checkout, create an isolated environment (`mamba` / `conda` / `venv`), write `anyrua.local.toml`, and verify the worker automatically, or follow the upstream instructions manually. Follow each simulator's asset terms and license prompts. Simulator drivers and license acceptance stay with the operator.

```bash
# Preview exact commands without modifying disk
python3.12 scripts/setup_sim.py all --dry-run

# Bootstrap one simulator into an isolated environment + write anyrua.local.toml
python3.12 scripts/setup_sim.py libero
python3.12 scripts/setup_sim.py robotwin --download-assets
python3.12 scripts/setup_sim.py robodojo --accept-nvidia-eula

# Or register an existing simulator installation without reinstalling
python3.12 scripts/setup_sim.py libero --env-tool existing \
  --root ~/benchmarks/LIBERO --sim-python ~/envs/libero/bin/python
```

| Simulator | Required setup | Example task |
| --- | --- | --- |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | MuJoCo, robosuite and a checkout installed editable in the worker. Check the assets and BDDL files under `libero/libero/`. | `libero_spatial:0` |
| [RoboTwin 2.0](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) | SAPIEN, a planner, robot and object assets. Tested with checkout `11702113eb0e` and Python 3.10. | `move_pillbottle_pad` |
| [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) | Isaac Sim, Isaac Lab, robot assets and scene layouts. Tested with checkout `1c1755931445` and Python 3.12. | `stack_blocks` |

Use Python 3.12 or 3.13 for the cockpit. The worker can use a different Python version. Run **one line** from the source checkout or quickstart bundle, replacing the two paths with your simulator checkout and its Python executable.

```bash
python3.12 scripts/quickstart.py libero --root ~/benchmarks/LIBERO --sim-python ~/envs/libero/bin/python --task libero_spatial:0
python3.12 scripts/quickstart.py robotwin --root ~/benchmarks/RoboTwin --sim-python ~/envs/robotwin/bin/python --task move_pillbottle_pad
python3.12 scripts/quickstart.py robodojo --root ~/benchmarks/RoboDojo --sim-python ~/envs/robodojo/bin/python --task stack_blocks
```

The first launch creates `.venv`, installs pinned cockpit dependencies with pip, checks the selected worker and starts [the cockpit](http://127.0.0.1:8765). Repeat launches reuse the environment. Use `--venv PATH` to select a separate cockpit environment, or `--reinstall` to refresh the installation. Keep the cockpit environment separate from native dependencies. The launcher inherits the shell's GPU and library settings. Manual control needs no model key.

For a remote host, forward the port with `ssh -N -L 8765:127.0.0.1:8765 USER@GPU_HOST` on your laptop. Keep the server on loopback. Use `--port` and adjust the tunnel if needed.

### Check the installation first

Append either check to a launch command. Both exit before starting the cockpit, sending gestures or contacting a model.

- `--check` verifies the selected checkout, nonempty asset folders, worker Python and module availability. LIBERO's import path must match the selected checkout. If it differs, run `~/envs/libero/bin/python -m pip install -e ~/benchmarks/LIBERO` with your own paths. Individual task assets can still fail at runtime.
- `--smoke` also loads the task and checks matching RGB and depth dimensions with finite, positive depth samples. LIBERO has a head camera and one wrist camera. RoboTwin and RoboDojo have a head camera and two wrist cameras. Engine startup can take several minutes.

### Reuse settings

The launcher can read a local file or existing environment variables, so later launches need only the benchmark name.

1. For a local file, run `cp configs/gpu.example.toml anyrua.local.toml`. Keep sections for the simulators you have installed. Set each `root` and `python` relative to that file or use absolute paths. Choose only trusted configurations because the executable paths run local code. Leave credentials out.
2. To use shell variables instead, export the matching pair, such as `LIBERO_ROOT` and `ANYRUA_LIBERO_PYTHON`. Replace `LIBERO` in both names with `ROBOTWIN` or `ROBODOJO` for those workers. The launcher reads these when no local file is present.

```bash
python3.12 scripts/quickstart.py libero --check
python3.12 scripts/quickstart.py robotwin --smoke --task move_pillbottle_pad
python3.12 scripts/quickstart.py robodojo
```

An explicit `--root` bypasses the default local file. Use `--config FILE` to select a different file. The `--sim-python` and `--task` options override the selected values. To preselect a model, pass `--provider vendor:model` and optionally `--base-url URL` at launch. Enter credentials separately in the cockpit or use the provider's environment variable.

### Existing cockpit installation

To install the CLI yourself, activate a Python 3.12 or 3.13 environment and run `python -m pip install -e .` in the source checkout. For a standalone wheel use `python -m pip install './anyrua-0.1.0-py3-none-any.whl'` with the downloaded filename. You can then use the same worker flags with `doctor`, `cockpit`, `start` and `sim-worker`. The CLI reads a file only when passed `--config`. The evaluation matrix uses a separate format.

```bash
anyrua doctor --benchmark libero --root ~/benchmarks/LIBERO --sim-python ~/envs/libero/bin/python --smoke
anyrua cockpit --benchmark libero --root ~/benchmarks/LIBERO --sim-python ~/envs/libero/bin/python
```

To create a local settings file from the installed wheel in an empty directory, run the following command.

```bash
python -c "from importlib.resources import files; print(files('freefall.sim').joinpath('configs/gpu.example.toml').read_text())" > anyrua.local.toml
```

Edit the paths before running `anyrua cockpit --config anyrua.local.toml --benchmark robotwin`.

### GPU profiles

Set `profile` for RoboTwin or RoboDojo in the TOML file, or use `ANYRUA_ROBOTWIN_PROFILE` and `ANYRUA_ROBODOJO_PROFILE` without a config file. Restart the worker after changes. See `state.meta.profile` in the cockpit snapshot.

- **interactive** is the default. RoboTwin packs the three displayed views as RGB8 on the GPU when CUDA interop works. It falls back to the SDK capture on unsupported systems. RoboDojo uses the performance renderer with FXAA, disables reflections and global illumination, and limits Kit worker threads for a single scene. Lighting and appearance may change. The native physics timestep and camera calibration stay intact.
- In the interactive RoboDojo stream, standalone jogs and untracked approach clicks with a measured opening of at least 95% use damped tip feedback every two physics steps during fine positioning. Longer commands send the first image after fewer corrections. For open-gripper jogs longer than 6 mm, the controller adds damping only along the path when measured progress exceeds 6 mm over a two-step feedback interval. It checks a 0.3 mm terminal position tolerance on these jogs. The default `fast_finish = false` under `[robodojo]` favors regular camera updates. In the interactive profile you can set `fast_finish = true` to combine final corrections. Within 2.5 mm of the goal this allows up to three additional corrections once before rendering. Check `state.meta.fast_finish` after restarting the worker. This can lengthen that camera interval. Each physics step still sends pose feedback to subscribers. Check the final error even if the queue is empty. Grasp sequences, tracked approaches and closed-gripper moves keep the original controller. Wrist clicks use the full calibrated crop even when the stream sends a smaller preview.
- **quality** uses the standard SDK readback on RoboTwin and restores native rendering settings and the original correction schedule on RoboDojo. Use it for visual comparisons. Common transport and browser optimizations stay active in either profile.

## Choose an environment

| Benchmark | Native environment | Optional separate interpreter | Example task |
| --- | --- | --- | --- |
| `libero` | LIBERO with robosuite, MuJoCo and the task assets | `ANYRUA_LIBERO_PYTHON` | `libero_object:0` |
| `robotwin` | RoboTwin 2.0 with SAPIEN, robot assets and the configured planner | `ANYRUA_ROBOTWIN_PYTHON` | `pick_dual_bottles` |
| `robodojo` | RoboDojo with Isaac Sim, Isaac Lab and task assets | `ANYRUA_ROBODOJO_PYTHON` | `stack_blocks` |

Use the benchmark's own setup process and check that it can load the chosen task. For RoboTwin and RoboDojo, set `ROBOTWIN_ROOT` or `ROBODOJO_ROOT` to the corresponding source directory. The default locations are `third_party/RoboTwin` and `third_party/RoboDojo` under the current directory. Keep external assets out of Git.

All three simulators prefer an explicit worker selected by `--sim-python`, a configuration file or `ANYRUA_*_PYTHON`. With none selected, AnyRUA attempts a local import and falls back to the short variable such as `LIBERO_PYTHON`. The worker needs NumPy, SciPy, Pillow and its native environment. The parent supplies the AnyRUA source path. Set environment variables in the shell that starts the cockpit.

## On the GPU host

Start **one** of these commands. Running the cockpit inside a compatible native environment avoids moving frame data between Python processes.

```bash
MUJOCO_GL=egl anyrua cockpit --benchmark libero --task libero_spatial:0 --port 8768
```

```bash
export ROBOTWIN_ROOT=/path/to/RoboTwin
anyrua cockpit --benchmark robotwin --task pick_dual_bottles --port 8768
```

```bash
export ROBODOJO_ROOT=/path/to/RoboDojo
anyrua cockpit --benchmark robodojo --task stack_blocks --port 8768
```

From your laptop, run `ssh -N -L 8768:127.0.0.1:8768 USER@GPU_HOST` and open [the forwarded cockpit](http://127.0.0.1:8768). Leave the server bound to loopback. In this setup the GPU host runs provider calls and receives any key entered in the cockpit.

## Keep the model client on your laptop

Run this command on the GPU host.

```bash
anyrua sim-worker --benchmark robotwin --task pick_dual_bottles --port 8770
```

Forward the worker port with `ssh -N -L 8770:127.0.0.1:8770 USER@GPU_HOST`. In another local terminal, run the following.

```bash
anyrua doctor --remote-url http://127.0.0.1:8770
anyrua cockpit --benchmark robotwin --backend remote --remote-url http://127.0.0.1:8770
```

Use matching RGB-D versions on both ends. A new client rejects older native workers that can resolve object names from scene state. The worker owns the task. Restart it to switch tasks. Use [the local cockpit](http://127.0.0.1:8765) to configure the model. Simulation frames travel over the tunnel.

## External agents

`anyrua mcp --benchmark libero --task libero_object:0` serves simulator tools on stdio. Pass `--http 127.0.0.1:8771` for a loopback HTTP listener. The available tools are `sim_observe`, `sim_click_steer`, `sim_polar_step`, `sim_srl`, `sim_action`, `sim_reset` and `sim_switch_benchmark`.

### Feedback for decisions

AnyRUA runs in simulation. A decision may use the task instruction, camera observations, robot feedback, settings and command history. The motion controller uses calibrated RGB-D and the robot’s own kinematics. The simulator can supply idealized readings for these sensors. Hidden object transforms, segmentation IDs, contact labels, grasp flags, rewards and success checks stay outside the decision loop.

Use matching client and worker versions. The built-in adapters implement `get_robot_state()` independently of the evaluator. SkyDive, MCP and the HTTP observation API omit the engine label, benchmark ID and backend name. The operator's `get_state()` adds visual diagnostics and evaluation results. If an operator is watching, one worker sample can serve both interfaces. Only selected robot fields reach the model. Older workers can still return complete packets to the cockpit for filtering.

Read the [action protocol](ACTION_PROTOCOL.md) before sending actions. HTTP clients can use the following cockpit routes. Send an action once and check its progress with a read. These calls do not invoke a model.

| Route | Use |
| --- | --- |
| `GET /api/observation` | Read robot state and RTC queue progress. |
| `GET /api/observation/motion/{id}` | Read a specific action receipt, including its status and code. |
| `GET /api/frame/head.jpg` | Read camera pixels. Other views are `left_wrist` and `right_wrist`. For live video use `/ws/video/{camera}`. |
| `POST /api/observation/click_steer` | Send the selected camera and calibrated pixel coordinates with `if_idle: true`. Check workspace clearance first. |
| `POST /api/observation/{command}` | Use the same request body as the cockpit for `polar_step`, `double_pick`, `drag_move`, `drag_pick_place`, `srl` or `action`. |

The response filters both state and command results. An `ok` flag can mean a queued request. A drained queue alone cannot prove that the tool reached its goal or that a grasp succeeded. Check the measured tool pose, gripper opening and a fresh image. A failed reply may follow a partially executed motion. Inspect feedback before retrying. LIBERO latches hold and cancels queued motion on missing or invalid arm feedback. RoboTwin requires the SDK’s measured joint state for each arm, independent of camera refresh. Both dual-arm adapters reject nonfinite gripper readings before converting them to an opening percentage. The model action interface can request hold. Arming, releasing hold and changing dry run remain operator actions.

Keep `/api/state`, `/ws/cockpit`, `/ws/pose`, the composite cockpit image and the original command replies for operators and evaluation. They can include simulator verdicts, scores or diagnostic link poses. Filtering shapes the data returned to a cooperating client. The same server also exposes operator routes. Restrict access separately for an external agent and keep episode reset and benchmark selection in the evaluation harness.

## Pointing and grasp measurements

A single click preserves the camera ray. It sends the pinch centre to an approach pose above the visible surface. LIBERO uses nearby depth to leave space for the open fingers. After motion, `last_click_result.goal_error_m` measures the distance from the reported tool position to that approach pose.

For explicit legacy requests to `double_pick` or `drag_pick_place`, RUA can centre the pinch on the connected, horizontal patch under the pointer. The correction is limited to 20 mm in the horizontal plane. Edges, broad surfaces, unsuitable shapes and corrections beyond the limit keep the ray sample. Missing depth prevents motion. An ordinary close stays at the current pose. Compare `state.meta.last_grasp.sampled_m`, `commanded_m` and `correction_mm` to inspect the change.

SkyDive uses the camera composite, visible controls and robot feedback. After a lift, `last_pick_feedback` reports horizontal error relative to the commanded grasp, height above the sampled surface and measured opening. Partial closure can indicate a payload. SkyDive asks the model to inspect the wrist image and requires explicit release before starting another pick while a payload is indicated. These measurements cannot identify the item or independently verify a grasp. Native task scores are reserved for evaluation.

RoboTwin uses SAPIEN's real-time camera shader and translates the pinch target into a wrist pose using the robot's current tool transform. RoboDojo runs Isaac Kit in a local worker when the SDK is installed alongside the cockpit, keeping Kit and the web server on separate event loops.

## Testing motion across scenes

Select **2 mm** for fine motion or enter `scale micro` in the cockpit. The translation keys move 2 mm. The yaw, pitch and roll buttons turn 1° around world Z, Y and X respectively, with the pinch centre as pivot. SRL distances always use centimetres and angles use degrees. For example, `r left 0.2; r yaw 1` moves 2 mm left and then turns the right gripper by 1°.

When `state.meta.jog.pending` becomes false, check `error_mm`, `remaining_mm` (world XYZ) and `angle_error_deg`. Each controller has a finite correction budget. A command may finish with residual error, especially under load, on contact or near a joint limit. On an open six-axis RoboTwin arm, an approach click near full extension can incline the tool by up to 0.48 radians to leave room for the next move. The estimate uses shoulder, elbow, wrist and tool positions. The pinch goal stays fixed and the native planner must accept the pose. This adjustment does not apply to grasp sequences or relative moves.

RoboTwin can retry a rejected translation of at least 20 mm with a different wrist tilt if the fingers are at least 95% open and the tool points nearly down. It keeps the requested pinch position and limits the resulting tilt to 0.70 radians from vertical. Smaller jogs and explicit rotations keep their requested pose. Feedback always compares against the original command.

From a source checkout with the native environment configured, select a starting pixel in the head image with room to move. Run the following example with your own task and coordinates as needed.

```bash
python scripts/measure_motion.py libero libero_spatial:2 200 153.125 --seed 0 --output motion.json
```

The script resets the simulator, approaches the pixel, traces two 60 mm squares, jogs ±2 mm on each axis and turns ±3° about each axis. It reports the approach error, each step relative to the measured pose, cumulative corner error relative to the start of the square and rejected moves. The angular error is the magnitude of the relative rotation. These scores measure execution of the requested tool motion. They do not measure visual selection accuracy, object motion or task success.

To test coupled motion, add `--mixed 16` and change the seed to 7. This replaces the standard sequence with 16 reproducible jogs. Each combines a random XYZ displacement of length 2–8 mm with a roll, pitch and yaw vector of length 1–4°. All environments receive the same sequence for the same seed. Keep the starting pose clear of obstacles.

A jog uses the selected step length in the cockpit. For a repeatability check, start over a visible, clear patch of table, select the 6 cm step size and press A, S, D, W twice. Wait for each movement to finish. Compare the reported tool positions with all eight requested corners relative to the first pose. Also compare corresponding corners of the two laps. A small final offset alone can hide an undersized path. Record rejected movements and keep the original reference for the following steps.

After a visual pick, use the same arm for each movement and inspect the wrist image throughout. A partially closed gripper alone cannot verify that the item stayed in place. When SkyDive sees a possible payload, its next destination click keeps that arm. A placement or insertion still needs visual alignment before release.

For a moving feature in a fixed head camera, a model may request `track X Y` in screenshot coordinates. The bridge checks the indicated RGB patch in the latest frame and checks the match in reverse. An ambiguous initial match results in a wait. If SkyDive suspects a payload, it keeps the holding arm and disables tracking. Ordinary clicks and grasp gestures keep their original behaviour.

In streamed execution each recheck compares the same reference patch against a fresh image and uses calibrated depth. The goal can shift horizontally by up to 35 mm per check and 90 mm from its origin. The height stays fixed. A lost match, a camera change, an excessive shift or a surface height change above 12 mm freezes the last accepted goal. Inspect `state.meta.tracking` for checks, updates and loss. LIBERO and RoboDojo sample during approach for up to 12 checks. RoboTwin completes each accepted path before replanning and can correct up to twice. A target can move again after the final check. Verify alignment visually before grasping.

In RoboDojo, set `ANYRUA_LIVE_PHYSICS=1` on the cockpit and worker to load the Isaac Sim conveyor extension and advance the simulation between agent commands. This option requires the corresponding Isaac Sim extension and native task assets. Simulation time can lag wall time. The default keeps idle stepping off. The physical scene advances without adding robot commands or exposing object state to the provider.

## Input handling and latency

A single head-camera click waits 300 ms for another tap. **Shift + click** sends the approach on release. Two quick taps cancel. Three quick taps at the same location toggle the current gripper once. Press **G** to close, **V** to open or **Space** to toggle. None of these requests a lift.

A plain drag commands XY motion at the current height. Check clearance along the path. Hold **Shift** before pressing down or select **Z Drag** to control height. Drag up to raise and down to lower. Half the visible image height requests 150 mm, the limit per drag. A vertical drag uses relative displacement and ignores horizontal drift. Both drags preserve the gripper command. For continuous manual control use a polar pad. A direct HTTP request bypasses the tap timer.

For discrete moves send the usual `POST /api/polar_step` with `pad`, `x_norm` and `y_norm`. For a held pad, add a unique `stream_id` and an `event` of `start`, then send `update` with the same pad and current direction. Use at most one outstanding update. Release with `{"event":"stop","stream_id":"your-id"}`. The cockpit refuses to start a stream while another plan or SkyDive is active. Stopping a stream cancels pending input and lets an accepted motion finish. Use Esc to hold the controller immediately.

* LIBERO streams feedback-controlled motion. During open-gripper moves a new click or jog replaces the pending goal at the next controller tick. A rate limit softens changes in the translation command. Feedback switches to nominal gains for quick braking. Grasp and release macros follow separate phases.
* RoboTwin finishes the accepted joint plan. RoboDojo finishes its current operation. For either controller only the latest follow-up pad sample is retained. It expires after 250 ms on the server. A stop, reset or control change discards the sample.
* `rtc.mode` identifies the native controller. Queue depth indicates outstanding work, with different units per backend. It cannot predict an exact finish time. The generic Hermite waypoint scheduler is separate from native control.
* The native controllers retain the requested tool tolerances. LIBERO uses measured travel for braking on longer, unloaded manual moves. RoboTwin can run two five-substep corrections in its twelve-substep display budget. RoboDojo checks the measured pose after the last IK update so a completed move can finish on the current frame.
* With matching worker versions, a discrete click, drag or pad command can return its first feedback in one RPC. The worker sends images only for active viewers. Subsequent ticks can return the step result, camera JPEGs and telemetry in one RPC. Each client keeps only the newest unsent display packet. Check `/api/perf` for `bundled_commands`, `bundled_stream`, `replaced_packets`, `pad_buffered` and `pad_replaced`. Rendering and encoding times for bundled updates are measured in the worker. Browser and network delays are additional.

### Watch measured motion

In the default interactive profile, RoboTwin and RoboDojo subprocess workers offer a separate WebSocket at `/ws/pose`. Check `/api/perf` for `pose_stream: true` first. A subscriber receives measured joint or link positions in world metres during motion, with the tool centre last in each arm list. Match `benchmark`, `task` and `chunk` to your current run. Several physics samples can share a `tick`. A slow receiver may miss samples. Use the regular cockpit snapshot for operator diagnostics and scoring. For model feedback use [the observation API](#feedback-for-decisions).

```js
// Run in the cockpit page. Close the socket when finished.
const stream = new WebSocket('/ws/pose');
stream.onmessage = ({data}) => {
  const {tick, chunk, links} = JSON.parse(data);
  console.log(chunk, tick, links.right.at(-1));
};
```

The kinematic twin draws between received positions for at most 76 ms. It never predicts the next target. Reduced-motion mode disables interpolation. The pose rate counts arrivals independently from camera FPS. The interactive RoboTwin scheduler allows up to 40 display ticks per second during motion, with a pose after every four dense physics steps and after each settling correction. RoboDojo can report each IK physics step. Actual rates depend on the host. Other workers fall back to regular state snapshots. This interpolation never enters camera images, RGB-D targeting or controller feedback. The worker can send pose samples before rendering the three views for that tick. Rendering can still delay the next physics update. Arrival times do not establish synchronized sensor capture or a hardware servo rate.

SkyDive waits for fresh observation after a motion. The pad buffer stores a direction sample only. AnyRUA does not issue speculative model requests or require a model prefix cache.

## Measure interactive latency

Start a fresh cockpit without an agent or other controllers. Choose two nearby head camera pixels on a reachable surface with room for a 60 mm square. The script moves the simulated arm and leaves the step scale at micro. Run it on the cockpit host to measure loopback latency. For example, with `libero_spatial:2` on port 8768, try the following.

```bash
python scripts/measure_latency.py 200 153.125 15 --port 8768 --output latency.json
```

For the GPU quick start, these examples reproduce the input sequence on the tested scenes. Use the matching task, seed 0 and the initial 6 cm step size. Check the start and destination pixels in your own views before running.

```bash
# RoboTwin, move_pillbottle_pad
.venv/bin/python scripts/measure_latency.py 235.83333333333334 200.625 20 --output robotwin.json
# RoboDojo, stack_blocks
.venv/bin/python scripts/measure_latency.py 235.83333333333334 153.75 20 --output robodojo.json
```

The arguments are the first pixel's column and row and the second pixel's horizontal offset. The sequence includes an initial approach, eight 60 mm moves, six alternating clicks and four 2 mm adjustments. The same script works on the other two simulators with suitable pixels. Use the same scene, seed, host, worker mode and camera settings for comparisons.

Each record measures time from the HTTP request to acknowledgement, first matching WebSocket packet, first measured tool displacement of at least 0.05 mm and queue completion. The JSON summary covers the 18 movements after the initial approach. Frame gaps measure consecutive WebSocket arrivals with advancing simulation ticks inside each move. P95 uses nearest rank. A one-frame move contributes no interval. Inspect `error_mm` separately because the controller can use up its step budget. When available, `poses` and `pose_summary` cover the independent feedback stream up to each completion packet. A missing sample does not count as motion. Check the reported number of movements. The client receives camera JPEGs but does not draw them. Model inference, startup and browser gesture recognition are outside this measurement.

## Diagnose a run

- A task can fail during scene loading even after a successful preflight. For example, a RoboDojo error in `load_saved_layout` while assigning `model_name` may mean a missing object metadata file. Check the official assets, materials and metadata for the selected task and seed, then retry `--smoke`. The preflight checks top-level directories only.

- On Linux x86-64, `Unable to bootstrap inner kit kernel` with `GLIBCXX_3.4.30` missing can mean RoboDojo loaded an older C++ runtime from the worker environment. If you use the Debian-style paths below, first check that the system library supplies the required version and both files are readable. The example applies the system libraries to this launch only. It leaves the shell environment unchanged. Use the same paths and task as your original command.

  ```bash
  strings /usr/lib/x86_64-linux-gnu/libstdc++.so.6 | grep -Fx GLIBCXX_3.4.30 &&
  test -r /usr/lib/x86_64-linux-gnu/libgcc_s.so.1 &&
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6:/usr/lib/x86_64-linux-gnu/libgcc_s.so.1 \
    python3.12 scripts/quickstart.py robodojo --root ~/benchmarks/RoboDojo --sim-python ~/envs/robodojo/bin/python --smoke
  ```

  If the check fails, repair the C++ runtime in your simulator environment first. If the smoke test passes, repeat the same command without `--smoke` to start the cockpit.
- Use `anyrua list` to see supported tasks and model presets. `anyrua doctor` checks the active environment. An executable interpreter path alone does not verify simulator assets.
- Check `/api/state` for the task name and engine backend. Inspect `/api/perf` during motion for tick, rendering and JPEG timings. Idle readings can fall to zero.
- If a native dependency fails to load, verify that the engine and task work inside the selected interpreter. For a GPU installation, check the renderer in that environment first.
- If a text connection test succeeds but the agent fails, check that the model accepts images and can follow the gesture format. Inspect the model's requested action before blaming the motion controller.
