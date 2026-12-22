# Driving the cockpit

Start a [native simulator](NATIVE_SETUP.md). For your first approach, wait for an idle motion queue, an open gripper and a clear wrist view.

| Gesture | What happens |
| --- | --- |
| Click a camera pixel | Steer the selected arm toward the corresponding 3D point |
| Shift + click in Head Camera | Approach immediately, skipping the 300 ms tap window |
| Alt / Option + click in Head Camera | Track a visible feature during approach with Z Drag off |
| Drag in Head Camera | Move in XY to the endpoint at the current tool height |
| Shift + vertical drag, or enable **Z Drag** | Raise or lower in place. A half-image drag requests 150 mm |
| Triple-click in Head Camera or press **Space** | Toggle the gripper once at its current pose |
| **Grasp** / **G** | Close the gripper in place |
| **Release** / **V** | Open the gripper in place |
| Select **2 mm** under Step Scale | Move 2 mm with a direction key or turn 1° with a yaw, pitch or roll button |
| Press `/` | Enter a relative motion such as `r up 4` or a camera gesture such as `click head 150 110` |
| Press `Esc` | Hold motion. A second press within 0.8 seconds stops a running agent |

To transfer an object, click to approach, drag down with Shift, then triple-click to close. Check the wrist view. Lift with Shift + drag, move horizontally with a plain drag, lower with Shift + drag and triple-click to open. Each drag preserves the gripper command. Check clearance before moving. Two quick taps cancel each other.

## How motion works

- **From pixels to space.** The adapter samples depth around a selected pixel and uses calibrated camera intrinsics and extrinsics to recover a world point. RoboTwin uses the full head image, including the near edge of the table. The preview can stretch the sensor image. Map both axes using the current image dimensions. Each simulator handles grasp planning, inverse kinematics and movement through its own controller.
- **Continuous execution.** A gesture queues motion steps. The arm can approach, lift and transfer while the cockpit streams new images. Each native adapter reports its own queue and control timing. See [input handling and latency](NATIVE_SETUP.md#input-handling-and-latency) for repeat inputs, worker transport and timing limits. The browser draws the latest available binary JPEG from `/ws/video/{camera}` and receives telemetry over `/ws/cockpit`.
- **Fine adjustments.** Relative motion uses the measured tool pose. The controller corrects position and orientation from robot feedback and reports the remaining errors in millimetres and degrees. Try `r left 0.2` for a 2 mm move and `r yaw 1` for a 1° turn. [Measure execution error across scenes](NATIVE_SETUP.md#testing-motion-across-scenes).
- **Moving targets.** For a distinctive feature in a fixed head view, SkyDive can request `track X Y`. During a streamed approach, the controller can update the horizontal goal from fresh RGB and depth. Ordinary clicks keep the selected ray.
- **Named tasks.** In SkyDive, enter a request like “Put the red cup in the basket.” The vision model identifies the cup and basket in the camera views and selects a gesture on the full cockpit image. The manual [SRL editor](../src/freefall/sim/dsl.py) accepts native camera pixels, relative moves and gripper commands. For example, `r up 4; r release` raises the right gripper by 4 cm and opens it.

## Model control and SRL

The [system prompt](../src/freefall/sim/skydive_bridge.py) explains the mouse, keyboard and Sim Robot Language (SRL). Give the model the desired outcome. Each call may return one gesture or a relative SRL displacement. The model selects the arm, direction and amount. A valid SRL line goes to the same execution path as the manual editor. Invalid input is rejected. The agent cannot run a batch, choose a named object or request an automatic transfer through SRL.

- Use a visible camera point to approach. [RGB suggestions](../src/freefall/sim/rgb_points.py) are optional locations and colors from the head view of that exact screenshot. They may include the table or robot. They carry no object names or action recommendations.
- To correct a measured offset, SRL uses centimetres for translation and degrees for rotation. Robot X, Y and Z differ from the two screen axes. The model can also use a vertical drag.
- On the next image, compare the requested movement with each arm’s measured change in TCP position. Check the wrist image, finger opening and motion status. A planning failure or little movement calls for reassessment. The model decides whether to try another move or stop. The controller filters repeated ineffective inputs and can stop the session. Only the simulator judges task success.

**What the model sees.** Each task starts with an empty command history. SkyDive keeps up to six recent gesture requests for that session. On a completed camera approach, the tool height relative to the clicked RGB-D surface helps the model plan its next move. The [bridge](../src/freefall/sim/skydive_bridge.py) supplies RGB camera views, the task description, control locations, robot tool positions and gripper openings. All pointer actions use the full screenshot in the provider's coordinate system. Depth and calibration stay with the motion controller. A gesture needs valid depth near its selected pixels. After a click, **TCP error** measures the distance between the actual tool position and the commanded approach pose, including the clearance above the surface. The native adapters have no object lookup, simulator segmentation, target snapping or scripted bin placement. The simulator's task verdict is used for reporting only.

**Simulation inputs.** A decision must be reproducible from the task, calibrated sensors, the robot's own feedback and command history. Use [the model interfaces](NATIVE_SETUP.md#external-agents) for SkyDive, MCP and HTTP clients. Keep simulator scores and operator displays out of the decision loop. A pose can arrive ahead of the corresponding images. Only the display interpolates those samples. The benchmarks supply idealized calibration and robot kinematics. The project targets simulation and makes no claim of hardware validation.

## Evaluate and extend

Activate the cockpit environment and set the [worker paths](NATIVE_SETUP.md#reuse-settings) and provider credentials in your shell. Run one native episode. The command writes a report, an episode record with its seed and a rollout under `runs/`.

```bash
anyrua eval --benchmark libero --task libero_spatial:0 --backend real \
  --provider zhipu:glm-4.6v --episodes 1 --record-dir runs/libero
```

For a matrix, edit [the native recipe](../configs/eval/zhipu_benchmark_suite.toml) to include only installed environments, then run `anyrua eval --config configs/eval/zhipu_benchmark_suite.toml`. The supplied recipe requests three episodes per simulator. See [MCP tools](NATIVE_SETUP.md#external-agents), [adapter guide](ADDING_BENCHMARKS.md) and [contribution guide](../CONTRIBUTING.md).
