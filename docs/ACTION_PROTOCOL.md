# SkyDive action protocol

Use this interface to connect your own inference loop or send a deterministic move without a model. Start a [native cockpit](NATIVE_SETUP.md#gpu-quick-start), then use a trusted client on the cockpit host or an SSH tunnel.

## Send once, then read

1. Read `GET /api/observation`. Check `state.armed`, `!state.dry_run`, `!state.e_hold` and `rtc.queue_depth == 0`. Check `state.click_to_steer` for gestures. View `GET /api/frame/head.jpg` and the needed wrist images. Check clearance and identify the available arm in `state.arms`.
2. Send a single JSON POST under `/api/observation/`. Use `if_idle: true` for an independent client. It prevents replacing a pending motion. Without this flag, a newer command may interrupt an older one. Stop commands have priority. Avoid simultaneous control by a human, SkyDive and an external loop.
3. Inspect `motion` even on HTTP 400 or 409. While `status` is `running`, poll `GET /api/observation/motion/{id}` for the **same id**. The server reads its local history. Polling takes no model requests and triggers no camera captures. The server retains the last 128 terminal receipts in process memory. A 404 after eviction or restart means unknown. If a reply is lost, inspect the live state and involve the operator before considering another command. Never automatically replay a POST.
4. After `completed`, refresh `/api/observation` and the relevant images. Check the ID before attributing feedback to a command. Completion describes the controller queue. Verify the actual physical effect separately.

A running command and its final poll share an opaque ID. The POST may also contain filtered `state`, `rtc`, `result` or `results`.

```json
{"motion":{"id":"13cd984f205cb607b3ba11d8","status":"running","code":"pending"}}
```

```json
{"motion":{"id":"13cd984f205cb607b3ba11d8","status":"completed","code":"completed"}}
```

| Status | Code | What the client should do |
| --- | --- | --- |
| `running` | `pending` | Keep polling the same ID. |
| `completed` | `completed` | Check the observed endpoint or effect. |
| `rejected` | `invalid_action`, `busy`, `held`, `disabled`, `dry_run`, `blocked` | Check the gesture, camera, queue or operator settings. A busy response uses HTTP 409. |
| `failed` | `planning_failed`, `episode_ended`, `feedback_unavailable`, `execution_failed` | Stop, inspect the latest readings and reassess. Planning can fail partway through a gesture. |
| `timeout` | `timeout` | The controller attempts a hold. Check the current state and let the operator decide how to resume. |
| `interrupted` | `interrupted` | A stop, replacement or cancellation ended the command. Discard the old plan. |

A motion can finish unsuccessfully after HTTP 200. A malformed transport request may lack a receipt. `timeout_s` is a soft execution deadline in seconds, default 60, range `0 < timeout_s <= 600`. It is checked between ticks and after a blocking worker returns. A stuck worker cannot be preempted by this timer. The client needs its own transport timeout. Use `POST /api/observation/action` with `{"action":"e_hold","value":true}` to request a hold. The model cannot release a hold, arm the robot, reset the episode or enable motion through SRL.

## Choose the right coordinates

| Interface | Coordinate system |
| --- | --- |
| Built-in SkyDive | Entire 1280×720 screenshot, or the provider's 0–1000 grid. The current `camera_boxes` and `buttons` use the same units. |
| Browser mouse | The cockpit removes letterboxing and rescales the image automatically. |
| External HTTP image action | Calibrated camera crop in pixels. X is the column `u`, Y the row `v`. The top left is (0,0). |
| SRL relative motion | Translation in centimetres, rotation in degrees. Use an explicit arm prefix for reproducibility. |

For a preview of width W and height H, read `[height,width] = state.camera_shapes[camera]`. Convert a point in the unpadded preview once with `u=x*width/W` and `v=y*height/H`. Use the camera image dimensions if the worker has no separate preview scaling. Remove any additional model padding and scaling first. Keep subpixel values. Both endpoints must be finite and inside `0 ≤ u < width`, `0 ≤ v < height`. Use a single camera for a drag.

| POST suffix | Required fields | Action |
| --- | --- | --- |
| `click_steer` | `camera, u, v` | Approach. Add `track: true` for a moving head-camera feature. |
| `drag_move` | `camera, u1, v1, u2, v2` | Default `axis="xy"` uses the endpoint depth for X and Y and holds the measured tool height. With `axis="z"` only the vertical displacement matters. Both preserve the gripper command. Optional `arm` selects a side. |
| `double_pick` | `camera, u, v` | Legacy explicit approach, grasp and lift. The browser has no double-click pickup. |
| `drag_pick_place` | `camera, u1, v1, u2, v2` | Legacy explicit macro that picks, moves and releases. Browser, model and SRL drags use `drag_move`. |
| `polar_step` | `pad, x_norm, y_norm` | A single step in `reach_lateral` or `elevation_yaw`. Values range from −1 to 1. |
| `srl` | `command` | Relative motion such as `r up 0.2` for +2 mm on the right arm. |
| `action` | `action`, optional `value` | Use `grasp` to close in place, `release` to open in place or `toggle_grip` to toggle once. Other actions include `set_scale` with `micro` and `e_hold`. |

### Independent gripper and height commands

Send one request per step. Wait for the receipt and inspect the tool and wrist views after every movement. Prefer explicit `grasp` and `release` in clients. Replaying a toggle can reverse the last command. The legacy `grasp_lift` action remains available to older clients.

For `drag_move` with `axis="z"`, requested vertical travel in millimetres is `300 * (v1 - v2) / height`. Positive travel lifts. The API accepts at most half the image height per gesture. The browser caps the preview and submitted displacement at this limit. For a 360-row head image, this request raises the arm by 50 mm while keeping the current grip.

```json
{"camera":"head","axis":"z","u1":120,"v1":210,"u2":120,"v2":150,"if_idle":true}
```

The equivalent right-arm SRL command is `r drag_z head 120 210 120 150`. The embedded model uses `drag_z X1 Y1 X2 Y2` in full screenshot coordinates. For XY, use `drag`. Verify overhead and lateral clearance before moving at a fixed height.

These receipts cover discrete commands. The cockpit's continuous pad event stream has separate buffering. MCP uses a separate synchronous controller and returns a JSON text block and an image. An MCP tool's receipt does not exist on another cockpit server.

## Verify the motion

For a completed approach, read `last_click_result.goal_error_m` and `remaining_delta_m` after `motion_pending` becomes false. The position target includes clearance above the selected surface. For a relative move, compare the measured `state.arms[side].eef_pos` in metres before and after the action. If present, `state.last_jog` also reports `remaining_mm`, `error_mm`, `angle_error_deg` and `pending`. Never use a positive `ok` alone as evidence of a successful grasp.

[check_actions.py](../scripts/check_actions.py) is a runnable example. **It moves the simulated arm.** Use an idle session with empty open grippers. Choose a reachable, unobstructed head-camera point with clearance for small movements in all directions. Set U and V to the measured calibrated coordinates.

```bash
.venv/bin/python scripts/check_actions.py --pixel "$U" "$V" --output motion.json
```

It checks the click coordinates, measures approach error, then requests six 2 mm moves along ±Z, ±X and ±Y. It stops on a failed receipt, missing feedback or a step outside tolerance. The default 1 mm limit applies individually to the approach and each jog. Set `--tolerance-mm` for a different test. The report includes cumulative return error and wall time. It measures only the selected point and motions. No model calls are made.

Keep score, hidden object states, masks and evaluator data outside the policy. The filtered endpoints share a server with operator tools. Use a client allowlist or proxy for untrusted agents. Exclude `/api/state`, `/api/frame/composite.jpg`, operator sockets, benchmark switches and worker RPC. See [model setup](MODEL_INTEGRATION.md) for an example decision loop.
