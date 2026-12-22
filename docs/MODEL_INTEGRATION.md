# Connect a vision model to SkyDive

- **Using the cockpit?** Choose a route below, verify the connection and paste a [task prompt](../prompts/SKYDIVE_TASKS.md).
- **Asking a coding assistant to integrate a model?** Copy the [English or Chinese integration prompt](../prompts/CONNECT_SKYDIVE.md).
- **Already running your own model loop?** Use the [filtered HTTP interface](#bring-your-own-inference-loop). It works with any inference API you can call from your own code.

## Choose a route

SkyDive supplies its control instructions automatically. Use the [native setup guide](NATIVE_SETUP.md#gpu-quick-start) to load a simulator and test a manual gesture first. The same routes work across LIBERO, RoboTwin and RoboDojo. The examples below use the repository's adapter defaults. Choose an image-capable model ID available to your account or server. A preset alone tells you nothing about current access or accuracy.

### Cockpit setup

1. Open [the cockpit](http://127.0.0.1:8765) and choose **API**. Select a **Provider**, then enter just the model ID in **Model**. Verify **Base URL**, including the version prefix. When the field says **Using configured URL**, leaving it empty preserves the existing override. Verify the host in your own configuration before testing or saving.
2. Use a session-only **API Key** or supply the environment variable on the machine running the cockpit. Leave **Remember key locally** off unless you want [persistent credentials](../SECURITY.md). Keep keys out of URLs, prompts, shell commands and logs. When switching hosts within one provider, clear its old credentials first.
3. **Test Connection** sends a short text request. Inspect the result and choose **Save & Use**. A green indicator or successful text request cannot establish that the model sees images, returns valid actions or can point accurately.
4. Check the selected `vendor:model` in the main panel. Try the [approach-only prompt](../prompts/SKYDIVE_TASKS.md) on a clear, reachable target. Press **SkyDive** and check the arm and wrist image after motion. Esc holds motion. A second Esc within 0.8 seconds stops the agent.

The model receives a filtered composite, the goal, control locations, robot readings and selected motion feedback. Hosted services receive these data and may charge per request. Use an approved endpoint. Keep the cockpit on loopback and use [SSH forwarding](NATIVE_SETUP.md#on-the-gpu-host) for remote hosts.

### Terminal setup

With an existing `anyrua.local.toml` and a working native task, run **one** recipe from the project root. These examples use a POSIX shell. Supply keys through your environment or secret manager before launching. Alternatively, enter a key through **API** after launch. Choose another simulator by replacing `libero` with `robotwin` or `robodojo`. Use the **Provider** and **Model** values from the same recipe if setting up entirely in the UI.

#### 1. OpenAI-compatible gateway

Choose `openai-compatible` for a Chat Completions server. Replace both placeholders with the provider's served model ID and trusted API base. Use `OPENAI_COMPATIBLE_API_KEY` if it requires bearer authentication.

```bash
export ROUTE='openai-compatible:YOUR_VISION_MODEL'
export FREEFALL_OPENAI_COMPATIBLE_BASE_URL='https://your-gateway.example/v1'
python3.12 scripts/quickstart.py libero --provider "$ROUTE" --base-url "$FREEFALL_OPENAI_COMPATIBLE_BASE_URL"
```

The adapter appends `/chat/completions`. It sends a JPEG data URL in an `image_url` part plus text and requests `stream: true` and `stream_options.include_usage: true`. It reads SSE text from `choices[].delta.content`. Servers offering only plain text, a single JSON response or a different API need an adapter or a separate client. The `openai` preset uses the Responses adapter.

#### 2. Gemini

Choose `gemini` with `GEMINI_API_KEY` or `GOOGLE_API_KEY`. The repository preset uses `https://generativelanguage.googleapis.com/v1beta`. The native adapter sends inline JPEG data to `models/{model}:streamGenerateContent` and reads streamed text parts.

```bash
export ROUTE='gemini:gemini-3.1-flash-lite'
python3.12 scripts/quickstart.py libero --provider "$ROUTE"
```

#### 3. GLM vision through Zhipu

Choose `zhipu` with `ZHIPU_API_KEY` or `BIGMODEL_API_KEY`. The default base is `https://open.bigmodel.cn/api/coding/paas/v4`. Confirm that your plan allows that endpoint and model. To use a different authorized Zhipu base, set `FREEFALL_ZHIPU_BASE_URL` and verify the URL before sending a key. The default uses streaming with thinking disabled. For Zhipu models that support it, launch the cockpit with `ANYRUA_ZHIPU_THINKING=enabled` to request thinking. The SkyDive loop then allows 2,048 completion tokens per call and a ten-minute session instead of five minutes. The turn limit stays the same. Latency and cost can increase. Only final content is parsed as an action.

```bash
export ROUTE='zhipu:glm-4.6v'
python3.12 scripts/quickstart.py libero --provider "$ROUTE"
```

#### 4. Local VLM

Start your model server and load a vision model first. Use the exact served ID. For an Ollama server with `qwen2.5vl` already installed on the cockpit host, use the `ollama` preset.

```bash
export ROUTE='ollama:qwen2.5vl'
python3.12 scripts/quickstart.py libero --provider "$ROUTE"
```

| Preset | Default API base | Alternative route |
| --- | --- | --- |
| `ollama` | `http://localhost:11434/v1` | `ollama:YOUR_MODEL` |
| `vllm` | `http://localhost:8000/v1` | `vllm:YOUR_MODEL` |
| `lmstudio` | `http://localhost:1234/v1` | `lmstudio:YOUR_MODEL` |

These presets work without a key by default. For authenticated local servers, enter a key under that preset in the API dialog. Local presets no longer borrow `OPENAI_COMPATIBLE_API_KEY`. A cockpit running on a GPU server resolves `localhost` there. To keep inference on a laptop, [forward the simulator worker](NATIVE_SETUP.md#keep-the-model-client-on-your-laptop) and run the cockpit on the laptop.

## Autonomous external GUI agent (X11 mouse & keyboard)

To let any vision-language model operate the live Chrome cockpit directly through OS-level X11 mouse clicks, drags, and keyboard SRL entry with full-screen video capture, see the [Autonomous GUI Agent Guide](GUI_HARNESS.md) and [Demo Gallery](DEMOS.md).

## How a model corrects its movements

The [system prompt](../src/freefall/sim/skydive_bridge.py) describes SRL syntax, the axes, units, and when a relative move may help. The model may choose a visible click, drag, key or one SRL displacement. Each request includes a fresh image. A new session starts without previous model requests. The controller never fills in a missing arm, direction or distance.

| Field | Source | Meaning |
| --- | --- | --- |
| `rgb_points` | Head camera crop of the current screenshot | Optional locations and colors in the provider’s full-screen coordinates |
| `surface_gap_mm` | Measured tool Z and a completed RGB-D click | Signed height above the selected surface, independent of the approach error |
| `last_surface` | Previous RGB-D click and current tool position | Height relative to the original surface and XY distance from the approach in cm. This reference can go stale if the object moves. |
| `stopped_short` | Requested SRL translation and measured travel along that direction | Shortfall larger than the rounding tolerance. This may indicate contact or a reach limit. |
| `measured_delta_mm` | Changes in each arm’s reported TCP between images | Observed XYZ displacement in millimetres, rounded at each observation |
| `motion` and `input_error` | Controller receipt or input validation | Whether the controller accepted the request and how the motion ended |

The agent uses a clean head view for both pointing and extracting RGB suggestions. The system instructions change with the measured state. A completed approach focuses attention on alignment and the remaining gap. An interrupted translation prompts a review. These rules apply across tasks. If a visual tracking match is ambiguous, the model receives an input error and can select a new point. The repeat guard can reject an identical stalled request, a repeated grip setting, or another SRL translation into the same obstruction. After two consecutive rejections it ends the session. It supplies no corrective movement. A stopped session can still fail the task.

For an evaluation, keep the user message to the goal. Report the provider, thinking mode, interface, episode limit, and native verdict. Include failed attempts. A gripper opening or motion receipt alone cannot establish task completion.

## Check visual pointing without moving the arm

Optional, for an installed cockpit environment. Export `ROUTE` and the relevant environment variables as above. This separate process uses environment credentials and the package defaults. A key entered only in the browser stays in the cockpit process. Check that both processes target the same model and URL. For a custom local port set the corresponding variable, for example `FREEFALL_VLLM_BASE_URL`.

The following test sends a generated image with a red square in a random location to the selected provider. It can incur a model charge. It never opens the simulator or sends a gesture. Run it in the shell where you exported `ROUTE`, using the Python from your cockpit environment.

```bash
.venv/bin/python - <<'PY'
import asyncio, io, os, random, re
from PIL import Image, ImageDraw
from freefall.commands import Command, coordinate_space, parse_all
from freefall.providers import Frame, Message, get_provider

async def check():
    route = os.environ["ROUTE"]
    if route.startswith("openai-compatible:") and not os.getenv("FREEFALL_OPENAI_COMPATIBLE_BASE_URL"):
        raise SystemExit("Set the trusted gateway base URL first.")
    provider = get_provider(route)
    space = coordinate_space(provider)
    units = "a 0-1000 grid on each axis" if space == "norm1000" else "1280x720 pixels"
    x, y = random.randint(100, 1179), random.randint(100, 619)
    image = Image.new("RGB", (1280, 720), "white")
    ImageDraw.Draw(image).rectangle((x-60, y-60, x+60, y+60), fill="red")
    buf = io.BytesIO()
    image.save(buf, "JPEG")
    frame = Frame(buf.getvalue(), 1280, 720, 0.0)
    msg = Message("user", f"Locate the red square center using {units} from top left. "
                          "Return only click X Y with integer X then Y.")
    stream = provider.stream([msg], images=[frame], max_tokens=64)
    reply = "".join([part async for part in stream]).strip()
    if not re.fullmatch(r"click [0-9]+ [0-9]+", reply):
        raise SystemExit("Expected one click line. Check vision, SSE and output format.")
    points = parse_all(reply, width=1280, height=720, space=space)
    if len(points) != 1 or not isinstance(points[0], Command):
        raise SystemExit("Invalid command or coordinates.")
    point = points[0].args
    dx, dy = point["x"] - x, point["y"] - y
    print("Error in image pixels (x, y)", dx, dy)
    if max(abs(dx), abs(dy)) > 60:
        raise SystemExit("Missed square. Check coordinate convention and model.")
    print("Hit square. No robot action sent.")

asyncio.run(check())
PY
```

A hit checks one synthetic point. Repeat with several positions to catch a constant reply or a swapped axis. Real scenes add ambiguity, depth, reachability and physical motion error. Each invocation makes one logical inference. An adapter can retry a request, for example when Gemini rejects a thinking setting.

### Common integration errors

| Symptom | Check |
| --- | --- |
| HTTP 401 or 403 | Verify the active provider, host, key and model entitlement. Remove stale saved keys or URLs. |
| HTTP 404 | Confirm the server's model ID and version prefix. A duplicated `/chat/completions` path can cause this. |
| Text works, pointing fails | Check multimodal input, JPEG size limits, streaming text deltas and exact command output. |
| Clicks land far from the target | SkyDive supplies a 1280×720 composite. Gemini and Zhipu use a 0–1000 grid over the full image. The compatible adapter uses that grid when the model ID contains `gemini` and full-frame pixels otherwise. Follow the provided `coordinate_space`. Use X before Y. |
| The tool stops above the surface | A click requests an approach with clearance. Check the measured tool pose and a fresh wrist view. Lower with `drag_z` after checking clearance, then close with `press g`. |
| Too many model requests | Separate grasp, movement and release. Poll motion receipts without calling the model. Track actual provider calls separately from robot actions and polls. An agent turn can trigger retries and a gesture can queue many controller steps. |

## Bring your own inference loop

Use this path if your application already calls a VLM or your server has a different protocol. Keep the inference client separate from the built-in SkyDive loop. Only one controller should issue actions. These two reads require a running cockpit and use no model requests.

```bash
curl -fsS http://127.0.0.1:8765/api/observation
curl -fsS http://127.0.0.1:8765/api/frame/head.jpg -o head.jpg
```

1. Pass the current task, head image, needed wrist views and filtered robot readings to your model. Give it only the required tools. Exclude `/api/state`, operator WebSockets, composite screenshots, simulator scores, hidden object poses, masks and task scripts. The cockpit also serves diagnostic endpoints. Enforce route restrictions in your own client or proxy.
2. Ask for a single point in the original head image. Read width and height from the JPEG. Use column `u` and row `v` from the top left, with `0 ≤ u < width` and `0 ≤ v < height`. Convert any model grid or letterboxed input back to that image exactly once. Reject ambiguous, out-of-bounds or nonfinite points. Wrist previews may be resized. If available, `state.camera_shapes[camera]` gives the calibrated dimensions as `[height, width]`. Use the head image for the first targeting test.
3. After checking arming, hold, dry run, click-to-steer, clearance and queue state, follow the [action protocol](ACTION_PROTOCOL.md). POST once to `/api/observation/click_steer` with `camera="head"`, the measured `u` and `v`, `if_idle=true` and your `timeout_s`. For a transfer, use `drag_move` with `axis="z"` to lower, then send `action` with `{"action":"grasp"}`. Check the grip. Lift with a separate Z drag. Use `drag_move` with `axis="xy"` for horizontal motion at the current height. Lower with another Z drag, verify alignment and send `action` with `{"action":"release"}`. Wait for each receipt and recheck the image before the next command.
4. Read the receipt even on HTTP 400 or 409. If `motion.status` is `running`, track `motion.id` with `GET /api/observation/motion/{id}`. Inspect `motion.status` and `motion.code`. Stop on failure, timeout, rejection, interruption or lost feedback. An action can partially execute before an error. Never replay a POST on a lost response. After completion, obtain fresh robot readings and images to check the actual result. Leave reset, arming and hold release to the operator.

Poll locally for controller progress. Invoke the model again when a fresh observation requires a decision. For known distances, use a [direct SRL command](../prompts/SKYDIVE_TASKS.md) and check the final position without calling a provider.
