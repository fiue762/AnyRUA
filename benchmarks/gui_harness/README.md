# AnyRUA Autonomous X11 GUI Runner (`benchmarks/gui_harness`)

Standalone X11 driver for letting any vision-language model control the live AnyRUA browser cockpit directly via OS-level mouse and keyboard events, with full-screen `1536×864` 20 FPS video capture.

## Files

| File | Role |
| --- | --- |
| `host.py` | Launches an isolated native simulator cockpit |
| `desktop.py` | Spawns Xvfb + Chrome kiosk + FFmpeg screen recorder and injects XTest mouse/keyboard events |
| `policy.py` | Screen-only prompts and fast two-line command parser |
| `enhanced.py` | Pixel-only 50/100 coordinate grid, compact visual landmarks, `START\|NOW` diff strip, and visible readout deltas |
| `inputs.py` | Executes one GUI action per turn via XTest without macros or command rewriting |
| `session.py` / `queue_run.py` | Episode driver and concurrent task queue runner |
| `example_plan.json` | Example multi-simulator task plan for LIBERO, RoboTwin 2.0, and RoboDojo |
| `verify.py` / `video_check.py` / `metrics.py` | Offline recording, event-chain, and video-decode verification utilities |

## Quick start

1. Install AnyRUA and at least one native simulator (see [docs/NATIVE_SETUP.md](../../docs/NATIVE_SETUP.md)), plus Linux GUI tools (`xvfb`, `ffmpeg`, `python-xlib`, and Chrome/Chromium via `ANYRUA_CHROME_BIN`).
2. Launch a persistent simulator host (e.g. `libero_spatial:9`):

```bash
mkdir -p state logs clips
python -u benchmarks/gui_harness/host.py ls9 libero libero_spatial:9 79
```

3. Run the autonomous GUI agent (passing your API key securely via stdin):

```bash
printf '%s\n' "$ZHIPU_API_KEY" | python -u benchmarks/gui_harness/queue_run.py benchmarks/gui_harness/example_plan.json 1
```

4. Inspect recordings and verify action/video integrity offline:

```bash
python benchmarks/gui_harness/verify.py
python benchmarks/gui_harness/video_check.py
```

See [docs/GUI_HARNESS.md](../../docs/GUI_HARNESS.md) and [docs/DEMOS.md](../../docs/DEMOS.md) for more details.
