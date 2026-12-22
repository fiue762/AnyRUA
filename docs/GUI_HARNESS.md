# Autonomous X11 GUI Agent Guide

[Source code](../benchmarks/gui_harness/README.md) · [Demo Gallery](DEMOS.md) · [Model Integration](MODEL_INTEGRATION.md)

In addition to the built-in browser autopilot, **AnyRUA** includes a standalone X11 GUI runner (`benchmarks/gui_harness/`) that lets any vision-language model operate the live Chrome cockpit purely through real OS-level mouse and keyboard events while recording unedited full-screen video.

## How it works

```text
Live Browser Cockpit (1536×864 Chrome on Xvfb)
  │  Head & wrist camera screenshots + visible UI readouts + goal text
  ▼
Screen-Only Visual Observer (policy.py + enhanced.py)
  │  • Clean 50/100 coordinate grid for initial object & target anchoring
  │  • Compact visual landmarks + START|NOW visual diff strip
  │  • Objective UI readout deltas (signed height gap dZ, gripper opening)
  ▼
Any Vision-Language Model (e.g. zhipu:glm-4.6v)
  │  • Fast two-line response: short observation + one GUI command
  │  • Visual self-check when reporting `done`
  ▼
X11 XTest Mouse & Keyboard Driver (inputs.py + desktop.py)
  │  • Shift+Click hover, smooth XY drag, gripper buttons, typed SRL commands
  ▼
AnyRUA RGB-D Cockpit ──▶ Native Simulator (MuJoCo / SAPIEN / Isaac Sim)
```

## Key capabilities

1. **Unobstructed 50/100 coordinate grid**: Gives any VLM a clean visual coordinate frame on Turn 1 to localize both target objects and placement surfaces without cluttered label overlap.
2. **Smooth keyboard SRL vertical control**: Combines intuitive visual `hover` and `drag` with typed `SRL <arm> down/up <cm>` commands for arbitrary vertical travel and sub-millimetre precision.
3. **Closed-loop visual self-correction**: Side-by-side `START|NOW` frames, wrist close-ups, height deltas (`dZ`), and gripper opening transitions allow the model to spot missed grasps and recover autonomously.
4. **Built-in screen recording & verification**: Captures full-screen `1536×864` 20 FPS H.264 desktop video (`x11grab -draw_mouse 1`) and includes offline integrity scripts (`verify.py`, `video_check.py`) and unit tests ([tests/test_gui_harness.py](../tests/test_gui_harness.py)).

## Running tests locally

```bash
python -m pytest tests/test_gui_harness.py -ra
```
