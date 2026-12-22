<h1 align="center">AnyRUA</h1>

<p align="center">
  <strong>Turn any Vision-Language Model into a smooth Robot-Use Agent.</strong><br>
  Control simulated robots with mouse &amp; keyboard — or hand the exact same browser cockpit to any VLM API across LIBERO, RoboTwin 2.0, and RoboDojo.
</p>

<p align="center">
  <a href="https://fiue762.github.io/AnyRUA/">Project Page</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="#live-demos">Demos</a> ·
  <a href="#why-anyrua">Why AnyRUA</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="docs/CONTROLS.md">Controls</a> ·
  <a href="docs/MODEL_INTEGRATION.md">Connect Any Model</a> ·
  <a href="LICENSE">MIT</a>
</p>

## Live demos

Watch a vision model (**GLM-4.6V**) autonomously operate the live **AnyRUA** browser cockpit using only screen pixels and real mouse clicks, drags, and keyboard SRL inputs—with **zero task-specific training, zero human intervention, and zero hidden simulator shortcuts**. All previews play at **1× real-time speed** with no subtitles or cropping.

| LIBERO · Pick & Place (`libero_spatial:9`) | RoboTwin 2.0 · Cup Placement (`place_empty_cup`) | RoboDojo · Cluttered Pickup (`general_pickup`) |
| :---: | :---: | :---: |
| ![LIBERO pick bowl from cabinet and place on plate](assets/demos/libero-ls9.gif) | ![RoboTwin grasp empty cup and place on coaster](assets/demos/robotwin-cup.gif) | ![RoboDojo pick up conch shell on cluttered desk](assets/demos/robodojo-conch.gif) |
| Pick bowl from cabinet top → place on plate (71 s) | Grasp empty blue cup → set upright on coaster (111 s) | Identify & lift conch shell from cluttered tabletop (102 s) |

## Why AnyRUA

Most robot agents either require heavy VLA fine-tuning, lock you into a single closed model, or creep along with clunky step-by-step button taps. **AnyRUA** brings the computer-use agent experience natively to 3D robotics:

- **Smooth, direct visual control — not clunky button mashing**: Click directly on any object in the live camera feed (`pixel → depth → 3D → IK`), drag horizontally across the table, Shift+drag vertically, or issue centimetre-accurate SRL motions—powered by smooth **30 Hz velocity-inheriting RTC interpolation** and low-latency **Binary JPEG** video streaming.
- **Any model, zero training, ready in 60 seconds**: No datasets, no fine-tuning, and no vendor lock-in. Open the built-in **API** modal, paste a key for **Zhipu GLM**, **OpenAI**, **Claude**, **Gemini**, **Qwen-VL**, **DeepSeek**, **Kimi**, **SiliconFlow**, **OpenRouter**, or point to a local **Ollama / vLLM / OpenAI-compatible** server—click **Test Connection → Save & Use**, type a goal, and go. Manual mouse & keyboard teleoperation works out of the box with no API key.
- **One unified cockpit across major simulators — easy to extend**: Run **LIBERO (MuJoCo)**, **RoboTwin 2.0 (SAPIEN)**, and **RoboDojo (Isaac Sim)** through one identical browser interface on single Franka or dual-arm robots, with an **HTTP Action API**, **MCP Server**, and a clean ~30-line adapter interface ([examples/add_custom_benchmark.py](examples/add_custom_benchmark.py)) to plug in your own simulator or robot.
- **Human-AI shared interface & full visual transparency**: Humans and vision models use the exact same controls. Every cursor move, wrist-camera alignment, `pixel → depth → 3D → IK` projection, and SRL motion happens transparently right in front of you.

| Approach | Zero Training | Any VLM API | Smooth Mouse / Drag / SRL Cockpit | Multi-Simulator (MuJoCo / SAPIEN / Isaac) |
| --- | :---: | :---: | :---: | :---: |
| Desktop Computer-Use Agents (e.g. Freefall) | Yes | Yes | 2D desktop only | No |
| CLI / Code-Only Robot Agents | Yes | Partial | Terminal only | Limited |
| End-to-End VLA Frameworks | No | No | No | Task-specific checkpoints |
| **AnyRUA** | **Yes** | **Yes** | **Yes (3D RGB-D + 30 Hz RTC + SRL)** | **Yes (LIBERO + RoboTwin 2.0 + RoboDojo)** |

## More manipulation demos

![Successful manipulation demos across LIBERO, RoboDojo, and RoboTwin 2.0](assets/demos/showcase-15.jpg)

From bowls and stoves in **LIBERO**, to cluttered tabletop objects in **RoboDojo**, to cup placement, card manipulation, and contact tasks in **RoboTwin 2.0**, browse the complete gallery of full-screen recordings in [docs/DEMOS.md](docs/DEMOS.md).

## Quick start

Use **Python 3.12 or 3.13** for the cockpit. Bootstrap any native simulator into an isolated environment with `scripts/setup_sim.py` (automatically writes `anyrua.local.toml`), then launch with one command. Manual control needs no API key.

```bash
# 1. Bootstrap a simulator (preview commands first with --dry-run)
python3.12 scripts/setup_sim.py libero                        # LIBERO (MuJoCo)
python3.12 scripts/setup_sim.py robotwin --download-assets    # RoboTwin 2.0 (SAPIEN)
python3.12 scripts/setup_sim.py robodojo --accept-nvidia-eula # RoboDojo (Isaac Sim)

# 2. Launch the browser cockpit (reads anyrua.local.toml automatically)
python3.12 scripts/quickstart.py libero
python3.12 scripts/quickstart.py robotwin
python3.12 scripts/quickstart.py robodojo
```

Already have a simulator installed? Register it without reinstalling via `python3.12 scripts/setup_sim.py libero --env-tool existing --root ~/benchmarks/LIBERO --sim-python ~/envs/libero/bin/python`, or pass `--root` and `--sim-python` directly to `scripts/quickstart.py`.

Open [127.0.0.1:8765](http://127.0.0.1:8765). Append `--check` for a fast preflight or `--smoke` to load a task and verify RGB-D output without starting the UI.

[Save your paths](docs/NATIVE_SETUP.md#reuse-settings) · [Run on a remote GPU](docs/NATIVE_SETUP.md#on-the-gpu-host) · [Troubleshooting](docs/NATIVE_SETUP.md#diagnose-a-run)

<details>
<summary>Install the CLI first or explore model presets without a simulator</summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
anyrua list
anyrua doctor
```

`anyrua list` shows available simulator adapters and model presets. `anyrua doctor` checks your local environment. Live control requires a native simulator or [remote worker](docs/NATIVE_SETUP.md#keep-the-model-client-on-your-laptop).

</details>

## Controls at a glance

Make sure **Armed** and **Click to Steer** are enabled (with Hold and Dry Run off). Click any visible target in **Head Camera** and inspect the **Wrist Camera** after each move.

| Input | Effect |
| --- | --- |
| Click | Approach the clicked surface using calibrated RGB-D + IK |
| Alt / Option + click | Track a visible feature in the head view |
| Drag | Smooth horizontal XY motion keeping current height and grip |
| Shift + vertical drag | Smooth in-place vertical lift or descent |
| **G** / **V** | Close / open the gripper |
| **/** then `r up 12` | Execute centimetre-accurate SRL displacement or rotation |
| **Esc** | Hold motion immediately; press again within 0.8 s to stop the agent |

See [docs/CONTROLS.md](docs/CONTROLS.md) for all controls, keyboard shortcuts, and batch tooling.

## Connect any VLM or build on top of AnyRUA

1. **In-browser autopilot**: Click **API** in the cockpit, pick any cloud or local vision model, click **Test Connection → Save & Use**, enter a natural-language goal, and press **SkyDive**.
2. **Standalone OS-level GUI Agent**: Use [benchmarks/gui_harness/](benchmarks/gui_harness/README.md) to let any VLM drive the live Chrome cockpit directly via real Linux X11 mouse & keyboard events with full-screen video capture.
3. **Programmatic / external agents**: Drive AnyRUA from your own Python loop via the [HTTP Action Protocol](docs/ACTION_PROTOCOL.md) or connect coding/agent frameworks over [MCP](docs/NATIVE_SETUP.md#external-agents).

Hosted API providers receive camera screenshots and task text and may incur usage charges. Keep the cockpit on loopback and [protect your credentials](SECURITY.md).

| What you want to do | Guide |
| --- | --- |
| Connect GLM, Gemini, Claude, OpenAI, Qwen, Ollama, or vLLM | [Model Integration](docs/MODEL_INTEGRATION.md) · [Example Goals](prompts/SKYDIVE_TASKS.md) |
| Run the autonomous X11 GUI agent & screen recorder | [Autonomous GUI Agent Guide](docs/GUI_HARNESS.md) · [Demo Gallery](docs/DEMOS.md) |
| Control AnyRUA from Python or MCP | [HTTP Action Protocol](docs/ACTION_PROTOCOL.md) · [Python Client](scripts/check_actions.py) · [MCP](docs/NATIVE_SETUP.md#external-agents) |
| Plug in your own simulator or custom robot | [Adapter Guide](docs/ADDING_BENCHMARKS.md) · [Custom Example](examples/add_custom_benchmark.py) |

## License & acknowledgments

AnyRUA is released under the [MIT License](LICENSE). It builds on [Freefall](https://github.com/walidboulanouar/freefall) and retains the upstream MIT copyright notice. Third-party simulators (**LIBERO**, **RoboTwin 2.0**, **RoboDojo**) and model APIs carry their own licenses and terms.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Citation](CITATION.cff)
