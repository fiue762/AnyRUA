<h1 align="center">AnyRUA</h1>

<p align="center">
  <strong>让任意视觉大模型秒变丝滑的具身操控智能体（Robot-Use Agent）。</strong><br>
  一套统一的浏览器驾驶舱，用鼠标和键盘操控机器人，也能无缝交给任意 VLM API 接管 LIBERO、RoboTwin 2.0 与 RoboDojo。
</p>

<p align="center">
  <a href="https://fiue762.github.io/AnyRUA/">项目主页</a> ·
  <a href="README.md">English</a> ·
  <a href="#实拍演示">实拍演示</a> ·
  <a href="#为什么选择-anyrua">核心优势</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/CONTROLS.md">操作指南</a> ·
  <a href="docs/MODEL_INTEGRATION.md">接入任意模型</a> ·
  <a href="LICENSE">MIT</a>
</p>

## 实拍演示

以下演示全部由视觉模型（**GLM-4.6V**）**零训练、全自主**完成：模型仅看浏览器画面与界面可见读数，直接通过真实鼠标点击、拖拽和键盘 SRL 完成全套 3D 抓取与放置动作——**零人工干预、无任务特化脚本、无隐藏仿真特权**。下方均为 **1× 原速无字幕实拍**。

| LIBERO · 桌面搬运（`libero_spatial:9`） | RoboTwin 2.0 · 空杯落垫（`place_empty_cup`） | RoboDojo · 杂乱桌面抓取（`general_pickup`） |
| :---: | :---: | :---: |
| ![LIBERO 柜顶黑碗放到盘中](assets/demos/libero-ls9.gif) | ![RoboTwin 空杯放置到杯垫](assets/demos/robotwin-cup.gif) | ![RoboDojo 杂乱桌面抓取海螺](assets/demos/robodojo-conch.gif) |
| 从木柜顶抓起黑碗 → 稳放至白色盘中（71 秒） | 抓起蓝色空杯 → 垂直立放至木杯垫正中（111 秒） | 在多物杂乱桌面识别并提起海螺 10 cm（102 秒） |

## 为什么选择 AnyRUA

市面上很多机器人 Agent 要么必须收集海量数据微调 VLA、绑定单一闭源模型，要么只能靠按钮一格一格生硬点按。**AnyRUA** 把“像玩电脑一样丝滑操控”的 Computer-Use 体验完整带进了 3D 具身操控：

- **告别卡顿点按，动作连贯丝滑**：直接在实时相机画面上点击目标（自动完成 `像素 → 深度 → 3D → IK`）、水平拖拽平移、Shift 竖直升降，或键入厘米级精确 SRL 指令；底层结合 **30 Hz 速度继承 RTC 轨迹插值**与低延迟 **Binary JPEG** 视频流，让机械臂运动一气呵成。
- **真正 Any-Model、零训练、60 秒开跑**：不用训 VLA，也不绑定任何一家厂商。点开右上角 **API** 弹窗，贴入任意模型密钥（**智谱 GLM**、**OpenAI**、**Claude**、**Gemini**、**Qwen-VL**、**DeepSeek**、**Kimi**、**SiliconFlow**、**OpenRouter** 或本地 **Ollama / vLLM / OpenAI 兼容服务**），测试连通后输入自然语言目标即可接管；不填 API Key 也能直接用鼠标键盘流畅遥操作。
- **一套统一驾驶舱横跨三大仿真器，轻松扩展到你的机器人**：单臂 Franka 与双臂机器人共享完全相同的界面、手势、**HTTP Action API** 与 **MCP Server**，原生支持 **LIBERO（MuJoCo）**、**RoboTwin 2.0（SAPIEN）** 与 **RoboDojo（Isaac Sim）**，并可通过约 30 行适配器代码接入自定义仿真或真机（[examples/add_custom_benchmark.py](examples/add_custom_benchmark.py)）。
- **人机共驾、全链路视觉透明**：人类操作者与视觉模型使用完全相同的 GUI 控件。鼠标指针移动、点击对位、腕部相机特写、实时 `像素 → 深度 → 3D → IK` 读数与键盘 SRL 全部直观可见，拿来即用、调试直观。

| 方案路线 | 零训练即用 | 任意 VLM API | 丝滑鼠标 / 拖拽 / SRL 驾驶舱 | 统一支持多仿真器 |
| --- | :---: | :---: | :---: | :---: |
| 桌面 Computer-Use Agent（如 Freefall） | 是 | 是 | 仅 2D 桌面软件 | 否 |
| 命令行 / 纯代码型机器人 Agent | 是 | 部分 | 仅终端命令，无视觉交互 | 有限 |
| 端到端 VLA 训练框架 | 否 | 否 | 否 | 通常需按任务微调权重 |
| **AnyRUA** | **是** | **是** | **是（3D RGB-D + 30 Hz RTC + SRL）** | **是（LIBERO + RoboTwin 2.0 + RoboDojo）** |

## 更多成功演示一览

![LIBERO、RoboDojo 与 RoboTwin 2.0 跨环境成功实拍总览](assets/demos/showcase-15.jpg)

覆盖 **LIBERO**（搬碗入盘、放上灶台、关微波炉）、**RoboDojo**（杂乱桌面识别抓取各类日常物体）与 **RoboTwin 2.0**（空杯放杯垫、移走扑克牌、按压工具）等多样任务，完整高清原片索引与详情见 [docs/DEMOS.md](docs/DEMOS.md)。

## 快速开始

操作台需要 **Python 3.12 或 3.13**。先用 `scripts/setup_sim.py` 在独立环境中一键部署任一仿真器（自动生成 `anyrua.local.toml`），再一行启动驾驶舱；手动鼠标操控无需模型密钥。

```bash
# 1. 一键部署任一仿真器（加 --dry-run 可先预览完整安装命令）
python3.12 scripts/setup_sim.py libero                        # LIBERO (MuJoCo)
python3.12 scripts/setup_sim.py robotwin --download-assets    # RoboTwin 2.0 (SAPIEN)
python3.12 scripts/setup_sim.py robodojo --accept-nvidia-eula # RoboDojo (Isaac Sim)

# 2. 启动实时浏览器驾驶舱（自动读取 anyrua.local.toml）
python3.12 scripts/quickstart.py libero
python3.12 scripts/quickstart.py robotwin
python3.12 scripts/quickstart.py robodojo
```

如果本机已经装好仿真器，可用 `python3.12 scripts/setup_sim.py libero --env-tool existing --root ~/benchmarks/LIBERO --sim-python ~/envs/libero/bin/python` 直接登记复用，或在 `scripts/quickstart.py` 中直接传 `--root` 与 `--sim-python`。

启动后访问 [127.0.0.1:8765](http://127.0.0.1:8765)。命令末尾加 `--check` 可做环境自检，加 `--smoke` 可在不启动网页的情况下验证任务加载与 RGB-D 输出。

[保存本地路径配置](docs/NATIVE_SETUP.md#reuse-settings) · [远程 GPU 部署](docs/NATIVE_SETUP.md#on-the-gpu-host) · [常见问题排查](docs/NATIVE_SETUP.md#diagnose-a-run)

<details>
<summary>暂未安装仿真器？先安装 CLI 查看支持的适配器和模型预设</summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
anyrua list
anyrua doctor
```

`anyrua list` 查看支持的仿真适配器与模型预设，`anyrua doctor` 检查本机依赖。实时操控需要原生仿真器或[远程工作进程](docs/NATIVE_SETUP.md#keep-the-model-client-on-your-laptop)。

</details>

## 操作速查

确认 **Armed** 与 **Click to Steer** 已开启（Hold 与 Dry Run 关闭）。在 **Head Camera** 中点击清晰目标即可靠近，随后通过腕部相机画面观察对位。

| 操作 | 效果 |
| --- | --- |
| 单击 | 基于标定 RGB-D + IK 靠近点击表面 |
| Alt / Option + 单击 | 在主相机中跟踪可见特征 |
| 普通拖动 | 保持当前高度与夹爪开度，流畅水平平移 |
| Shift + 上下拖动 | 原地流畅升降 |
| **G** / **V** | 闭合 / 张开夹爪 |
| 按 **/** 再输入 `r up 12` | 通过底部 SRL 框执行厘米级精确位移或旋转 |
| **Esc** | 立即暂停运动；0.8 秒内再按一次停止智能体 |

完整操作说明与快捷键见 [docs/CONTROLS.md](docs/CONTROLS.md)。

## 接入任意模型与二次开发

1. **网页内一键接管**：点击驾驶舱右上角 **API**，选择任意云端或本地视觉模型，点击 **Test Connection → Save & Use**，输入目标文字后点 **SkyDive**。
2. **独立系统级 GUI 智能体**：使用 [benchmarks/gui_harness/](benchmarks/gui_harness/README.md) 让任意 VLM 通过 Linux X11 真实鼠标与键盘直接操控 Chrome 驾驶舱，并同步录制无字幕全屏视频。
3. **接入你自己的 Agent / 代码框架**：通过 [HTTP 动作协议](docs/ACTION_PROTOCOL.md) 用 Python 直接调用，或通过 [MCP Server](docs/NATIVE_SETUP.md#external-agents) 接入外部智能体生态。

使用云端模型 API 时会发送相机画面与任务文字并可能产生费用，请仅在本地或私有隧道监听驾驶舱并[妥善保护凭据](SECURITY.md)。

| 你想做什么 | 文档入口 |
| --- | --- |
| 接入 GLM、Gemini、Claude、OpenAI、Qwen、Ollama 或 vLLM | [模型接入指南](docs/MODEL_INTEGRATION.md) · [任务示例](prompts/SKYDIVE_TASKS.md) |
| 运行独立 X11 自主 GUI 智能体与录屏工具 | [自主 GUI 智能体指南](docs/GUI_HARNESS.md) · [成功演示画廊](docs/DEMOS.md) |
| 用 Python 或 MCP 编程控制 AnyRUA | [HTTP 动作协议](docs/ACTION_PROTOCOL.md) · [Python 客户端](scripts/check_actions.py) · [MCP](docs/NATIVE_SETUP.md#external-agents) |
| 接入你自己的仿真器或机器人 | [适配器开发指南](docs/ADDING_BENCHMARKS.md) · [扩展示例](examples/add_custom_benchmark.py) |

## 开源许可与致谢

AnyRUA 采用 [MIT 协议](LICENSE)开源，基于 [Freefall](https://github.com/walidboulanouar/freefall) 构建并保留上游 MIT 版权声明。各第三方仿真平台（**LIBERO**、**RoboTwin 2.0**、**RoboDojo**）与模型服务适用其各自许可与条款。

[参与贡献](CONTRIBUTING.md) · [安全说明](SECURITY.md) · [引用信息](CITATION.cff)
