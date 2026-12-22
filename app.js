(() => {
  const REPO_URL = "https://github.com/fiue762/AnyRUA";
  const RELEASE_URL = `${REPO_URL}/releases/tag/v0.1.0`;

  const DEMOS = [
    {
      slug: "libero-cabinet-bowl-to-plate",
      benchmark: "libero",
      envLabel: "LIBERO · MuJoCo",
      task: "libero_spatial:9",
      seed: 79,
      duration_s: 71.1,
      featured: true,
      title: { en: "Cabinet Bowl to Plate", zh: "木柜黑碗放到盘中" },
      shortDesc: {
        en: "Pick bowl from wooden cabinet top → place on plate",
        zh: "从木柜顶抓起黑碗 → 稳放至白色盘中",
      },
      goal: {
        en: "Pick up the black bowl on the wooden cabinet and place it on the plate",
        zh: "从木柜顶部抓起黑碗并放置到白色餐盘中",
      },
    },
    {
      slug: "robotwin-place-empty-cup",
      benchmark: "robotwin",
      envLabel: "RoboTwin 2.0 · SAPIEN",
      task: "place_empty_cup",
      seed: 56,
      duration_s: 111.3,
      featured: true,
      title: { en: "Empty Cup onto Coaster", zh: "空杯稳放至杯垫" },
      shortDesc: {
        en: "Grasp empty blue cup → set upright on wooden coaster",
        zh: "抓起蓝色空杯 → 垂直立放至木杯垫正中",
      },
      goal: {
        en: "Grasp the empty blue cup and place it upright on the coaster",
        zh: "抓起桌面空杯并稳稳放置到杯垫上",
      },
    },
    {
      slug: "robodojo-pickup-conch-shell",
      benchmark: "robodojo",
      envLabel: "RoboDojo · Isaac Sim",
      task: "general_pickup",
      seed: 2,
      duration_s: 102.6,
      featured: true,
      title: { en: "Cluttered Conch Shell Pickup", zh: "杂乱桌面抓取海螺" },
      shortDesc: {
        en: "Identify & lift conch shell by 10 cm on cluttered tabletop",
        zh: "在多物杂乱桌面识别并垂直提起海螺 10 cm",
      },
      goal: {
        en: "Pick up the conch shell by 10 cm.",
        zh: "在杂乱桌面中识别海螺并抓起抬高 10 cm",
      },
    },
    {
      slug: "libero-ramekin-bowl-to-plate",
      benchmark: "libero",
      envLabel: "LIBERO · MuJoCo",
      task: "libero_spatial:5",
      seed: 75,
      duration_s: 133.1,
      title: { en: "Ramekin Bowl to Plate", zh: "烤碗上的黑碗放到盘中" },
      goal: {
        en: "Pick up the black bowl on the ramekin and place it on the plate",
        zh: "从白色小烤碗上抓起黑碗并放置到盘中",
      },
    },
    {
      slug: "libero-bowl-to-stove",
      benchmark: "libero",
      envLabel: "LIBERO · MuJoCo",
      task: "libero_goal:1",
      seed: 65,
      duration_s: 122.7,
      title: { en: "Put Bowl on Stove", zh: "将碗放到灶台上" },
      goal: {
        en: "Put the bowl on the stove",
        zh: "抓起桌面碗并平稳放到灶台区域",
      },
    },
    {
      slug: "libero-center-bowl-to-plate",
      benchmark: "libero",
      envLabel: "LIBERO · MuJoCo",
      task: "libero_spatial:2",
      seed: 64,
      duration_s: 152.1,
      title: { en: "Center Table Bowl to Plate", zh: "桌面中央黑碗入盘" },
      goal: {
        en: "Pick up the black bowl from table center and place it on the plate",
        zh: "从桌面中央抓起黑碗并放入白色盘中",
      },
    },
    {
      slug: "libero-close-microwave",
      benchmark: "libero",
      envLabel: "LIBERO · MuJoCo",
      task: "libero_90:33",
      seed: 53,
      duration_s: 122.8,
      title: { en: "Close the Microwave", zh: "关闭微波炉门" },
      goal: {
        en: "Close the microwave",
        zh: "操控机械臂推动并完全关闭微波炉门",
      },
    },
    {
      slug: "robotwin-move-playingcard-away",
      benchmark: "robotwin",
      envLabel: "RoboTwin 2.0 · SAPIEN",
      task: "move_playingcard_away",
      seed: 55,
      duration_s: 135.6,
      title: { en: "Move Playing Card Away", zh: "移走桌面扑克牌" },
      goal: {
        en: "Move playingcard away",
        zh: "拾取并移走桌面上的薄片扑克牌",
      },
    },
    {
      slug: "robotwin-click-bell",
      benchmark: "robotwin",
      envLabel: "RoboTwin 2.0 · SAPIEN",
      task: "click_bell",
      seed: 52,
      duration_s: 78.1,
      title: { en: "Press Tabletop Bell", zh: "按下桌面呼叫铃" },
      goal: {
        en: "Press the bell on the table.",
        zh: "精准对位并按下桌面上的金属呼叫铃",
      },
    },
    {
      slug: "robotwin-press-stapler",
      benchmark: "robotwin",
      envLabel: "RoboTwin 2.0 · SAPIEN",
      task: "press_stapler",
      seed: 51,
      duration_s: 136.2,
      title: { en: "Press Stapler", zh: "按压订书机" },
      goal: {
        en: "Press the stapler.",
        zh: "定位并垂直下压桌面上的订书机",
      },
    },
    {
      slug: "robotwin-click-alarmclock",
      benchmark: "robotwin",
      envLabel: "RoboTwin 2.0 · SAPIEN",
      task: "click_alarmclock",
      seed: 53,
      duration_s: 102.8,
      title: { en: "Press Alarm Clock Button", zh: "按下闹钟顶部按钮" },
      goal: {
        en: "Press the button on the alarm clock.",
        zh: "精准对准并按下闹钟顶部的控制按钮",
      },
    },
    {
      slug: "robodojo-pickup-mint-scissors",
      benchmark: "robodojo",
      envLabel: "RoboDojo · Isaac Sim",
      task: "general_pickup",
      seed: 0,
      duration_s: 116.4,
      title: { en: "Mint Green Scissors Pickup", zh: "抓取薄荷绿剪刀" },
      goal: {
        en: "Pick up the mint green scissors by 10 cm.",
        zh: "在杂乱桌面中找到薄荷绿剪刀并提起 10 cm",
      },
    },
    {
      slug: "robodojo-pickup-paint-roller",
      benchmark: "robodojo",
      envLabel: "RoboDojo · Isaac Sim",
      task: "general_pickup",
      seed: 8,
      duration_s: 148.0,
      title: { en: "Striped Paint Roller Pickup", zh: "抓取黄条纹滚筒刷" },
      goal: {
        en: "Pick up the paint roller with yellow stripes by 10 cm.",
        zh: "识别黄白条纹油漆滚筒并抓起抬高 10 cm",
      },
    },
    {
      slug: "robodojo-pickup-lavender-shovel",
      benchmark: "robodojo",
      envLabel: "RoboDojo · Isaac Sim",
      task: "general_pickup",
      seed: 1,
      duration_s: 164.8,
      title: { en: "Lavender Shovel Pickup", zh: "抓取淡紫色小铲子" },
      goal: {
        en: "Pick up the lavender plastic shovel by 10 cm.",
        zh: "在多物体场景中抓取淡紫色塑料小铲并提起 10 cm",
      },
    },
    {
      slug: "robodojo-pickup-noodle-cup",
      benchmark: "robodojo",
      envLabel: "RoboDojo · Isaac Sim",
      task: "general_pickup",
      seed: 6,
      duration_s: 139.4,
      title: { en: "Noodle Cup Pickup", zh: "抓取杯面碗" },
      goal: {
        en: "Pick up the noodle cup by 10 cm.",
        zh: "精准抓取桌面上的杯面并平稳提起 10 cm",
      },
    },
  ];

  const QUICKSTART_TABS = {
    libero: {
      code: `# 1. Bootstrap LIBERO (MuJoCo) in an isolated env (add --dry-run to preview)
python3.12 scripts/setup_sim.py libero

# 2. Launch the browser cockpit (reads anyrua.local.toml automatically)
python3.12 scripts/quickstart.py libero --task libero_spatial:9 --seed 79`,
      note: {
        en: "Open <code>http://127.0.0.1:8765</code>. Add <code>--check</code> for preflight or <code>--smoke</code> to verify RGB-D output headless.",
        zh: "启动后访问 <code>http://127.0.0.1:8765</code>。命令末尾加 <code>--check</code> 可环境自检，加 <code>--smoke</code> 可无界面校验 RGB-D 输出。",
      },
    },
    robotwin: {
      code: `# 1. Bootstrap RoboTwin 2.0 (SAPIEN) at tested commit + assets
python3.12 scripts/setup_sim.py robotwin --download-assets

# 2. Launch the dual-arm browser cockpit
python3.12 scripts/quickstart.py robotwin --task place_empty_cup --seed 56`,
      note: {
        en: "Same browser cockpit and mouse/keyboard controls on dual-arm tasks. Open <code>http://127.0.0.1:8765</code>.",
        zh: "双臂任务完全复用同一套浏览器驾驶舱与鼠标键盘手势，启动后访问 <code>http://127.0.0.1:8765</code>。",
      },
    },
    robodojo: {
      code: `# 1. Bootstrap RoboDojo (Isaac Sim) at tested commit
python3.12 scripts/setup_sim.py robodojo --accept-nvidia-eula

# 2. Launch the cluttered tabletop cockpit
python3.12 scripts/quickstart.py robodojo --task general_pickup --seed 2`,
      note: {
        en: "Already installed? Use <code>--env-tool existing --root ... --sim-python ...</code> to register without reinstalling.",
        zh: "本机已装好仿真器？给 <code>setup_sim.py</code> 加上 <code>--env-tool existing --root ... --sim-python ...</code> 即可直接登记复用。",
      },
    },
    cli: {
      code: `# Preview setup for all 3 simulators, or install CLI & run doctor
python3.12 scripts/setup_sim.py all --dry-run
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install .
anyrua list && anyrua doctor`,
      note: {
        en: "<code>anyrua list</code> displays available adapters & model presets; <code>anyrua doctor</code> checks local dependencies.",
        zh: "<code>anyrua list</code> 查看已注册适配器与模型预设，<code>anyrua doctor</code> 一键排查本机环境依赖。",
      },
    },
  };

  const I18N = {
    en: {
      "nav.demos": "Demos",
      "nav.why": "Capabilities",
      "nav.gallery": "Recordings",
      "nav.arch": "Architecture",
      "nav.quickstart": "Quick Start",
      "hero.eyebrow": "OPEN-SOURCE ROBOT-USE AGENT · MIT",
      "hero.title": 'Turn any vision model into a smooth <span class="editorial-accent">Robot-Use Agent</span>.',
      "hero.sub": "A unified live browser cockpit for smooth 3D robot manipulation — pilot directly with mouse and keyboard, or hand the exact same interface to any VLM API across LIBERO, RoboTwin 2.0, and RoboDojo.",
      "hero.ctaStart": "Get Started",
      "hero.ctaGallery": "Watch Recordings",
      "theater.live": "1× REAL-TIME · UNEDITED · NO SUBTITLES · ZERO TRAINING",
      "theater.fullscreen": "Expand",
      "spec.l1": "Control Loop",
      "spec.v1": "30 Hz Velocity-Inheriting RTC",
      "spec.l2": "Training Required",
      "spec.v2": "Zero · Any Cloud or Local VLM",
      "spec.l3": "Native Simulators",
      "spec.l4": "Integration",
      "why.kicker": "Why AnyRUA",
      "why.title": "Computer-use fluidity, built natively for 3D robotics.",
      "why.desc": "Most robot agents demand heavy VLA fine-tuning, lock you into a closed model, or creep along with clunky button taps. AnyRUA brings direct visual control to 3D manipulation.",
      "f1.title": "Smooth direct visual control — not clunky button mashing",
      "f1.body": "Click directly on any visible object (pixel → depth → 3D → IK), drag horizontally across the table, Shift+drag vertically, or issue cm-accurate SRL moves — driven by 30 Hz velocity-inheriting RTC interpolation and low-latency Binary JPEG video.",
      "f2.title": "Any model, zero training, ready in 60 seconds",
      "f2.body": "No datasets, no fine-tuning, no vendor lock-in. Open the built-in API modal, paste any cloud or local VLM key, click Test Connection → Save & Use, type a goal, and go. Manual mouse & keyboard teleoperation works immediately with no API key.",
      "f3.title": "One unified cockpit across major simulators",
      "f3.body": "Run LIBERO (MuJoCo), RoboTwin 2.0 (SAPIEN), and RoboDojo (Isaac Sim) through one identical interface on single Franka or dual-arm robots, with an HTTP Action API, MCP Server, and a ~30-line adapter interface.",
      "f4.title": "Human-AI shared interface & full visual transparency",
      "f4.body": "Humans and vision models share the exact same GUI controls. Every cursor move, wrist-camera close-up, live 3D projection readout, and SRL motion happens transparently right in front of you.",
      "eco.models": "Compatible VLM APIs",
      "gallery.kicker": "Recordings",
      "gallery.title": "Full-screen autonomous rollouts at 1× real time.",
      "gallery.desc": "Every clip below was recorded autonomously at 1× native speed with GLM-4.6V using only visible screen pixels and OS-level mouse & keyboard inputs — zero cuts, zero subtitles, zero hidden shortcuts.",
      "gallery.all": "All",
      "gallery.download": "Download 1536×864 Archive",
      "arch.kicker": "Architecture",
      "arch.title": "One deterministic pipeline from screen pixels to smooth 3D motion.",
      "arch.desc": "Whether piloted by a human hand, in-browser SkyDive autopilot, standalone OS-level X11 GUI agent, or external Python/MCP code, every command flows through the same motion core.",
      "arch.s1.t": "Human or Any VLM",
      "arch.s1.d": "Operate with mouse & keyboard, built-in browser autopilot, standalone X11 GUI harness, or Python/MCP.",
      "arch.s2.t": "Unified Browser Cockpit",
      "arch.s2.d": "Multi-view Head & Wrist feeds over Binary JPEG, Click-to-Steer, Drag, Shift+Drag, SRL bar, HTTP & MCP.",
      "arch.s3.t": "30 Hz RTC & RGB-D IK",
      "arch.s3.d": "Calibrated pixel → depth → 3D projection with velocity-inheriting trajectory interpolation and safety Hold.",
      "arch.s4.t": "Simulators & Custom Robots",
      "arch.s4.d": "Native worker bridges for LIBERO, RoboTwin 2.0, and RoboDojo — plus ~30-line custom benchmark adapters.",
      "adapter.label": "examples/add_custom_benchmark.py — Register a custom environment in ~30 lines",
      "adapter.view": "View on GitHub →",
      "qs.kicker": "Quick Start",
      "qs.title": "Up and steering in 60 seconds.",
      "qs.desc": "Requires Python 3.12 or 3.13 for the cockpit and any native simulator environment. Manual teleoperation works immediately without an API key.",
      "ctrl.title": "Controls at a Glance",
      "ctrl.sub": "Enable Armed and Click to Steer, click any target in Head Camera, and check the Wrist Camera after each move.",
      "ctrl.c1": "Approach clicked surface via calibrated RGB-D + IK",
      "ctrl.c2": "Track a visible feature in the head camera",
      "ctrl.c3": "Smooth horizontal XY motion at current height & grip",
      "ctrl.c4": "Smooth in-place vertical lift or descent",
      "ctrl.c5": "Close / open gripper",
      "ctrl.c6": "Centimetre-accurate SRL move or rotation",
      "ctrl.c7": "Hold motion immediately (press twice to stop agent)",
      "cmp.kicker": "Positioning",
      "cmp.title": "Designed for engineers building robot agents today.",
      "cmp.th1": "Approach",
      "cmp.th2": "Zero Training",
      "cmp.th3": "Any VLM API",
      "cmp.th4": "Smooth Mouse / Drag / SRL Cockpit",
      "cmp.th5": "Multi-Simulator",
      "cmp.r1.c1": "Desktop Computer-Use Agents (e.g. Freefall)",
      "cmp.r1.c2": "Yes",
      "cmp.r1.c3": "Yes",
      "cmp.r1.c4": "2D desktop only",
      "cmp.r1.c5": "No",
      "cmp.r2.c1": "CLI / Code-Only Robot Agents",
      "cmp.r2.c2": "Yes",
      "cmp.r2.c3": "Partial",
      "cmp.r2.c4": "Terminal only",
      "cmp.r2.c5": "Limited",
      "cmp.r3.c1": "End-to-End VLA Frameworks",
      "cmp.r3.c2": "No",
      "cmp.r3.c3": "No",
      "cmp.r3.c4": "No",
      "cmp.r3.c5": "Task-specific checkpoints",
      "cmp.r4.c1": "AnyRUA",
      "cmp.r4.c2": "Yes",
      "cmp.r4.c3": "Yes",
      "cmp.r4.c4": 'Yes (3D <span class="nowrap">RGB-D</span> + <span class="nowrap">30 Hz</span> RTC + SRL)',
      "cmp.r4.c5": "Yes (LIBERO + RoboTwin 2.0 + RoboDojo)",
      "docs.kicker": "Documentation",
      "docs.title": "Guides, protocols, and extensibility.",
      "docs.d1.t": "Connect Any Model",
      "docs.d1.d": "Configure Zhipu GLM, OpenAI, Claude, Gemini, Qwen, DeepSeek, Ollama, or vLLM in seconds.",
      "docs.d2.t": "Autonomous GUI Harness",
      "docs.d2.d": "Drive the live Chrome cockpit with real X11 mouse & keyboard events and full-screen capture.",
      "docs.d3.t": "HTTP Action API & MCP",
      "docs.d3.d": "Control robots programmatically from Python scripts or external coding & agent frameworks.",
      "docs.d4.t": "Add Custom Simulators",
      "docs.d4.d": "Wrap your own MuJoCo, SAPIEN, Isaac, or real robot backend with a ~30-line adapter.",
      "cta.title": "Start steering robots in 60 seconds.",
      "cta.desc": "Open-source under MIT. Pilot with mouse and keyboard immediately, or connect any cloud or local VLM API.",
      "cta.btn1": "View on GitHub",
      "cta.btn2": "Download v0.1.0 Demos",
      "footer.note": 'Released under the <a href="https://github.com/fiue762/AnyRUA/blob/main/LICENSE" target="_blank" rel="noopener">MIT License</a>. Built on <a href="https://github.com/walidboulanouar/freefall" target="_blank" rel="noopener">Freefall</a>. Third-party simulators (LIBERO, RoboTwin 2.0, RoboDojo) and model APIs carry their own licenses.',
      "btn.copy": "Copy",
      "btn.copied": "Copied",
      "modal.prev": "Prev",
      "modal.next": "Next",
      "modal.close": "Close",
      "modal.dl": "1536×864 Archive",
    },
    zh: {
      "nav.demos": "实拍演示",
      "nav.why": "核心优势",
      "nav.gallery": "全部实拍",
      "nav.arch": "系统架构",
      "nav.quickstart": "快速开始",
      "hero.eyebrow": "开源具身操控项目 · MIT 协议",
      "hero.title": '让任意视觉大模型<br>秒变丝滑的<span class="editorial-accent">具身操控智能体</span>',
      "hero.sub": "一套统一的实时浏览器驾驶舱：既可用鼠标键盘流畅遥操作，也能无缝交给任意 VLM API 接管 LIBERO、RoboTwin 2.0 与 RoboDojo。",
      "hero.ctaStart": "60 秒快速开始",
      "hero.ctaGallery": "查看全部实拍",
      "theater.live": "1× 原速实拍 · 无剪辑 · 无字幕 · 零训练",
      "theater.fullscreen": "放大播放",
      "spec.l1": "底层运动控制",
      "spec.v1": "30 Hz 速度继承 RTC 插值",
      "spec.l2": "训练与微调成本",
      "spec.v2": "零训练 · 接入任意云端 / 本地 VLM",
      "spec.l3": "原生支持仿真器",
      "spec.l4": "人机与程序接口",
      "why.kicker": "为什么选择 AnyRUA",
      "why.title": "把 Computer-Use 的丝滑操控，原生带进 3D 具身世界。",
      "why.desc": "市面上很多机器人 Agent 要么必须收集海量数据微调 VLA、绑定单一闭源模型，要么只能靠按钮一格一格生硬点按。AnyRUA 让任意视觉模型像用电脑一样自然操控机械臂。",
      "f1.title": "告别卡顿点按，动作连贯丝滑",
      "f1.body": "直接在实时相机画面上点击目标（自动完成 像素 → 深度 → 3D → IK）、水平拖拽平移、Shift 竖直升降，或键入厘米级精确 SRL 指令；底层结合 30 Hz 速度继承 RTC 轨迹插值与低延迟 Binary JPEG 视频流。",
      "f2.title": "真正 Any-Model、零训练、60 秒开跑",
      "f2.body": "无需数据采集、无需微调权重、不绑定厂商。点开右上角 API 弹窗，贴入任意云端或本地视觉模型密钥，测试连通后输入自然语言目标即可接管；不填密钥也能直接用鼠标键盘流畅遥操作。",
      "f3.title": "一套统一驾驶舱横跨三大仿真器，轻松扩展",
      "f3.body": "单臂 Franka 与双臂机器人共享完全一致的界面、手势、HTTP Action API 与 MCP Server，原生打通 LIBERO（MuJoCo）、RoboTwin 2.0（SAPIEN）与 RoboDojo（Isaac Sim），约 30 行代码即可接入你自己的仿真或真机。",
      "f4.title": "人机共驾、全链路视觉透明",
      "f4.body": "人类操作者与视觉模型使用完全相同的 GUI 控件。鼠标移动轨迹、腕部相机特写、实时像素到 3D/IK 读数与键盘 SRL 全部直观可见，拿来即用、调试直观。",
      "eco.models": "即插即用模型生态",
      "gallery.kicker": "全量实拍",
      "gallery.title": "1× 原速全屏自主操控实拍画廊。",
      "gallery.desc": "以下全部视频均由视觉模型（GLM-4.6V）在零训练条件下仅凭屏幕画面与真实鼠标键盘自主完成，全程无剪辑、无字幕、无隐藏仿真特权。",
      "gallery.all": "全部环境",
      "gallery.download": "下载 1536×864 高清原片包",
      "arch.kicker": "系统架构",
      "arch.title": "从屏幕像素到丝滑 3D 运动，一条清晰可控的闭环链路。",
      "arch.desc": "无论由人类鼠标操控、网页内 SkyDive 接管、独立 X11 系统级 GUI 智能体，还是你的 Python / MCP 程序调用，全部统一汇聚到同一套实时运动控制内核。",
      "arch.s1.t": "人类或任意 VLM",
      "arch.s1.d": "支持鼠标键盘手操、网页一键接管、独立 Linux X11 GUI 智能体，或外部 Python / MCP 客户端。",
      "arch.s2.t": "统一浏览器驾驶舱",
      "arch.s2.d": "Binary JPEG 低延迟双视角画面、点击趋近、拖拽平移、Shift 升降、SRL 指令框与 HTTP / MCP 接口。",
      "arch.s3.t": "30 Hz RTC 与 RGB-D IK",
      "arch.s3.d": "标定像素 → 深度 → 3D 反投影、速度继承轨迹插值与 Esc 瞬时安全悬停保护。",
      "arch.s4.t": "多仿真器与自定义机器人",
      "arch.s4.d": "原生桥接 LIBERO、RoboTwin 2.0 与 RoboDojo，并提供约 30 行自定义环境适配器接口。",
      "adapter.label": "examples/add_custom_benchmark.py — 约 30 行代码注册你自己的任务环境",
      "adapter.view": "在 GitHub 查看 →",
      "qs.kicker": "快速开始",
      "qs.title": "一行命令，60 秒启动实时操控。",
      "qs.desc": "驾驶舱需要 Python 3.12 或 3.13，并搭配任一原生仿真器环境；手动鼠标遥操作无需任何 API Key。",
      "ctrl.title": "操作速查",
      "ctrl.sub": "开启 Armed 与 Click to Steer 后，在 Head Camera 点击清晰目标即可靠近，并通过腕部相机观察对位。",
      "ctrl.c1": "基于标定 RGB-D + IK 自动靠近点击表面",
      "ctrl.c2": "在主相机画面中跟踪可见特征点",
      "ctrl.c3": "保持当前高度与夹爪开度，流畅水平平移",
      "ctrl.c4": "保持水平位置，原地流畅升降",
      "ctrl.c5": "闭合 / 张开夹爪",
      "ctrl.c6": "通过底部 SRL 框执行厘米级精确位移或旋转",
      "ctrl.c7": "立即悬停；0.8 秒内连按两次停止智能体",
      "cmp.kicker": "方案定位",
      "cmp.title": "面向今天就能直接跑起来、易于二次开发的开源具身底座。",
      "cmp.th1": "方案路线",
      "cmp.th2": "零训练即用",
      "cmp.th3": "任意 VLM API",
      "cmp.th4": "丝滑鼠标 / 拖拽 / SRL 驾驶舱",
      "cmp.th5": "统一支持多仿真器",
      "cmp.r1.c1": "桌面 Computer-Use Agent（如 Freefall）",
      "cmp.r1.c2": "是",
      "cmp.r1.c3": "是",
      "cmp.r1.c4": "仅 2D 桌面软件",
      "cmp.r1.c5": "否",
      "cmp.r2.c1": "命令行 / 纯代码型机器人 Agent",
      "cmp.r2.c2": "是",
      "cmp.r2.c3": "部分",
      "cmp.r2.c4": "仅终端命令，无视觉交互",
      "cmp.r2.c5": "有限",
      "cmp.r3.c1": "端到端 VLA 训练框架",
      "cmp.r3.c2": "否",
      "cmp.r3.c3": "否",
      "cmp.r3.c4": "否",
      "cmp.r3.c5": "通常需按任务微调权重",
      "cmp.r4.c1": "AnyRUA",
      "cmp.r4.c2": "是",
      "cmp.r4.c3": "是",
      "cmp.r4.c4": '是（3D <span class="nowrap">RGB-D</span> + <span class="nowrap">30 Hz</span> RTC + SRL）',
      "cmp.r4.c5": "是（LIBERO + RoboTwin 2.0 + RoboDojo）",
      "docs.kicker": "文档与协议",
      "docs.title": "模型接入、协议文档与二次开发指南。",
      "docs.d1.t": "接入任意模型",
      "docs.d1.d": "快速配置智谱 GLM、OpenAI、Claude、Gemini、Qwen、DeepSeek、Ollama 或 vLLM。",
      "docs.d2.t": "独立 X11 自主 GUI 智能体",
      "docs.d2.d": "让 VLM 通过真实 Linux X11 鼠标键盘直接操作 Chrome 驾驶舱并录制全屏实拍。",
      "docs.d3.t": "HTTP 动作协议与 MCP",
      "docs.d3.d": "用 Python 脚本或外部编码/智能体框架直接编程操控机械臂。",
      "docs.d4.t": "接入自定义仿真器",
      "docs.d4.d": "用约 30 行适配器封装你自己的 MuJoCo、SAPIEN、Isaac 或真机环境。",
      "cta.title": "60 秒启动你的具身操控驾驶舱",
      "cta.desc": "MIT 开源，零微调即可开跑。既可直接鼠标遥操作，也能无缝接入任意云端或本地视觉大模型。",
      "cta.btn1": "访问 GitHub 仓库",
      "cta.btn2": "下载 v0.1.0 演示包",
      "footer.note": '基于 <a href="https://github.com/fiue762/AnyRUA/blob/main/LICENSE" target="_blank" rel="noopener">MIT 协议</a> 开源，构建于 <a href="https://github.com/walidboulanouar/freefall" target="_blank" rel="noopener">Freefall</a> 之上。各第三方仿真平台（LIBERO、RoboTwin 2.0、RoboDojo）与模型服务适用其各自许可与条款。',
      "btn.copy": "复制",
      "btn.copied": "已复制",
      "modal.prev": "上一个",
      "modal.next": "下一个",
      "modal.close": "关闭",
      "modal.dl": "高清原片包 (1536×864)",
    },
  };

  let lang = (() => {
    const saved = localStorage.getItem("anyrua_lang");
    if (saved === "en" || saved === "zh") return saved;
    return (navigator.language || "").toLowerCase().startsWith("zh") ? "zh" : "en";
  })();

  const featuredDemos = DEMOS.filter((d) => d.featured);
  let activeHeroIdx = 0;
  let activeFilter = "all";
  let activeTermTab = "libero";
  let heroSpeed = 1;
  let modalIdx = -1;
  let modalSpeed = 1;

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function t(key) {
    return (I18N[lang] && I18N[lang][key]) || I18N.en[key] || key;
  }

  function formatDur(s) {
    return `${Math.round(s)}s`;
  }

  function setupReveals() {
    const els = $$(".reveal");
    if (!("IntersectionObserver" in window)) {
      els.forEach((el) => el.classList.add("in-view"));
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("in-view");
            io.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.02, rootMargin: "0px 0px 100px 0px" }
    );
    els.forEach((el) => io.observe(el));
    $$('a[href^="#"]').forEach((link) => {
      link.addEventListener("click", () => {
        els.forEach((el) => el.classList.add("in-view"));
      });
    });
  }

  function applyI18n() {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    $$("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      const val = t(key);
      if (el.hasAttribute("data-i18n-html")) {
        el.innerHTML = val;
      } else {
        el.textContent = val;
      }
    });
    $$(".lang-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.lang === lang);
    });
    renderHeroTabs();
    updateHeroCaption();
    renderGallery();
    renderTerminal();
    if (modalIdx >= 0) updateModalMeta();
  }

  function renderHeroTabs() {
    const wrap = $("#hero-switcher");
    wrap.innerHTML = featuredDemos
      .map(
        (d, idx) => `
      <button type="button" class="hero-tab ${idx === activeHeroIdx ? "active" : ""}" data-hero-idx="${idx}">
        <div class="hero-tab-top">
          <span class="hero-tab-env">${d.envLabel}</span>
          <span>${formatDur(d.duration_s)}</span>
        </div>
        <div class="hero-tab-title">${d.title[lang]}</div>
        <div class="hero-tab-desc">${d.shortDesc[lang]}</div>
      </button>
    `
      )
      .join("");

    $$("#hero-switcher .hero-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.heroIdx);
        if (idx !== activeHeroIdx) {
          activeHeroIdx = idx;
          loadHeroVideo();
          renderHeroTabs();
        }
      });
    });
  }

  function updateHeroCaption() {
    const d = featuredDemos[activeHeroIdx];
    $("#hero-task-code").textContent = `${d.task} · seed ${d.seed}`;
    $("#hero-goal-text").textContent = d.goal[lang];
  }

  function loadHeroVideo() {
    const d = featuredDemos[activeHeroIdx];
    const video = $("#hero-video");
    video.poster = `media/posters/${d.slug}.jpg`;
    video.src = `media/videos/${d.slug}.mp4`;
    video.playbackRate = heroSpeed;
    video.load();
    video.play().catch(() => {});
    updateHeroCaption();
  }

  function getFilteredDemos() {
    if (activeFilter === "all") return DEMOS;
    return DEMOS.filter((d) => d.benchmark === activeFilter);
  }

  function renderGallery() {
    const grid = $("#gallery-grid");
    const list = getFilteredDemos();
    grid.innerHTML = list
      .map((d) => {
        const globalIdx = DEMOS.indexOf(d);
        return `
        <button type="button" class="demo-card" data-demo-idx="${globalIdx}">
          <div class="demo-thumb">
            <img src="media/posters/${d.slug}.jpg" alt="${d.title[lang]}" loading="lazy" />
            <div class="play-overlay">
              <span class="play-circle" aria-hidden="true">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5.14v14l11-7-11-7z"/></svg>
              </span>
            </div>
            <span class="dur-chip">${formatDur(d.duration_s)}</span>
          </div>
          <div class="demo-meta">
            <span class="demo-env">${d.envLabel}</span>
            <span>${d.task}</span>
          </div>
          <h3 class="demo-title">${d.title[lang]}</h3>
          <p class="demo-goal">${d.goal[lang]}</p>
        </button>
      `;
      })
      .join("");

    $$("#gallery-grid .demo-card").forEach((card) => {
      card.addEventListener("click", () => openModal(Number(card.dataset.demoIdx)));
    });
  }

  function renderTerminal() {
    const cfg = QUICKSTART_TABS[activeTermTab];
    $("#term-code").textContent = cfg.code;
    $("#term-note").innerHTML = cfg.note[lang];
    $$(".term-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === activeTermTab);
    });
  }

  function openModal(idx) {
    modalIdx = (idx + DEMOS.length) % DEMOS.length;
    const d = DEMOS[modalIdx];
    const backdrop = $("#video-modal");
    const video = $("#modal-video");
    video.poster = `media/posters/${d.slug}.jpg`;
    video.src = `media/videos/${d.slug}.mp4`;
    video.playbackRate = modalSpeed;
    updateModalMeta();
    backdrop.classList.add("open");
    document.body.style.overflow = "hidden";
    video.load();
    video.play().catch(() => {});
  }

  function updateModalMeta() {
    const d = DEMOS[modalIdx];
    $("#modal-sim-badge").textContent = d.envLabel;
    $("#modal-title").textContent = d.title[lang];
    $("#modal-task").textContent = `${d.task} · seed ${d.seed} · ${formatDur(d.duration_s)}`;
    $("#modal-goal").textContent = d.goal[lang];
    $("#modal-dl-link").href = RELEASE_URL;
  }

  function closeModal() {
    const backdrop = $("#video-modal");
    const video = $("#modal-video");
    video.pause();
    video.removeAttribute("src");
    video.load();
    backdrop.classList.remove("open");
    document.body.style.overflow = "";
    modalIdx = -1;
  }

  function wireCopy(btnSel, getText) {
    const btn = $(btnSel);
    if (!btn) return;
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(getText());
        const label = btn.querySelector(".copy-label");
        btn.classList.add("copied");
        if (label) label.textContent = t("btn.copied");
        setTimeout(() => {
          btn.classList.remove("copied");
          if (label) label.textContent = t("btn.copy");
        }, 1600);
      } catch (_) {}
    });
  }

  function init() {
    $$(".lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        lang = btn.dataset.lang;
        localStorage.setItem("anyrua_lang", lang);
        applyI18n();
      });
    });

    $$("[data-hero-speed]").forEach((btn) => {
      btn.addEventListener("click", () => {
        heroSpeed = Number(btn.dataset.heroSpeed);
        $("#hero-video").playbackRate = heroSpeed;
        $$("[data-hero-speed]").forEach((b) =>
          b.classList.toggle("active", Number(b.dataset.heroSpeed) === heroSpeed)
        );
      });
    });

    $("#hero-open-modal").addEventListener("click", () => {
      const idx = DEMOS.indexOf(featuredDemos[activeHeroIdx]);
      openModal(idx);
    });

    $$(".filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeFilter = btn.dataset.filter;
        $$(".filter-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderGallery();
      });
    });

    $$(".term-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTermTab = btn.dataset.tab;
        renderTerminal();
      });
    });

    wireCopy("#copy-term-btn", () => QUICKSTART_TABS[activeTermTab].code);
    wireCopy("#copy-adapter-btn", () => $("#adapter-code").textContent);

    $$("[data-modal-speed]").forEach((btn) => {
      btn.addEventListener("click", () => {
        modalSpeed = Number(btn.dataset.modalSpeed);
        $("#modal-video").playbackRate = modalSpeed;
        $$("[data-modal-speed]").forEach((b) =>
          b.classList.toggle("active", Number(b.dataset.modalSpeed) === modalSpeed)
        );
      });
    });

    $("#modal-close-btn").addEventListener("click", closeModal);
    $("#modal-prev-btn").addEventListener("click", () => openModal(modalIdx - 1));
    $("#modal-next-btn").addEventListener("click", () => openModal(modalIdx + 1));
    $("#video-modal").addEventListener("click", (e) => {
      if (e.target.id === "video-modal") closeModal();
    });

    document.addEventListener("keydown", (e) => {
      if (modalIdx < 0) return;
      if (e.key === "Escape") closeModal();
      else if (e.key === "ArrowLeft") openModal(modalIdx - 1);
      else if (e.key === "ArrowRight") openModal(modalIdx + 1);
    });

    applyI18n();
    loadHeroVideo();
    setupReveals();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
