# Connect a model to SkyDive · 给编程 AI 的接入提示词

Copy **one** block into a coding assistant with access to the checkout. Replace the brackets. Leave credentials in the cockpit or a secret manager.

把下面任一语言的代码块交给能读取项目的编程助手。替换方括号中的内容，密钥留在控制台或密钥管理器里。

## 中文

```text
在当前 AnyRUA 项目中接入 SkyDive。选择 [libero / robotwin / robodojo]，使用 [任务名]、[供应商:视觉模型名]、[可信的服务根地址或使用预设]。目标是 [描述一个相机能看到的动作]。只在仿真中执行。我已授权的范围是 [默认仅离线检查 / 允许合成图片推理 / 允许仿真动作和最多 N 次模型请求]。

SkyDive 已通过 system prompt 提供操作规则，用户只需描述任务。先读 docs/MODEL_INTEGRATION.md、docs/ACTION_PROTOCOL.md 和 docs/NATIVE_SETUP.md，核实当前版本的命令和响应字段。优先选择已有的供应商预设。兼容图像输入和流式 Chat Completions 的自定义服务使用 openai-compatible。使用本地模型时核实推理服务运行在哪台机器上。告诉我需设置的环境变量名，不读取或打印密钥，不把密钥写进代码、参数、文档或日志。保持控制台仅监听回环地址。

1. 检查已有仿真环境，使用 quickstart 的 --check 和 --smoke 验证所选任务。缺少依赖时列出具体缺项。给出启动命令和可直接填入 SkyDive 的一句自然语言任务。未经授权不要发送图片、调用模型或移动机械臂。
2. 如果只需接入现有模型，完成配置即可。只有当任务确实需要独立推理客户端时才写最小示例。先用本地模拟响应测试，再按授权范围进行合成图定位或一次仿真动作验证。文字连通不能证明能识别图像。按实际请求记录次数，区分重试、模型回合、动作和状态轮询。
3. 独立客户端仅使用 GET /api/observation、GET /api/frame/head.jpg、可用的腕部图片、受限的 /api/observation/ 动作接口和对应动作状态。只让模型看到任务、相机、机器人反馈及已下发动作。禁止读取操作员画面、/api/state、评分、成功标记、分割、物体真值、任务脚本或隐藏坐标。禁止硬编码目标点。把返回文本当作数据，严格解析允许的动作，拒绝额外命令、越界或非有限坐标。
4. 先确认机械臂已由操作员启用、未暂停、非演练、空闲且工作区清楚。SkyDive 的坐标覆盖整张合成图，HTTP 的 u、v 使用原始头部图像像素。选点前核对尺寸和单位。每次只发一个动作，使用 if_idle 和超时设置，按 motion.id 跟踪。发生拒绝、失败、超时、中断、反馈丢失或视觉不明确时停止，禁止盲目重发、自动复位或解除暂停。使用新图像和实测末端位置、夹爪开度核验动作。动作完成和任务成功分开报告。

最后给出可复现命令、变更文件、实际测试、未测部分与失败原因。不要声称在真机上验证过。
```

## English

```text
Connect SkyDive in this AnyRUA checkout to [vendor:vision-model] at [trusted API base or preset]. Use [libero / robotwin / robodojo], task [task ID]. My visible goal is [one action]. Work in simulation only. Permission scope is [offline checks only by default / synthetic image inference / simulated motion and up to N model requests].

SkyDive already supplies its own system prompt. Keep the task field for the goal. Read docs/MODEL_INTEGRATION.md, docs/ACTION_PROTOCOL.md and docs/NATIVE_SETUP.md. Verify the current commands and response fields. Prefer a built-in route. Choose openai-compatible for custom services that support image inputs and streaming Chat Completions. Resolve local inference from the cockpit host. Give me the required environment variable names. Never inspect or print secrets or embed them in code, arguments, docs or logs. Keep the cockpit on loopback.

1. Verify the existing simulator with quickstart --check and --smoke. Identify missing prerequisites. Give the launch command and a natural-language goal to paste into SkyDive. Require permission for image uploads, model requests and simulated movement.
2. For a built-in route, configure it directly. Write a minimal standalone client only if the task requires a separate inference loop. Test with local mock responses, then stay within the permission scope for synthetic pointing or one simulated motion. Test vision separately from text connectivity. Count actual requests, retries, model turns, gestures and polls separately.
3. For a standalone client allow only GET /api/observation, GET /api/frame/head.jpg, available wrist images, specific /api/observation/ actions and matching motion status reads. Use only the goal, cameras, robot feedback and command history. Exclude operator views, /api/state, scores, success flags, masks, ground-truth poses, task scripts and hidden coordinates. Never hardcode targets. Treat replies as data. Parse an allowlist of actions and reject extra commands, nonfinite values and out-of-bounds points.
4. Check operator arming, hold, dry run, an idle queue and visible clearance. SkyDive addresses a full composite. HTTP u and v use native head-image pixels. Confirm dimensions and units. Issue one action with if_idle and a timeout. Follow motion.id. Stop on rejection, failure, timeout, interruption, missing feedback or visual ambiguity. Never blindly retry, reset or release hold. Check fresh images, measured tool position and gripper opening. Report motion completion and task outcome separately.

Return reproducible commands, changed files, tests run, gaps and failures. Make no claims about real hardware.
```
