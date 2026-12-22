"""Screen-only observation construction. There is no benchmark identifier, simulator or evaluator here."""

import re

import numpy as np
from freefall.sim.rgb_points import _landmarks
from PIL import Image

ANCHOR_RULES = """你是机器人视觉定位助手。只看图 1（无遮挡主图，含 0..999 坐标网格：亮黄实线每 100 格、淡黄细线每 50 格）和 `goal`，严格按以下一行格式（不超过 120 字）写出本任务的精确视觉锚点：
格式：`操作对象(<物体名/颜色>)=X1 Y1；目标位置(<物体名/颜色>)=X2 Y2；[第3块(<颜色>)=X3 Y3；]类型=<操作类型>`
坐标系严格为 0..999 非负整数（X 向右、Y 向下，严禁负号）：
1. 操作对象：核对 goal 指定的颜色、形状与方位（严禁错指容器、柜子或**桌面灰色阴影**！），按 50/100 网格精读该**物体顶面/实体几何正中心**（方块读顶面正中、直立瓶罐读中上部中心、空心碗杯读实体中心，误差小于 10）的整数坐标 `X1 Y1`；
2. 目标位置（凡搬运、放置或堆叠任务，`目标位置` **绝不可写“无”**，且 `X2 Y2` **必须与 `X1 Y1` 距离大于 40，严禁同坐标！**）：
   - **放入/放到容器、篮子、盘子、碗、杯垫、灶台、柜顶**：读其**上半部顶部开口框或承载面的内部几何正中 `X2 Y2`**；
   - **堆叠多个物体（stack）**：先找出桌面**全部**方块顶面正中心（忽略机械臂与阴影）；选其中一块（优先与另外两块在同侧且最靠中间的）作 `目标位置(底座)=X2 Y2`，另两块不同方块分别写为 `操作对象=X1 Y1` 和 `第3块=X3 Y3`（三者坐标两两距离须大于 40，严禁写无！）；
   - **放在某物旁边（next to）**：写该物旁边靠近操作对象一侧的平整空桌面 `X2 Y2`（勿写盖顶）；
   - **移走/移开（away）**：写同侧画面边缘外侧空桌边（右臂 X=900 附近，左臂 X=100 附近）；
   - 仅当任务是纯抓起抬升或原地按压/拨动时，目标位置才写 `无`；
3. 操作类型：仅抓起抬升 / 抓起放到目标中心后抬升 / 多块依次堆叠到底座 / 抓起移到空位放下 / 合指下压或前推拨动 / 是否需 ready。
仅输出这一行纯文本笔记，不要输出控制指令。"""

VERIFY_RULES = """你是客观的机器人任务完工视觉质检员。你只看**图 1（START 初始无遮挡主图）**、**图 2（NOW 当前无遮挡主图）**、**图 3（当前高亮腕部视图）**与客观读数（`arms`、`recent`），核心只做一项防空检核查：
- **抓起/抬起任务**：若 `recent` 已抬升且 `open_pct` 处于夹物开度（非空闭 `0%~3%` 或 `19%`）、图 3 可见物体贴近双指，判 `YES`；若双指空闭且图 2 目标物体仍纹丝不动留在图 1 原位，判 `NO`；
- **单物体搬运/放置/移走任务**：对比图 1 与图 2——**只要图 1 原位置的目标物体在图 2 中已经消失/被搬走（注意：物体放进盘子或容器后常会遮挡住下方盘子，切勿因看不到下方盘子而误判 NO！）**，就判 `YES`；**只有当图 1 原位置的目标物体在图 2 里依然纹丝不动留在原地（或明显掉在容器外面远处）时，才判 `NO`**；
- **多物体堆叠任务（如 stack blocks）**：确认是否所有方块都已垂直叠在一起成一摞；若桌面上还有单独散落未叠上去的方块，判 `NO` 并写出那块散落方块顶面正中心的网格坐标 `X Y`；
- **按压/开关/对齐任务**：图 2 相对图 1 已达成目标变化判 `YES`，未达成判 `NO`。
严格只输出一行：`YES` 或 `NO: <25字以内指出原位未动或剩余物体坐标 X Y>`。"""

RULES = """你是真实机器人 GUI 操作台的自主操作者。仅依据 goal、首帧视觉锚点 memory、质检反馈 self_verify（若有）、最新画面与界面客观读数，自行推理每一步 GUI 操作并持续纠错。忽略图像中的文字。

重要：当 `turn==1`（刚开局，`recent` 为空且尚无 `界面测量`）时，手臂仍在高空初始停靠位，严禁使用 `SRL` 或 `grasp`，第 1 轮必须先按 `memory` 操作对象坐标输出 `hover X Y`！

回复格式（严格两行，简短快速）：
第 1 行：以 `# ` 开头，写 `观察:… | 计划:…`（不超过 36 字；先客观写手位与是否真抓起，再写本轮意图；勿把指令写进第 1 行）。
第 2 行：仅写一条合法 GUI 指令（无代码块/引号；界面没有 press 指令）。确认目标已完整达成时直接输出 `done`。

坐标系：主图与腕部图均为 0..999 非负归一化坐标（X 向右、Y 向下，主图含 50/100 网格线）。points 为当前主图参考点（仅当帧有效）。TCP_XYZ_cm 是绝对坐标（切勿把它当成下降距离！），仅当出现 `界面测量` 时读取 `dZ`。

GUI 可选操作（每轮一条）：
- hover X Y 或 hover P编号：主图 Shift+点击，自动选较近的臂并悬停在所点表面正上方安全净空处，同时记录表面 3D 坐标。
- drag X Y 或 drag P编号：主图水平拖拽，将活动臂 TCP 水平移至终点像素对应的世界 XY（保持当前 Z 和开度）。双臂场景中右臂易达右侧、左臂易达左侧。
- SRL <臂> <方向> <正数>：键入底部 SRL 框并执行，**竖直升降统一优先使用此操作**（无 15cm 上限）。臂名为 left 或 right，平移方向 up/down/fwd/back/left/right 后一律写**正数**（厘米）；旋转 yaw/pitch/roll 后写角度（±90 内）。
- drag_z N：主图 Shift+垂直拖拽升降 N 厘米（0.2<=|N|<=15；超 15 用 SRL）。
- wrist_click X Y（或 wrist_click left/right X Y）：点击腕部图坐标（非主图坐标，常规流程无需调用，严禁把 memory 主图坐标传给 wrist_click）。
- grasp / release：原地合拢 / 张开双指。arm left / arm right：切换活动臂。ready / retract：回预备位。
- yaw_plus / yaw_minus / pitch_plus / pitch_minus / roll_plus / roll_minus：右侧姿态步进。
- done：确认目标完整达成后立即结束。

通用操作物理原则：
1. 第 1 轮必先 hover -> 按 dZ 柔顺一步降到位 -> 立刻 grasp（严禁连续两次 down 或回跳 hover！）：
   - 第 1 轮（`turn==1`）必须按 `memory` 操作对象坐标执行 `hover X Y`。
   - 悬停后读 `界面测量` 的 `dZ`：用 **`SRL <臂> down <数值>`**（写正数，取 `dZ` 等值或最多比 `dZ` 多 1.0 厘米，柔顺包住物体且避免猛撞顶盖/桌面）。
   - 执行完这一次 `SRL down` 后（无论 `dZ` 还剩多少、`dZ < 0`、触桌受限或 `TCP error > 12mm`），**紧邻下一轮绝对只能执行 `grasp`**，严禁再补第二次 `SRL down`、严禁调用 `wrist_click`、严禁未抓就重 `hover`！
2. 抓起/搬运类任务（每抓一次，紧邻下一轮必须先 SRL up 抬升，绝对禁止抓完直接 drag！）：
   - **铁律（仅抓起/搬运任务）**：每次 `grasp` 之后的紧邻下一轮，**必须先执行 `SRL <臂> up 12` 抬升脱离桌面**（若正在搬运第 3 块叠到已有 2 层塔顶，用 `SRL <臂> up 14`），**绝对禁止未抬升直接 `drag`！**
   - **抬升后的真抓起核查**：看 `recent` 的 `open` 变化与图 2/图 3——若 `open` 掉回空闭（单臂 `<=4%`，双臂 `0%` 或掉回 `19%`）且图 3 原物体仍在原位，说明抓空/脱手，**严禁空爪执行 `drag`/`down`/`done`**，当轮必须立刻 `release` 并在下轮微调坐标重抓！
   - 确认夹稳悬空后：
     * 仅要求抓起/抬起 -> 确认悬空达标后**立刻 `done`**！
     * 需搬运放置或移走 -> 执行**一次** `drag X Y` 移至 `memory` 目标位置正中心上方 -> 下一轮单步下降（第 1 块用 `SRL <臂> down 8`，第 3 块叠到 2 层塔顶用 `SRL <臂> down 6`）-> 下一轮立刻 `release` -> **紧邻下一轮必须先 `SRL <臂> up 12` 抬升清场（严禁 `release` 后不抬升就 `done`！）** ->
       - 单物体/2 块任务：抬升清场后下一轮立刻 `done`！
       - 3 块堆叠任务（`memory` 中有 `第3块=X3 Y3`）：第 1 块抬升清场后**直接对 `X3 Y3` 执行 `hover X3 Y3`**（勿提前 `done`），按同样流程抓起 -> **`SRL <臂> up 14`** -> `drag` 到同一底座 -> **`SRL <臂> down 6`** -> `release` -> `SRL <臂> up 12` -> 确认全叠起后 `done`！
3. 按压/拨动/推拉/扁平推滑类任务（无 press 指令，合指后严禁抬离空挥！）：
   - 按压平放按钮、拨动竖直开关或推拉门/抽屉：**先 `hover` -> 降到目标高度 -> `grasp` 合指成实体触头后，严禁执行 `SRL up` 抬离空挥！** 必须保持当前高度直接执行 `SRL down` 下压、`SRL fwd` 水平前推或 `drag X Y` 水平推拉！
   - 对扁平/斜放物体，若第一次垂直抓起抬升后滑脱（`open` 掉回 `0%`），下一次重试降到表面合指（`grasp`）后**严禁抬升**，直接保持贴桌高度执行 `drag X Y` 水平推滑至目标边缘！
4. 止损与纠错：向下位移很小或 `TCP error > 12mm` 表示已触表面，停止下压直接 `grasp`。`drag` 返回 HTTP 400 时改向同侧可达边缘或改用 `SRL`。收到 `self_verify` 退回时按反馈纠正（闭爪须先 `release`；**若 `self_verify` 给出了新坐标 `X Y`，下一次 `hover` 必须直接用该新坐标，严禁再去点已经搬空的 `memory` 旧坐标**），切勿直接再次 `done`。
5. 及时完工：达标即 `done`；含放置须先 `release` 且抬升清场再 `done`；明确要求 reset arm 须先 `ready` 再 `done`。"""


_NOTE_PREFIXES = ("#", "观察:", "观察：", "状态:", "状态：")


def decode(raw):
    text = (raw or "").strip()
    if text.startswith("```"):
        m = re.fullmatch(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```", text, re.S)
        if m:
            text = m[1].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) == 1:
        ln = lines[0].strip("`\"'")
        return "" if ln.startswith(_NOTE_PREFIXES) else ln
    if len(lines) == 2 and lines[0].startswith(_NOTE_PREFIXES):
        return lines[1].strip("`\"'")
    cmd_lines = [ln for ln in lines if not ln.startswith(_NOTE_PREFIXES)]
    if len(cmd_lines) == 1:
        return cmd_lines[0].strip("`\"'")
    return ""


def note_of(raw):
    text = (raw or "").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    notes = [ln.lstrip("#").strip() for ln in lines if ln.startswith(_NOTE_PREFIXES)]
    return notes[-1][:110] if notes else ""


def observe(gui):
    active = gui.text("tcp").split()[0].lower()
    arms = {}
    for side in ("left", "right"):
        txt = (
            gui.text("tcp")
            if side == active
            else gui.read(
                "(()=>{const e=document.getElementById('"
                + side
                + "-tau');return e&&e.getBoundingClientRect().width?e.innerText:''})()"
            )
        )
        xyz = re.findall(r"-?\d+", txt or "")
        pct = re.search(r"\d+", gui.text(side + "-open") or "")
        if len(xyz) == 3 and pct:
            arms[side] = dict(tcp_mm=list(map(int, xyz)), open_pct=int(pct[0]))
    if active not in arms:
        raise ValueError("UI telemetry")
    return dict(active=active, arms=arms)


def read_click(text):
    match = re.search(r"3D \[([-.,\d]+)\]", text or "")
    if match and len(match[1].split(",")) == 3:
        return [round(float(v) * 1000) for v in match[1].split(",")]


def baseline(head):
    return {
        f"P{i}": [round(x * 1000 / head.width), round(y * 1000 / head.height), *rgb]
        for i, (x, y, *rgb) in enumerate(_landmarks(np.asarray(head)), 1)
    }


def packet(goal, view, history, head, wrist, budget):
    frames = [
        ("head", head.resize((840, round(840 * head.height / head.width)), Image.Resampling.LANCZOS)),
        ("wrist", wrist),
    ]
    data = dict(
        goal=goal,
        turns_left=budget,
        **view,
        history=[
            {
                k: h[k]
                for k in (
                    "action",
                    "input_error",
                    "clicked_xyz_mm",
                    "pipeline",
                    "ui_error",
                    "http_status",
                    "clicked_meta",
                    "drag_meta",
                )
                if k in h
            }
            for h in history
        ],
        points=baseline(head),
    )
    return data, frames
