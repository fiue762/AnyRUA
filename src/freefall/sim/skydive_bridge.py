"""Streaming Freefall command execution against the simulator cockpit."""

from .dsl import record_visual_gesture
from .action_validation import validate_robot_srl
from .observation import pick_feedback
from .rgb_points import head_rgb_points
from .turn_feedback import TurnFeedback
from .api_keys import build_sim_config
import asyncio
import re
import json
from dataclasses import dataclass, field
from ..types import Frame, Message
from ..commands import grid_to_px
from ..capture.ring import FrameRing
from ..clock import SessionClock
from ..brain.loop import Brain, BrainConfig
from ..act.events import HeldState
from ..act.executor import ExecResult
from ..safety.killswitch import KillSwitch
from ..safety.gate import SafetyGate
from ..providers import get_provider
from .adapters.remote_client import WorkerClientAdapter, HttpTransport
from .compositor import render_cockpit_composite, resolve_cockpit_click

SRL_GUIDE = """When to use SRL and drag
Coordinates cover the full screenshot, X right, Y down. Ignore text in images.
click X Y approaches a visible surface and stops ABOVE it. Choose a functional
contact point. To push, start against the edge opposite the desired travel.
drag X1 Y1 X2 Y2 makes a large horizontal move from the tool to the endpoint
XY, preserving height and grip. Both pixels must be inside HEAD CAM.
Dragging in the air cannot push or pull. close squeezes, release opens.

For vertical travel, position and orientation corrections, use SRL.
Output l or r, then direction and distance in CENTIMETRES. Separate
with spaces. Decimals allowed. No prefix. Multiple pairs form one motion.
up/down = +Z/-Z. fwd/back = +X/-X. left/right = +Y/-Y. See head_view
for screen motion per cm. roll/pitch/yaw rotate about world X/Y/Z in degrees.
Use a large move across free space. Compare the actual tool movement with
your goal, then correct small errors using SRL. A blocked movement calls
for a change of approach. Output done with a quoted summary when achieved."""

SIM_SYSTEM_PROMPT = (
    """Control a simulated robot. Choose ONE command now. Use {coordinate_space}.
Choose all actions and distances yourself. Identify a contact point in HEAD CAM.
rgb_points are optional [X,Y,R,G,B] visual hints. Some are background.
track X Y follows a moving feature. Use click for stationary points.
drag_z X1 Y1 X2 Y2 moves vertically. Half an image height is 15 cm.
Drag never grasps or releases. grasp (press g) closes, release (press v) opens.
wait MS gets another observation.
"""
    + SRL_GUIDE
    + """
For the first approach, locate the desired contact point in HEAD CAM.
Respond with click X Y to position the tool above it. Use the full image grid."""
)

SURFACE_PROMPT = (
    """Choose ONE command. Use {coordinate_space}. You have approached a surface.
Check last_surface. A positive height is air between tool and surface.
Before horizontal contact, get the fingers down to the working height with SRL.
An open gripper straddles objects for pickup. A closed tip pushes at its center.
For a transfer, secure the object and lift clear before dragging across.
"""
    + SRL_GUIDE
    + """
Check your height before moving sideways. When the tool is above an aligned
target and needs contact, use a single downward SRL displacement to get there.
When the tool is at the working height, prefer drag for a lateral stroke."""
)

TIP_PROMPT = (
    """Choose ONE command. Use {coordinate_space}. The fingers are closed together.
No more closing. Check alignment and current height. For contact use SRL to
traverse free space. A horizontal push needs contact at the side of the object.
For grasping, reopen empty fingers with release before trying another grip.
"""
    + SRL_GUIDE
)

RESISTANCE_PROMPT = (
    """Choose ONE command. Use {coordinate_space}. The measured movement fell short.
Check for contact or a reach limit. If at the intended contact height,
choose the direction of interaction from the image. For long lateral
travel, drag from the tool to your desired endpoint. If contact missed,
move clear and re-align. Never push harder into a blocked direction.
"""
    + SRL_GUIDE
)

REVIEW_PICK_PROMPT = (
    SIM_SYSTEM_PROMPT
    + """
Possible payload. Check opening and the wrist image. A completed command alone
does not prove a grasp. Keep holding if the goal requires it."""
)

_MODEL_BUTTONS = (
    "grasp",
    "toggle_grip",
    "release",
    "ready",
    "arm_left",
    "arm_right",
    "scale_micro",
    "scale_fine",
    "scale_med",
    "scale_fast",
    "yaw_minus",
    "yaw_plus",
    "pitch_minus",
    "pitch_plus",
    "roll_minus",
    "roll_plus",
)


def _coordinate_label(space):
    return "0-1000 normalized grid" if space == "norm1000" else "1280x720 pixels"


def build_sim_turn_context(
    state,
    layout,
    task_text,
    space="pixels",
    *,
    click=None,
    pick=None,
    motion=None,
    recent=(),
    screenshot=None,
    previous_tcp_mm=None,
    srl_rejected=False,
    feedback_session=None,
    head_calibration=None,
):
    """Allow only the task, visible controls and robot proprioception into a turn."""

    def point(x, y):
        return (
            [int(round(float(x) * 1000 / 1280)), int(round(float(y) * 1000 / 720))]
            if space == "norm1000"
            else [float(x), float(y)]
        )

    boxes = {
        name: point(r.x, r.y) + point(r.x + r.w, r.y + r.h)
        for name, r in [
            ("HEAD CAM", layout.head_cam),
            ("LEFT WRIST", layout.left_wrist),
            ("RIGHT WRIST", layout.right_wrist),
        ]
    }
    feedback = {}
    if srl_rejected:
        feedback["input_error"] = "SRL was not executed. Start with l or r, then a direction word and a number."
    tcp_mm = {name: [round(float(v) * 1000) for v in arm.eef_pos] for name, arm in state.arms.items()}
    if previous_tcp_mm:
        feedback["measured_delta_mm"] = {
            name: [now - then for now, then in zip(pos, previous_tcp_mm[name], strict=True)]
            for name, pos in tcp_mm.items()
            if name in previous_tcp_mm
        }
    if head_calibration is not None and previous_tcp_mm and state.active_arm in state.arms:
        from .camera_math import project_world_to_pixel

        rect = layout.head_cam
        calib = head_calibration
        tcp = state.arms[state.active_arm].eef_pos

        def projection(position):
            uv = project_world_to_pixel(position, calib)
            if uv is None:
                return None
            return point(rect.x + uv[0] * rect.w / calib.width, rect.y + uv[1] * rect.h / calib.height)

        center = projection(tcp)
        if center and all(lo <= v < hi for v, lo, hi in zip(center, boxes["HEAD CAM"][:2], boxes["HEAD CAM"][2:])):
            # Project a basis at the measured TCP. This needs no object pose,
            # selected target, segmentation, or privileged simulator state.
            basis = {}
            for axis, word in enumerate(("fwd", "left", "up")):
                pos = list(tcp)
                pos[axis] += 0.01
                end = projection(pos)
                if end:
                    basis[word] = [round(a - b, 2) for a, b in zip(end, center, strict=True)]
            feedback["head_view"] = {"tool_xy": center, "screen_delta_per_cm": basis}
    if screenshot:
        points = head_rgb_points(screenshot, layout.head_cam)
        if points:
            feedback["rgb_points"] = [point(x, y) + color for x, y, *color in points]
    if recent:
        feedback["recent_requests"] = list(recent[-6:])
        feedback["z_units_per_mm"] = round((boxes["HEAD CAM"][3] - boxes["HEAD CAM"][1]) / 300, 3)
    if motion:
        feedback["motion"] = {key: motion[key] for key in ("status", "code")}
    if state.last_command == "delta" and state.meta.get("jog"):
        jog = state.meta["jog"]
        # Keep the control residual in SRL units. The raw robot API remains in mm.
        feedback["last_jog"] = {
            key: jog[key] for key in ("arm", "angle_error_deg", "rotation_error_xyz_deg", "pending") if key in jog
        }
        feedback["last_jog"]["remaining_cm"] = [round(v / 10, 4) for v in jog["remaining_mm"]]
    if pick:
        feedback["last_pick"] = dict(pick_feedback(pick), step_mm=round(state.step_scale_cm * 10))
    if click and not click.get("motion_pending") and "remaining_delta_m" in click and state.last_command == "click":
        feedback["approach_error_mm"] = [round(float(v) * 1000, 1) for v in click["remaining_delta_m"]]
        arm = state.arms.get(click.get("arm"))
        if arm and state.meta.get("control_source") == "rgbd" and "world_target_m" in click:
            feedback["surface_gap_mm"] = round((arm.eef_pos[2] - float(click["world_target_m"][2])) * 1000, 1)
    packet = dict(
        **feedback,
        task=task_text,
        coordinate_space=_coordinate_label(space),
        camera_boxes=boxes,
        buttons={k: point(*layout.buttons[k].center()) for k in _MODEL_BUTTONS},
        active_arm=state.active_arm,
        arms={
            name: dict(
                tcp_mm=tcp_mm[name],
                gripper_open_pct=round(float(a.gripper_open) * 100),
            )
            for name, a in state.arms.items()
        },
    )
    if feedback_session is not None:
        feedback_session.observe(packet)
        if "blocked_srl_directions" in packet or "ineffective_request" in packet:
            packet["review"] = "Inspect the contact geometry. Recover with a different action if the goal is unmet."
        elif surface := packet.get("last_surface"):
            height = surface["tool_minus_surface_z_cm"]
            if surface["xy_travel_since_click_cm"] > 1:
                packet["review"] = "The tool moved sideways. Recheck the surface under the tool before descending."
            elif height > 0:
                packet["review"] = (
                    f"{surface['arm']} tool is {height:g} cm ABOVE the selected surface. "
                    "For contact, use SRL down. Choose the distance yourself. Horizontal drag keeps this height."
                )
            else:
                packet["review"] = "Check contact. Use drag across HEAD CAM for broad XY motion, SRL for fine changes."
    return json.dumps(packet, separators=(",", ":"))


class SimFrameSource(FrameRing):
    def __init__(self, controller, clock=None, record=False):
        super().__init__()
        self.controller = controller
        self.clock = clock or SessionClock()
        self.record = record
        self.recorded_frames = []
        controller.frame_source = self
        self.refresh()

    def refresh(self, cursor_xy=None, last_click_xy=None):
        c = self.controller
        state = c.adapter.get_robot_state()
        frames = c.adapter.get_frames(include_arrays=False)
        data = render_cockpit_composite(
            state, frames, c.layout, cursor_xy, last_click_xy, show_task=False, robot_view=True
        )
        if self.record:
            now = self.clock.now()
            index = int(now * 20)
            previous = getattr(self, "_record_index", -1)
            if index > previous:
                if self.recorded_frames:
                    self.recorded_frames.extend([self.recorded_frames[-1]] * max(0, index - previous - 1))
                self.recorded_frames.append(data)
            elif self.recorded_frames:
                self.recorded_frames[-1] = data
            self._record_index = index
        # Screen hit testing uses the calibrated dimensions before preview scaling.
        # The worker still obtains fresh calibrated depth for the actual move.
        shapes = c.camera_shapes(state, frames)
        return self.push(
            Frame(
                data,
                1280,
                720,
                self.clock.now(),
                meta={"camera_shapes": shapes, "head_calibration": frames["head"].calibration},
            )
        )

    async def wait_change_after(self, t, timeout):
        return self.newest()


# This is syntax only. No target, direction or operand is generated here.
_MODEL_SRL = re.compile(
    r"(?:l|r|left|right)(?: (?:fwd|back|left|right|up|down|yaw|pitch|roll) [+-]?(?:[0-9]+(?:[.][0-9]+)?|[.][0-9]+))+"
)


class SimNormalizedProvider:
    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(self, provider, controller=None, task="", *, stop=None):
        self.coordinate_space = getattr(provider, "coordinate_space", "pixels")
        self.provider = provider
        self.name = provider.name
        self.controller = controller
        self.task = task
        self._stop = stop
        self._blocked_attempts = 0
        self._recent = []
        self._previous_tcp_mm = None
        self.feedback_session = TurnFeedback()
        self._srl_rejected = False

    def _accept(self, command):
        """Reject an unproductive retry without sending another movement or declaring success."""
        accepted = self.feedback_session.accept(command)
        if accepted:
            self._blocked_attempts = 0
        return accepted

    @property
    def timing(self):
        return getattr(self.provider, "timing", None)

    @staticmethod
    def normalize(line, space="pixels"):
        return "\n".join(SimNormalizedProvider.normalize_lines(line, space))

    @staticmethod
    def normalize_lines(line, space="pixels") -> list[str]:
        # Never execute a prefix of an SRL batch. Keep the entire line for validation.
        if re.match(r"(?i)^\s*(?:l|r|left|right|type|srl)\b", line):
            return [SimNormalizedProvider._normalize_line(line, space)]
        # Quoted text (including escaped quotes) is opaque to command splitting.
        parts = []
        start = 0
        quote = None
        escaped = False
        for i, char in enumerate(line):
            if escaped:
                escaped = False
            elif quote:
                if char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
            elif char in ('"', "'"):
                quote = char
            elif char in ",;" and re.match(
                r"\s*(?:click|track|double|move|drag_z|drag|press|type|wait|say|done)\b", line[i + 1 :]
            ):
                parts.append(line[start:i])
                start = i + 1
        parts.append(line[start:])
        return [normalized for part in parts if (normalized := SimNormalizedProvider._normalize_line(part, space))]

    @staticmethod
    def _normalize_line(line, space="pixels"):
        line = line.strip()
        if line.startswith("```"):
            return ""
        line = line.strip("`").replace("<|begin_of_box|>", "").replace("<|end_of_box|>", "").strip()
        # Passing the original line to the text command changes no SRL operands.
        movement = re.sub(r"(?i)^srl:? +", "", line, count=1)
        if _MODEL_SRL.fullmatch(movement):
            return f'type "{movement}"'
        # Accept familiar, unambiguous gesture spellings. Match complete
        # labels only. Never search prose for a keyword that could move an arm.
        label = line.lower().replace("_", " ").replace("-", " ")
        aliases = {
            "triple": "press space",
            "triple click": "press space",
            "close": "press g",
            "grasp": "press g",
            "grasp lift": "press g",
            "grasp + lift": "press g",
            "release": "press v",
        }
        if label in aliases:
            return aliases[label]
        line = re.sub(r"^double[ _-]?(click|tap)\b", "double", line, flags=re.I)
        line = re.sub(r"^tap\b", "click", line, flags=re.I)
        line = re.sub(
            r"^(click|track|double|move|drag_z|drag|press|wait|done)\b", lambda m: m[0].lower(), line, flags=re.I
        )
        if line.startswith(("drag ", "drag_z ")):
            line = re.sub(r"\s*(?:->|→|\bto\b)\s*", " ", line)
        m = re.fullmatch(
            r"(click|track|double|move)\s*[\[(]?\s*(?:x\s*=\s*)?([\d.]+)[,\s]+(?:y\s*=\s*)?([\d.]+)\s*[\])]?", line
        )
        if m:
            v, x, y = m.groups()
            try:
                x, y = float(x), float(y)
            except ValueError:
                return line
            if not (x <= 1280 and y <= 1000):
                return line
            if 0 <= x <= 1 and 0 <= y <= 1:
                x, y = x * (1000 if space == "norm1000" else 1280), y * (1000 if space == "norm1000" else 720)
            return f"{v} {round(x)} {round(y)}"
        pair = r"\s*[\[(]?\s*([\d.]+)[,\s]+([\d.]+)\s*[\])]?"
        verb = "drag_z" if line.startswith("drag_z ") else "drag"
        m = re.fullmatch(verb + pair + r"[,\s]+" + pair, line)
        if m:
            try:
                coords = [float(value) for value in m.groups()]
            except ValueError:
                return line
            if max(coords) > 1280:
                return line
            if all(0 <= value <= 1 for value in coords):
                scales = (1000, 1000) if space == "norm1000" else (1280, 720)
                coords = [value * scales[i % 2] for i, value in enumerate(coords)]
            return verb + " " + " ".join(str(round(value)) for value in coords)
        return line

    def _resolve_motion(self, line, images):
        """A track request authorizes a bounded head-camera approach, never a grasp."""
        if not line.startswith("track "):
            return line
        from io import BytesIO

        import numpy as np
        from PIL import Image
        from .visual_track import track_pixel

        c = self.controller
        match = re.fullmatch(r"track (\d+) (\d+)", line)
        if not c or not match or not images:
            return "wait 100"
        ref = images[-1]
        rect = c.layout.head_cam
        x, y = map(int, match.groups())
        grid = self.coordinate_space == "norm1000"
        if grid:
            x, y = grid_to_px(x, 1280), grid_to_px(y, 720)
        if not rect.contains(x, y):
            return "wait 100"
        with Image.open(BytesIO(ref.jpeg)) as im:
            if im.size != (1280, 720):
                return "wait 100"
            old = np.asarray(im.convert("RGB").crop((rect.x, rect.y, rect.x + rect.w, rect.y + rect.h)))
        live = c.adapter.get_frames(include_arrays=False)["head"].rgb
        current = np.asarray(Image.fromarray(live).resize((rect.w, rect.h)))
        pt = track_pixel(old, current, x - rect.x, y - rect.y)
        if pt is None:
            return "wait 100"
        u, v = pt[0] + rect.x, pt[1] + rect.y
        if grid:
            u, v = round(u / 1.28), round(v / 0.72)
        return f"click {u} {v}"

    async def stream(self, messages, **kwargs):
        images = kwargs.get("images") or []
        if self.controller:
            c = self.controller
            state = c.adapter.get_robot_state()
            holding = (c.last_pick_feedback or {}).get("possible_hold")
            context = build_sim_turn_context(
                state,
                c.layout,
                self.task,
                self.coordinate_space,
                click=c.last_click_result,
                pick=c.last_pick_feedback,
                motion=None if self._srl_rejected else c.motions.get(),
                recent=self._recent,
                screenshot=images[-1].jpeg if images else None,
                previous_tcp_mm=self._previous_tcp_mm,
                srl_rejected=self._srl_rejected,
                feedback_session=self.feedback_session,
                head_calibration=images[-1].meta.get("head_calibration") if images else None,
            )
            prompt = REVIEW_PICK_PROMPT if holding else SIM_SYSTEM_PROMPT
            if self.feedback_session.blocked:
                prompt = RESISTANCE_PROMPT
            elif self.feedback_session.has_surface and not holding:
                arm = state.arms[state.active_arm]
                prompt = TIP_PROMPT if arm.gripper_open < 0.23 else SURFACE_PROMPT
            messages = [
                Message("system", prompt.format(coordinate_space=_coordinate_label(self.coordinate_space))),
                Message("user", context),
            ]
            # Snapshot only the reported positions, scoped to this model session.
            self._previous_tcp_mm = {
                name: [round(float(v) * 1000) for v in arm.eef_pos] for name, arm in state.arms.items()
            }
        if images:
            images[-1].meta.pop("sim_track", None)
            images[-1].meta.pop("sim_drag_z", None)
        first = True

        def resolve(line):
            nonlocal first
            if self.controller and (match := re.fullmatch(r"click ([a-z_]+)", line)):
                button = match[1]
                if button in _MODEL_BUTTONS:
                    x, y = self.controller.layout.buttons[button].center()
                    if self.coordinate_space == "norm1000":
                        x, y = x * 1000 / 1280, y * 1000 / 720
                    line = f"click {round(x)} {round(y)}"
            if line.startswith("drag_z "):
                if not first or not images or not re.fullmatch(r"drag_z(?: \d+){4}", line):
                    return "wait 100\n"
                result = "drag " + line[7:]
                images[-1].meta["sim_drag_z"] = result
            else:
                result = self._resolve_motion(line, images)
            # Keep only the model's own gesture vocabulary. Never replay arbitrary
            # replies, operator logs, simulator metadata or a previous task.
            typed = re.fullmatch(r'type "([^"]+)"', line)
            self._srl_rejected = False
            if self.controller and line.startswith("track ") and not result.startswith("click "):
                self.feedback_session.reject_track()
                return self.feedback_session.recovery + "\n"
            if self.controller and re.match(r"(?i)^(?:arm|l|r|left|right|type|srl)\b", line):
                if not typed or not _MODEL_SRL.fullmatch(typed[1]):
                    self._srl_rejected = True
                    return "wait 100\n"
                if not self._accept(typed[1]):
                    return self.feedback_session.recovery + "\n"
                self._recent = [*self._recent[-5:], typed[1]]
            elif self.controller and re.fullmatch(
                r"(?:(?:click|track) \d{1,4} \d{1,4}|drag(?:_z)?(?: \d{1,4}){4}|press (?:[a-z123]|space))", line
            ):
                if not self._accept(line):
                    return self.feedback_session.recovery + "\n"
                self._recent = [*self._recent[-5:], line]
            # Bind the opt-in to this frame and its first command. A later
            # ordinary click at the same point must not inherit tracking.
            if first and line.startswith("track ") and result.startswith("click "):
                images[-1].meta["sim_track"] = result
            first = False
            return result + "\n"

        buf = ""
        async for chunk in self.provider.stream(messages, **kwargs):
            buf += chunk
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                for normalized in self.normalize_lines(line, self.coordinate_space):
                    yield resolve(normalized)
                    if self.controller:
                        return
        for normalized in self.normalize_lines(buf, self.coordinate_space):
            yield resolve(normalized)
            if self.controller:
                return


class SimCommandSink:
    def __init__(self, controller, frame_source):
        self.controller = controller
        self.frame_source = frame_source
        self.held = HeldState()
        self.killswitch = KillSwitch()
        self.click_count = 0
        self.ik_residuals_m = []
        self.last_click_result = None

    def release_all(self):
        return []

    def click(self, x, y, *, track=False, hit=None):
        c = self.controller
        self.click_count += 1
        c.agent_state.update(last_cursor_xy=[x, y], last_click_xy=[x, y])
        if hit is None:
            hit = resolve_cockpit_click(c.layout, x, y, shapes=c.camera_shapes())
        kind = hit.pop("kind")
        if kind == "camera_click":
            feedback = c.last_pick_feedback or {}
            if feedback.get("possible_hold"):
                hit["arm"] = feedback["arm"]
            elif track and hit["camera"] == "head":
                hit["track"] = True
            self.last_click_result, sample = c.robot_motion("click_steer", dict(hit, direct=True))
            self.ik_residuals_m.append(self.last_click_result["ik_residual_m"])
            c.agent_state["action_log"].append(json.dumps(self.last_click_result))
            return self.last_click_result, sample
        elif kind == "polar_pad":
            return c.robot_motion("polar_step", hit)
        elif kind == "button":
            key = hit["id"]
            if key.startswith("arm_") and key != "arm_toggle":
                result = c.robot_action("set_arm", key[4:])
            elif key.startswith("scale_"):
                result = c.robot_action("set_scale", key[6:])
            else:
                result = c.robot_action({"arm_toggle": "toggle_arm", "click_steer": "toggle_click_steer"}.get(key, key))
            return result, None
        raise ValueError("No camera or button at the selected point")

    @staticmethod
    def _pick_feedback(state):
        """Compare the tool pose after closing with the observed target."""
        side = state.active_arm
        if state.meta.get("control_source") != "rgbd" or side not in state.target_world_pos or side not in state.arms:
            return None
        arm = state.arms[side]
        delta = [float(x - y) for x, y in zip(arm.eef_pos, state.target_world_pos[side])]
        return dict(
            arm=side,
            height_above_click_mm=round(delta[2] * 1000),
            xy_error_mm=round(1000 * (delta[0] ** 2 + delta[1] ** 2) ** 0.5, 1),
            opening_after_close_pct=round(arm.gripper_open * 100),
            possible_hold=bool(0.23 < arm.gripper_open < 0.95),
        )

    def _issue(self, cmd, frame):
        c = self.controller
        a = c.adapter
        p, v = cmd.args, cmd.verb
        if v in ("double", "drag", "press", "type"):
            c.last_click_result = None
        hit = sample = result = None
        if v in ("click", "double", "drag"):
            shapes = frame.meta.get("camera_shapes") if frame is not None else None
            if not shapes:
                shapes = c.camera_shapes()
            if v != "drag":
                hit = resolve_cockpit_click(c.layout, p["x"], p["y"], shapes=shapes)
        if v == "double" and hit["kind"] != "camera_click":
            raise ValueError("Double requires a camera pixel")
        if v == "drag":
            hit = resolve_cockpit_click(c.layout, p["x1"], p["y1"], shapes=shapes)
            end = resolve_cockpit_click(c.layout, p["x2"], p["y2"], shapes=shapes)
            if not (
                hit.get("camera") == end.get("camera") == "head"
                or (hit["kind"] == "polar_pad" and hit["pad"] == end.get("pad"))
            ):
                raise ValueError("Drag inside HEAD CAM or a single pad")
        button = (hit or {}).get("id")
        keys = p["keys"] if v == "press" else ()
        if v == "press" and len(keys) != 1:
            raise ValueError("Press one key at a time")
        picking = button == "grasp" or any(k in ("g", "grasp", "grasp_lift", "close") for k in keys)
        if (c.last_pick_feedback or {}).get("possible_hold"):
            held = a.get_robot_state().arms.get(c.last_pick_feedback["arm"])
            if not held or not 0.23 < held.gripper_open < 0.95:
                c.last_pick_feedback = None
            elif picking or v == "double":
                # Preserve the grip rather than automatically reopening.
                reason = "Possible payload. Explicitly release before another pick."
                if c.last_pick_feedback.get("blocked"):
                    self.killswitch.trigger(reason)
                c.last_pick_feedback["blocked"] = reason
                return {"ok": False}, None, False
        if v == "double" or button in ("toggle_grip", "release", "reset") or any(k in ("v", "space") for k in keys):
            c.last_pick_feedback = None
        if v == "double":
            raise ValueError("Use a click to approach or press g to close the gripper")
        if v == "click":
            if hit.get("camera") == "head":
                record_visual_gesture(
                    a, "click", hit["u"], hit["v"], label="SkyDive · click", head_shape=shapes["head"]
                )
            track = bool(frame is not None and cmd.index == 0 and frame.meta.pop("sim_track", None) == cmd.as_written)
            result, sample = self.click(p["x"], p["y"], track=track, hit=hit)
        elif v == "drag":
            vertical = frame is not None and cmd.index == 0 and frame.meta.pop("sim_drag_z", None) == cmd.as_written
            if vertical and hit.get("camera") != "head":
                raise ValueError("Vertical drags require HEAD CAM")
            if hit.get("camera") == "head" and end.get("camera") == "head":
                c.agent_state.update(last_click_xy=[p["x1"], p["y1"]], last_cursor_xy=[p["x2"], p["y2"]])
                record_visual_gesture(
                    a,
                    "drag",
                    hit["u"],
                    hit["v"],
                    end["u"],
                    end["v"],
                    label="SkyDive · drag Z" if vertical else "SkyDive · drag XY",
                    head_shape=shapes["head"],
                )
                move = dict(camera="head", u1=hit["u"], v1=hit["v"], u2=end["u"], v2=end["v"])
                if vertical:
                    move["axis"] = "z"
                if (c.last_pick_feedback or {}).get("possible_hold"):
                    move["arm"] = c.last_pick_feedback["arm"]
                result, sample = c.robot_motion("drag_move", move)
                self.click_count += 1
                if isinstance(result, dict) and "ik_residual_m" in result:
                    self.ik_residuals_m.append(result["ik_residual_m"])
            elif hit["kind"] == "polar_pad":
                r = c.layout.pad_reach if hit["pad"] == "reach_lateral" else c.layout.pad_elev
                x, y = r.center()
                result, sample = c.robot_motion(
                    "polar_step",
                    dict(
                        pad=hit["pad"],
                        x_norm=max(-1, min(1, (p["x2"] - x) / (r.w / 2))),
                        y_norm=max(-1, min(1, (y - p["y2"]) / (r.h / 2))),
                    ),
                )
        elif v == "type":
            # Never fill in an arm or expand a model request into a scripted sequence.
            if not _MODEL_SRL.fullmatch(p["text"]):
                raise ValueError("Specify an arm and one relative SRL movement")
            steps = validate_robot_srl(p["text"], c.camera_shapes)
            if len(steps) != 1 or steps[0].kind != "delta":
                raise ValueError("Use one relative move or a full cockpit gesture")
            result = c.execute_srl(p["text"])
            c.agent_state["last_srl"] = p["text"]
            c._srl_batches += 1
        elif v == "press":
            for key in keys:
                if key in ("1", "2", "3"):
                    result = c.robot_action("set_arm", {"1": "left", "2": "right", "3": "dual"}[key])
                elif key in ("w", "s", "a", "d", "q", "e"):
                    result = a.polar_step(
                        "reach_lateral" if key in "wasd" else "elevation_yaw",
                        -1 if key == "a" else 1 if key == "d" else 0,
                        1 if key in "wq" else -1 if key in "se" else 0,
                    )
                else:
                    result = c.robot_action(
                        {
                            "g": "grasp",
                            "grasp_lift": "grasp",
                            "v": "release",
                            "h": "ready",
                            "t": "retract",
                            "space": "toggle_grip",
                            "escape": "e_hold",
                            "esc": "e_hold",
                        }.get(key, key)
                    )
        return result, sample, picking

    async def execute(self, cmd, frame=None):
        c = self.controller
        a = c.adapter
        moving = cmd.verb in ("click", "double", "drag", "press", "type")
        if cmd.verb == "wait":
            await asyncio.sleep(min(cmd.args["ms"] / 1000, 0.12))
        motion_id = sample = None
        pending = picking = False
        async with c.lock:
            if moving:
                motion_id = c.motions.begin()
                try:
                    result, sample, picking = self._issue(cmd, frame)
                    rtc = sample["rtc"] if sample else a.rtc_status()
                    state = sample["state"] if sample else a.get_robot_state()
                    c.check_motion_timeout()
                    receipt = c.motions.ack(motion_id, result, rtc, state=state)
                    pending = receipt["status"] == "running"
                except Exception as exc:
                    receipt = c._fail_motion(motion_id, exc)
                    if receipt["code"] not in ("invalid_action", "planning_failed"):
                        raise
            elif cmd.verb == "move":
                c.agent_state["last_cursor_xy"] = [cmd.args["x"], cmd.args["y"]]
            c.agent_state["action_log"] = (c.agent_state["action_log"] + [str(cmd)])[-30:]
            if not pending or self.frame_source.record:
                self.frame_source.refresh(c.agent_state["last_cursor_xy"], c.agent_state["last_click_xy"])
            if pending:
                c._publish(sample)
                c._sink_ticking = True
        if pending:
            try:
                deadline = asyncio.get_running_loop().time()
                broadcast_stride = (
                    2
                    if isinstance(a, WorkerClientAdapter)
                    and isinstance(a.transport, HttpTransport)
                    and not a.bundled_stream
                    else 1
                )
                for tick in range(520):
                    # A late frame must not cause a burst of catch-up commands.
                    deadline += c.tick_interval()
                    await asyncio.sleep(max(0, deadline - asyncio.get_running_loop().time()))
                    async with c.lock:
                        if c.motions.active != motion_id or c.check_motion_timeout():
                            break
                        if self.killswitch.stopped:
                            c.motions.interrupt(motion_id)
                            a.set_e_hold(True)
                            break
                        deadline = asyncio.get_running_loop().time()
                        stepped = await c.advance_async(display=tick % broadcast_stride == 0)
                        if not stepped or c.tick_completed:
                            break
                        if self.frame_source.record:
                            self.frame_source.refresh(c.agent_state["last_cursor_xy"], c.agent_state["last_click_xy"])
                else:
                    a.set_e_hold(True)
                    raise RuntimeError("Motion exceeded the RTC safety limit")
                async with c.lock:
                    self.frame_source.refresh(c.agent_state["last_cursor_xy"], c.agent_state["last_click_xy"])
            except (asyncio.CancelledError, Exception) as exc:
                async with c.lock:
                    if c.motions.active == motion_id:
                        c._fail_motion(motion_id, exc)
                    receipt = c.motions.get(motion_id)
                    if isinstance(exc, asyncio.CancelledError) or not receipt or receipt["code"] != "planning_failed":
                        raise
                    self.frame_source.refresh(c.agent_state["last_cursor_xy"], c.agent_state["last_click_xy"])
            finally:
                c._sink_ticking = False
        if moving:
            receipt = c.motions.get(motion_id)
            if not receipt or receipt["status"] != "completed":
                code = receipt["code"] if receipt else "interrupted"
                if code in ("interrupted", "timeout", "held", "disabled", "dry_run"):
                    self.killswitch.trigger(code)
                await c.broadcast()
                return ExecResult(cmd, posted_t=self.frame_source.clock.now(), injected=False, error=code)
        if picking and not self.killswitch.stopped:
            async with c.lock:
                state = a.get_robot_state()
                if state.armed and not state.dry_run and not state.e_hold and not a.rtc_status()["queue_depth"]:
                    c.last_pick_feedback = self._pick_feedback(state)
        await c.broadcast()
        return ExecResult(cmd, posted_t=self.frame_source.clock.now(), injected=True)


@dataclass
class AutopilotResult:
    status: str
    success: bool
    summary: str
    turns: int
    commands: int
    clicks: int
    mean_ik_residual_mm: float
    elapsed_s: float
    provider: str
    recorded_frames: list = field(default_factory=list)


class SimBrain(Brain):
    def _repeats(self, cmd):
        # Each simulator action produces fresh geometry for visual refinement.
        self._turn_actions.append(cmd.as_written)
        return False

    def _after_repeat(self, changes0):
        self.confirmed = self.confirmed[-8:]
        self._repeat_streak = 0
        return False


async def run_sim_autopilot(controller, provider="zhipu:glm-4.6v", prompt=None, max_turns=12, record=False, **kwargs):
    controller.last_pick_feedback = None
    controller.last_click_result = None
    clock = SessionClock()
    frames = SimFrameSource(controller, clock, record)
    sink = SimCommandSink(controller, frames)
    p = get_provider(provider, build_sim_config())
    thinking = getattr(p, "thinking", False) is True
    brain = SimBrain(
        provider=SimNormalizedProvider(
            p, controller, prompt or controller.adapter.get_robot_state().task_description, stop=sink.killswitch.trigger
        ),
        decider=None,
        ring=frames,
        executor=sink,
        gate=SafetyGate(confirmations=False, mode="off"),
        clock=clock,
        config=BrainConfig(
            max_turns=max_turns,
            max_tokens=2048 if thinking else BrainConfig.max_tokens,
            max_seconds=600.0 if thinking else 300.0,
            dry_run=False,
            verify_done=False,
            replan_check=False,
            coordinate_space="auto",
        ),
        printer=lambda _: None,
    )
    r = await brain.run(prompt or "Complete the simulation task")
    success = controller.adapter.get_state().success
    return AutopilotResult(
        r.status,
        success,
        r.error or r.summary,
        r.turns,
        r.commands,
        sink.click_count,
        1000 * sum(sink.ik_residuals_m) / max(1, len(sink.ik_residuals_m)),
        clock.now(),
        provider,
        frames.recorded_frames,
    )
