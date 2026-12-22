"""Experiment driver. Simulator files are lifecycle and post-mortem evidence only."""

import asyncio
import fcntl
import hashlib
import io
import json
import os
import re
import sys
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

from desktop import Desktop
from inputs import execute
from policy import ANCHOR_RULES, RULES, VERIFY_RULES, decode, note_of, observe, packet, read_click

from freefall.providers import get_provider
from freefall.sim.api_keys import build_sim_config, set_runtime_credential
from freefall.types import Frame, Message


def wait(predicate, seconds=45):
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        if predicate():
            return
        time.sleep(0.04)
    raise TimeoutError("desktop synchronization")


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    tmp.replace(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def lines(path):
    return path.read_text().splitlines() if path.exists() else []


@asynccontextmanager
async def api_slot(slots=3):
    """Limit simultaneous GLM calls across isolated virtual desktops."""
    while True:
        for idx in range(slots):
            lock = Path("state", f"api-{idx}.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            try:
                yield
            finally:
                lock.close()
            return
        await asyncio.sleep(0.15)


class Episode:
    def __init__(self, plan, alias, variant):
        self.plan = json.loads(Path(plan).read_text())
        self.alias = alias
        self.variant = variant
        _, self.task, self.seed, order = next(row for row in self.plan["orders"] if row[0] == alias)
        assert variant in order
        self.trial = "-".join((self.plan["id"], alias, variant))
        self.out = Path("clips", self.trial)
        self.lock = self.state("lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.rules = RULES
        self.enhance = None
        self.enhanced_mod = None
        if variant != "A":
            import enhanced

            self.enhanced_mod = enhanced
            self.rules += enhanced.LEGEND
            self.enhance = enhanced.Observer()
        self.gui = None
        self.history = []
        self.memory = ""
        self.self_verify = ""
        self.verify_rejects = 0
        self.first_grid_frame = None
        self.first_grid_meta = None
        self.curr_head_raw = None
        self.report = dict(
            trial=self.trial,
            variant=variant,
            plan=self.plan,
            system=self.rules,
            turns=self.history,
            hashes={},
        )
        self.out.mkdir(exist_ok=False)
        host_script = Path("tools/host.py") if Path("tools/host.py").exists() else Path(__file__).parent / "host.py"
        for path in [Path(plan), host_script, *sorted(Path(__file__).parent.glob("*.py"))]:
            if path.name.startswith("._"):
                continue
            data = path.read_bytes()
            self.report["hashes"][path.name] = sha(data)
            (self.out / path.name).write_bytes(data)
        self.save()

    def state(self, ext):
        return Path("state", self.alias + "." + ext)

    def now(self):
        return round(time.monotonic() - self.gui.clock, 3)

    def save(self):
        if self.gui:
            self.report["events"] = self.gui.events
        atomic(self.out / "report.json", self.report)

    def reset(self):
        ready = self.state("ready")
        before = ready.stat().st_mtime_ns
        metadata = json.loads(ready.read_text())
        assert metadata["task"] == self.task
        if self.state("start").exists() and not self.state("verdict").exists():
            raise RuntimeError("host busy")
        assert not any(self.state(k).exists() for k in ["reset", "measure", "stop"])
        atomic(self.state("reset"), self.seed)
        wait(
            lambda: (
                not self.state("reset").exists() and ready.exists() and ready.stat().st_mtime_ns != before
            ),
            180,
        )
        initial = json.loads(ready.read_text())
        assert (
            initial["seed"] == self.seed
            and initial["task"] == self.task
            and initial["port"] == metadata["port"]
        )
        assert not initial["initial_success"] and initial["backend"].startswith("real-")
        assert not self.state("start").exists() and not self.state("verdict").exists()
        self.report["initial"] = initial
        self.offsets = {key: len(lines(self.state(key))) for key in ["http", "audit"]}
        self.save()
        return initial

    def frame(self, i, name, image):
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=90, subsampling=0)
        data = buf.getvalue()
        path = self.out / f"{i:02d}-{name}.jpg"
        path.write_bytes(data)
        return Frame(data, image.width, image.height, 0.0), dict(file=path.name, sha256=sha(data))

    def _crop_box(self, img, box):
        x, y, w, h = box
        return img.crop((round(x), round(y), round(x + w), round(y + h)))

    def build(self, i):
        gui = self.gui
        img = gui.capture()
        img.save(self.out / f"{i:02d}-screen.jpg", quality=90)
        head = self._crop_box(img, gui.layout["head"])
        wrist = img.crop((20, 611, 934, 771))
        view = observe(gui)
        data, pics = packet(
            gui.text("prompt"), view, self.history, head, wrist, self.plan["limit"] - i + 1
        )
        self.curr_head_raw = pics[0][1]
        if self.enhance:
            wrist_crops = {}
            for side in ("left", "right"):
                if side in view["arms"] and f"{side}_wrist" in gui.layout:
                    wrist_crops[side] = self._crop_box(img, gui.layout[f"{side}_wrist"])
            self.enhance.apply(data, pics, head, wrist, wrist_crops=wrist_crops)
        frames, images = zip(*(self.frame(i, name, pic) for name, pic in pics))
        data["turn"] = i
        if self.memory:
            data["memory"] = self.memory
        if self.self_verify:
            data["self_verify"] = self.self_verify
            self.self_verify = ""
        rec = dict(prompt=data, images=images, requests=[])
        self.history.append(rec)
        self.save()
        return rec, frames

    async def _call_api(self, engine, system_prompt, msg, frames, reqs_list, max_tokens):
        slots = int(self.plan.get("api_slots", 3))
        timeout_s = int(self.plan.get("request_timeout", 60))
        for delay in (0, 5, 15, 35):
            await asyncio.sleep(delay)
            req = dict(sent=self.now(), response="")
            reqs_list.append(req)
            try:
                async with api_slot(slots), asyncio.timeout(timeout_s):
                    req["issued"] = self.now()
                    async for part in engine.stream(
                        [Message("system", system_prompt), Message("user", msg)],
                        images=frames,
                        max_tokens=max_tokens,
                    ):
                        req["response"] += part
                req.update(
                    input_tokens=engine.timing.input_tokens, output_tokens=engine.timing.output_tokens
                )
                if req["response"].strip():
                    return req["response"]
                req["error"] = "empty"
            except Exception as e:
                req["error"] = type(e).__name__
                match = re.search(r"HTTP (\d{3})", str(e))
                if match:
                    req["http"] = int(match[1])
                print("provider", req["error"], req.get("http"), flush=True)
                if req.get("http") in (401, 403):
                    break
            finally:
                req["received"] = self.now()
                self.save()
        raise RuntimeError("provider unavailable")

    async def anchor(self, engine, rec):
        grid_img = self.enhanced_mod.draw_grid_only(self.curr_head_raw)
        grid_frame, grid_meta = self.frame(1, "head_grid", grid_img)
        self.first_grid_frame = grid_frame
        self.first_grid_meta = grid_meta
        p_prompt = dict(goal=rec["prompt"]["goal"], memory=self.memory)
        plan_rec = dict(system=ANCHOR_RULES, prompt=p_prompt, images=[grid_meta], requests=[])
        rec["planning"] = plan_rec
        self.save()
        msg = json.dumps(p_prompt, ensure_ascii=False, separators=(",", ":"))
        raw = await self._call_api(engine, ANCHOR_RULES, msg, (grid_frame,), plan_rec["requests"], 120)
        self.memory = raw.strip()
        rec["prompt"]["memory"] = self.memory
        self.save()
        print("ANCHOR:", self.memory.replace("\n", " | ")[:160], flush=True)

    async def verify_done(self, engine, i, rec, frames):
        # Telemetry-aware visual self-verification critic with TWO unobstructed grid frames + wrist.
        curr_grid = self.enhanced_mod.draw_grid_only(self.curr_head_raw)
        curr_grid_frame, curr_grid_meta = self.frame(i, "head_grid", curr_grid)
        if self.first_grid_frame is not None and self.first_grid_meta is not None:
            v_imgs = [self.first_grid_meta, curr_grid_meta, rec["images"][1]]
            v_frames = (self.first_grid_frame, curr_grid_frame, frames[1])
        else:
            v_imgs = [curr_grid_meta, rec["images"][1]]
            v_frames = (curr_grid_frame, frames[1])
        v_prompt = dict(
            goal=rec["prompt"]["goal"],
            active=rec["prompt"]["active"],
            arms=rec["prompt"]["arms"],
            recent=rec["prompt"].get("recent", [])[-3:],
        )
        v_rec = dict(system=VERIFY_RULES, prompt=v_prompt, images=v_imgs, requests=[])
        rec["verify"] = v_rec
        self.save()
        msg = json.dumps(v_prompt, ensure_ascii=False, separators=(",", ":"))
        raw = await self._call_api(engine, VERIFY_RULES, msg, v_frames, v_rec["requests"], 80)
        verdict_txt = raw.strip()
        print("VERIFY:", verdict_txt.replace("\n", " | ")[:140], flush=True)
        return verdict_txt

    async def ask(self, engine, rec, frames):
        msg = json.dumps(rec["prompt"], ensure_ascii=False, separators=(",", ":"))
        return await self._call_api(
            engine, self.rules, msg, frames, rec["requests"], int(self.plan["max_tokens"])
        )

    def settle(self, count):
        wait(lambda: len(lines(self.state("http"))) > count, 55)
        time.sleep(0.1)
        self.state("measure").touch()
        wait(lambda: not self.state("measure").exists(), 100)
        time.sleep(0.15)
        rows = lines(self.state("http"))
        if len(rows) != count + 1:
            raise RuntimeError("unexpected GUI submissions")
        return json.loads(rows[-1])["status"]

    def _click_meta(self, action, data):
        if m := re.fullmatch(r"hover (.+)", action):
            loc = m[1]
            if loc in data["points"]:
                return dict(camera="head", xy=data["points"][loc][:2])
            if re.fullmatch(r"[0-9]{1,3} [0-9]{1,3}", loc):
                return dict(camera="head", xy=list(map(int, loc.split())))
        if m := re.fullmatch(r"wrist_click (?:(left|right) )?([0-9]{1,3} [0-9]{1,3})", action):
            side = m[1] or data.get("active", "right")
            return dict(camera=f"{side}_wrist", xy=list(map(int, m[2].split())))
        return None

    def play(self, engine, loop):
        initial = self.reset()
        self.gui = gui = Desktop(initial["port"])
        assert (
            gui.text("provider") == self.plan["provider"]
            and gui.text("prompt").strip() == initial["goal"].strip()
        )
        self.report.update(layout=gui.layout, display=gui.name)
        gui.begin(self.out / "screen.mp4")
        self.report["started_at"] = time.time()
        self.save()
        gui.control("run")
        wait(self.state("start").exists)
        self.report["start"] = json.loads(self.state("start").read_text())
        assert self.report["start"]["prompt"].strip() == initial["goal"].strip()
        time.sleep(0.25)
        previous = None
        for i in range(1, self.plan["limit"] + 1):
            rec, frames = self.build(i)
            if i == 1 and self.enhance:
                loop.run(self.anchor(engine, rec))
            raw = loop.run(self.ask(engine, rec, frames))
            rec.update(action=decode(raw))
            nt = note_of(raw)
            if nt:
                rec["note"] = nt
            if not rec["action"]:
                rec["input_error"] = "format syntax"
            print(i, raw.replace("\n", " | ")[:220], flush=True)
            self.save()
            if rec["action"] == "done":
                if self.enhance and i < self.plan["limit"] and self.verify_rejects < 2:
                    vtxt = loop.run(self.verify_done(engine, i, rec, frames))
                    if not vtxt.upper().startswith("YES"):
                        self.verify_rejects += 1
                        rec["status"] = "rejected"
                        rec["input_error"] = "self_verify_rejected"
                        self.self_verify = vtxt[:120]
                        rec["ended"] = self.now()
                        self.save()
                        continue
                rec["status"] = "done"
                self.report["stop"] = "model"
                break
            count = len(lines(self.state("http")))
            rec["event_start"] = len(gui.events)
            result = rec.get("input_error") or execute(gui, rec["action"], rec["prompt"], previous)
            rec["event_end"] = len(gui.events)
            if isinstance(result, str):
                rec.update(input_error=result, status="rejected")
            else:
                if result:
                    previous = result
                rec["status"] = "sent"
                http_status = self.settle(count)
                rec["http_status"] = http_status
                rec["after"] = observe(gui)
                rec["pipeline"] = gui.text("pipeline")
                err_txt = gui.text("error")
                if err_txt:
                    rec["ui_error"] = err_txt
                if http_status == 200 and rec["action"].startswith("drag "):
                    loc = rec["action"][5:]
                    if loc in rec["prompt"]["points"]:
                        rec["drag_meta"] = dict(xy=rec["prompt"]["points"][loc][:2])
                    elif re.fullmatch(r"[0-9]{1,3} [0-9]{1,3}", loc):
                        rec["drag_meta"] = dict(xy=list(map(int, loc.split())))
                if http_status == 200 and (
                    rec["action"].startswith("hover ") or rec["action"].startswith("wrist_click ")
                ):
                    clicked = read_click(rec["pipeline"])
                    if clicked:
                        rec["clicked_xyz_mm"] = clicked
                        meta = self._click_meta(rec["action"], rec["prompt"])
                        if meta:
                            rec["clicked_meta"] = meta
                print(http_status, rec["after"], rec.get("clicked_xyz_mm"), rec["pipeline"][:90], flush=True)
                if http_status != 200 and "episode ended" in (rec["pipeline"] + " " + err_txt).lower():
                    rec["ended"] = self.now()
                    self.report["stop"] = "episode_ended"
                    self.save()
                    break
            rec["ended"] = self.now()
            self.save()
        else:
            self.report["stop"] = "limit"

    def finish(self):
        gui = self.gui
        try:
            if "start" in self.report:
                atomic(self.state("finish"), {"completed": True})
                wait(self.state("verdict").exists, 85)
                verdict = json.loads(self.state("verdict").read_text())
                assert verdict["task"] == self.task and verdict["seed"] == self.seed
                self.report["verdict"] = verdict
                print(verdict, flush=True)
                time.sleep(1.0)
                gui.capture().save(self.out / "final.jpg", quality=95)
        finally:
            if gui:
                self.report["elapsed"] = self.now()
                for ext, offset in self.offsets.items():
                    self.report[ext] = [json.loads(row) for row in lines(self.state(ext))[offset:]]
                self.save()
                gui.close()
                self.report["video_closed"] = True
                self.save()


if __name__ == "__main__":
    os.environ["ANYRUA_ZHIPU_THINKING"] = json.loads(Path(sys.argv[1]).read_text())["thinking"]
    token = sys.stdin.readline().strip()
    if not token:
        raise ValueError("missing credential")
    set_runtime_credential("zhipu", token, persist=False)
    del token
    run = Episode(*sys.argv[1:])
    engine = get_provider(run.plan["provider"], build_sim_config())
    assert engine.thinking == (run.plan["thinking"] == "enabled") and engine.name == run.plan["provider"]
    with asyncio.Runner() as loop:
        try:
            run.play(engine, loop)
        except Exception as e:
            run.report.update(
                stop="error", error=type(e).__name__, line=traceback.extract_tb(e.__traceback__)[-1].lineno
            )
            run.save()
            raise
        finally:
            run.finish()
