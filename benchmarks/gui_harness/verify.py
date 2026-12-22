"""Audit sealed trials offline. Never imported by a model session or simulator."""

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as r:
        return hashlib.file_digest(r, "sha256").hexdigest()


def probe(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-of",
        "json",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,duration",
        str(path),
    ]
    streams = json.loads(subprocess.check_output(cmd))["streams"]
    assert len(streams) == 1
    s = streams[0]
    assert (s["codec_type"], s["codec_name"], s["width"], s["height"], s["r_frame_rate"]) == (
        "video",
        "h264",
        1536,
        864,
        "20/1",
    )
    assert abs(int(s["nb_frames"]) / 20 - float(s["duration"])) < 0.051
    return s


_NOTE_PREFIXES = ("#", "观察:", "观察：", "状态:", "状态：")


def decoded(raw):
    """Independently replay the GUI policy's observation and command parser."""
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


def target(loc, points, box):
    x, y, w, h = box
    u, v = points[loc][:2] if loc in points else map(int, loc.split())
    return (
        min(math.ceil(x + w) - 1, max(math.ceil(x), round(x + u * w / 1000))),
        min(math.ceil(y + h) - 1, max(math.ceil(y), round(y + v * h / 1000))),
    )


def check_input(t, events, post, box, layout=None):
    line = t["action"]
    a, b = t["event_start"], t["event_end"]
    es = events[a:b]
    assert es
    types = [e[1] for e in es]
    assert "pointer" in types and types.count("press") == types.count("release")
    path = post["path"]
    data = post["data"]
    if path == "/api/srl":
        command = line.removeprefix("SRL ")
        assert command == data["command"]
        typed = next(e for e in es if e[1] == "typed")
        assert command == typed[2]
        downs = [e[2] for e in es if e[1] == "down"]
        assert downs[:2] == ["Control_L", "a"]
        assert [e[2] for e in es if e[1] == "up"] == ["a", "Control_L"] + downs[2:]
        assert (
            "".join({"period": ".", "space": " ", "minus": "-", "plus": "+"}.get(k, k) for k in downs[2:])
            == command
        )
        assert [e[2] for e in es if e[1] == "button"] == ["srl-input", "execute"]
        return "srl-motion" if re.search("[0-9]", command) else "srl-word", typed[0]
    if path == "/api/action":
        assert data["action"] == line or (
            line.startswith("arm ") and data == dict(action="set_arm", value=line[4:])
        )
        assert es[-1][1:] == ["button", line.split()[-1]]
        return "button", es[-1][0]
    (pressed,) = [e for e in es if e[1] == "press"]
    (released,) = [e for e in es if e[1] == "release"]
    verb, loc = line.split(" ", 1)
    if verb == "wrist_click":
        m = re.fullmatch(r"(?:(left|right) )?([0-9]{1,3} [0-9]{1,3})", loc)
        assert m and layout is not None
        side = m[1] or t["prompt"].get("active", "right")
        assert data["camera"] == f"{side}_wrist"
        assert tuple(pressed[2:]) == tuple(released[2:]) == target(m[2], {}, layout[f"{side}_wrist"])
        return "wrist_click", pressed[0]
    loc = loc.removeprefix("location ")
    assert data["camera"] == "head"
    if path == "/api/click_steer":
        assert verb in ("click", "hover")
        assert tuple(pressed[2:]) == tuple(released[2:]) == target(loc, t["prompt"]["points"], box)
        assert es[0][1:] == ["down", "Shift_L"] and es[-1][1:] == ["up", "Shift_L"]
        return "click", pressed[0]
    assert path == "/api/drag_move"
    assert sum(e[1] == "pointer" and pressed[0] < e[0] < released[0] for e in es) >= 15
    assert es[types.index("drag_" + data["axis"])][2:] == [pressed[2:], released[2:]]
    if data["axis"] == "z":
        assert verb == "drag_z"
        assert ("down", "Shift_L") in [tuple(e[1:]) for e in es if e[1] == "down"]
        assert pressed[3] - released[3] == round(float(loc) * box[3] / 30)
        assert (data["v1"] - data["v2"]) * float(loc) > 0
    else:
        assert verb == "drag" and tuple(released[2:]) == target(loc, t["prompt"]["points"], box)
        assert math.dist(pressed[2:], released[2:]) >= 14
    return "drag_" + data["axis"], round((pressed[0] + released[0]) / 2, 3)


_FORBIDDEN_KEYS = {
    "audit",
    "success",
    "verdict",
    "objects",
    "review",
    "ineffective_request",
    "last_pick",
    "reward",
    "blocked_srl_directions",
}


def check_prompt(record, root, goal):
    """Check every model input, including nested history and image attachments."""
    assert record["prompt"]["goal"] == goal
    pending = [record["prompt"]]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            assert _FORBIDDEN_KEYS.isdisjoint(value), _FORBIDDEN_KEYS.intersection(value)
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    for image in record["images"]:
        assert sha(root / image["file"]) == image["sha256"], image["file"]


def inspect(path):
    d = json.loads(path.read_text())
    root = path.parent
    initial = d.get("initial", {})
    verdict = d.get("verdict", {})
    plan = d["plan"]
    turns = d["turns"]
    batches = [
        s["requests"]
        for t in turns
        for s in (
            ([t["planning"]] if "planning" in t else [])
            + [t]
            + ([t["verify"]] if "verify" in t else [])
        )
    ]
    requests = [q for b in batches for q in b]
    sent = [t for t in turns if t.get("status") == "sent"]
    errors = [q.get("http", q["error"]) for q in requests if "error" in q]
    row = dict(
        trial=d["trial"],
        stage=plan["id"],
        variant=d["variant"],
        benchmark=verdict.get("benchmark", "unknown"),
        task=initial.get("task"),
        seed=initial.get("seed"),
        goal=initial.get("goal"),
        stop=d.get("stop", "unfinished"),
        native=verdict.get("success"),
        success=bool(verdict.get("success") and d.get("stop") in ("model", "limit")),
        turns=len(turns),
        inputs=len(sent),
        rejected=sum(t.get("status") == "rejected" for t in turns),
        calls=len(requests),
        errors=errors,
        retries=sum(max(0, len(b) - 1) for b in batches),
        rejected_posts=[p["status"] for p in d.get("http", []) if p["status"] != 200],
        failed_motion_snapshots=[
            [i, a["motion"].get("code")]
            for i, a in enumerate(d.get("audit", []), 1)
            if (a.get("motion") or {}).get("status") == "failed"
        ],
        planner_calls=sum(
            len(t.get("planning", {}).get("requests", [])) + len(t.get("verify", {}).get("requests", []))
            for t in turns
        ),
        report_sha256=sha(path),
    )
    marks = []
    issues = []
    try:
        for name, digest in d["hashes"].items():
            assert sha(root / name) == digest, name
        assert initial["initial_success"] is False and initial["backend"].startswith("real-")
        assert verdict["task"] == row["task"] and verdict["seed"] == row["seed"]
        assert d["start"] == dict(provider=plan["provider"], prompt=initial["goal"])
        assert len(turns) <= plan["limit"]
        assert d["stop"] != "limit" or len(turns) == plan["limit"]
        assert d["stop"] != "model" or turns[-1]["action"] == "done"
        memory = ""
        for number, t in enumerate(turns, 1):
            # The runner sends a fresh prompt each turn, with history inside the prompt.
            assert not t.get("dialogue")
            assert t["prompt"].get("turn", number) == number
            if "planning" in t:
                p = t["planning"]
                check_prompt(p, root, initial["goal"])
                assert p["prompt"]["memory"] == memory
                if not p["requests"][-1].get("error"):
                    memory = p["requests"][-1]["response"].strip()
            if "verify" in t:
                check_prompt(t["verify"], root, initial["goal"])
            if "memory" in t["prompt"]:
                assert t["prompt"]["memory"] == memory
            check_prompt(t, root, initial["goal"])
            if "action" in t:
                assert decoded(t["requests"][-1]["response"]) == t["action"]
        assert len(d["http"]) == len(sent) + 1
        assert d["http"][0]["path"] == "/api/agent/run" and d["http"][0]["data"] == d["start"]
        assert d["http"][0]["status"] == 200 and len(d["audit"]) == len(sent)
        assert [e for e in d["events"] if e[1] == "button"][0][2] == "run"
        for t, post in zip(sent, d["http"][1:]):
            if "http_status" in t:
                assert t["http_status"] == post["status"]
            kind, when = check_input(t, d["events"], post, d["layout"]["head"], d["layout"])
            marks.append(dict(kind=kind, time=when, action=t["action"], http=post["status"]))
        v = root / "screen.mp4"
        s = probe(v)
        row["duration"] = float(s["duration"])
        row["video_sha256"] = sha(v)
        assert d["video_closed"] and row["duration"] > d["events"][-1][0]
        assert abs(row["duration"] - d["elapsed"]) < 1.25, (row["duration"], d["elapsed"])
        assert (root / "final.jpg").is_file()
    except Exception as e:
        import traceback

        issues.append(f"{type(e).__name__} line {traceback.extract_tb(e.__traceback__)[-1].lineno} {e}")
    counts = Counter(m["kind"] for m in marks)
    row.update(gestures=counts, marks=marks, issues=issues)
    row["candidate"] = bool(row["success"] and not issues and counts.total() > 0)
    return row


def readout(first):
    p = first["prompt"]

    def coordinates(v):
        if "tcp_mm" in v:
            return v["tcp_mm"]
        return [round(10 * x) for x in v["TCP_XYZ_cm"]]

    return (p["active"], {k: (coordinates(v), v["open_pct"]) for k, v in p["arms"].items()})


def _raw_crop(folder, report, name):
    screen = Image.open(folder / "01-screen.jpg")
    if name == "head":
        x, y, w, h = report["layout"]["head"]
        crop = screen.crop((round(x), round(y), round(x + w), round(y + h)))
    else:
        crop = screen.crop((20, 611, 934, 771))
    return crop, hashlib.sha256(crop.tobytes()).hexdigest()


def compare(a, b):
    dirs = [ROOT / "clips" / x["trial"] for x in [a, b]]
    pa, pb = [json.loads((p / "report.json").read_text()) for p in dirs]
    p = dict(
        a=a["trial"],
        b=b["trial"],
        engine=a["benchmark"],
        stage=a["stage"],
        wins_A=int(a["success"]),
        wins_B=int(b["success"]),
    )
    p["same_config"] = (
        pa["plan"] == pb["plan"]
        and pa.get("initial") == pb.get("initial")
        and all(
            pa["hashes"][k] == pb["hashes"][k]
            for k in ["policy.py", "inputs.py", "desktop.py", "host.py", "session.py"]
        )
    )
    if pa["turns"] and pb["turns"]:
        p["arms_equal"] = readout(pa["turns"][0]) == readout(pb["turns"][0])
        for name in ["head", "wrist"]:
            (ia, ha), (ib, hb) = [_raw_crop(folder, rep, name) for folder, rep in zip(dirs, (pa, pb))]
            p[name + "_equal"] = ha == hb
            x, y = np.asarray(ia, float), np.asarray(ib, float)
            p[name + "_mae"] = round(float(abs(x - y).mean()), 4)
    p["exact"] = all(p.get(k) for k in ["same_config", "head_equal", "wrist_equal", "arms_equal"])
    return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    out = ROOT / "checks"
    out.mkdir(exist_ok=True)
    sealed = []
    for file in sorted((ROOT / "clips").glob("*/report.json")):
        if file.parent.name.startswith("base-"):
            continue
        d = json.loads(file.read_text())
        if "trial" not in d or (not d.get("video_closed") and not args.all):
            continue
        row = inspect(file)
        sealed.append(row)
        print(row["trial"], row["stop"], row["native"], dict(row["gestures"]), row["issues"])
    groups = defaultdict(dict)
    for row in sealed:
        groups[row["trial"].rsplit("-", 1)[0]][row["variant"]] = row
    pairs = [compare(g["A"], g["B"]) for g in groups.values() if g.keys() >= {"A", "B"}]
    for name, rows in [("trials", sealed), ("pairs", pairs)]:
        (out / (name + ".json")).write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        cols = list(dict.fromkeys(k for r in rows for k in r if k != "marks"))
        with (out / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
    print(
        "native",
        sum(t["success"] for t in sealed),
        "/",
        len(sealed),
        "candidates",
        sum(t["candidate"] for t in sealed),
        "pairs",
        len(pairs),
        "exact",
        sum(t["exact"] for t in pairs),
    )


if __name__ == "__main__":
    main()
