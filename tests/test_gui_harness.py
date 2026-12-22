"""Offline boundary and input-contract tests for benchmarks/gui_harness."""

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HARNESS_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "gui_harness"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"gui_harness_{name}", HARNESS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


policy = _load("policy")
inputs = _load("inputs")
enhanced = _load("enhanced")
verify = _load("verify")
metrics = _load("metrics")

CAMERAS = [
    (263.7890625, 205.0, 429.75, 322.3125),
    (220.8140625, 205.0, 515.7, 322.3125),
    (192.1640625, 205.0, 573.0, 322.3125),
]


def test_gui_harness_offline_decoder():
    for raw, action in [
        ("观察：目标在左侧\nhover 210 440", "hover 210 440"),
        ("```text\n# Ready\nSRL r down 3\n```", "SRL r down 3"),
        ("done", "done"),
        ("# Waiting", ""),
        ("grasp\nrelease", ""),
    ]:
        assert verify.decoded(raw) == policy.decode(raw) == action


def test_gui_harness_offline_prompt_boundary(tmp_path):
    record = {"prompt": {"goal": "lift", "history": [{"audit": {"success": True}}]}, "images": []}
    with pytest.raises(AssertionError, match="audit"):
        verify.check_prompt(record, tmp_path, "lift")
    record["prompt"]["history"] = []
    (tmp_path / "frame.jpg").write_bytes(b"changed")
    record["images"] = [{"file": "frame.jpg", "sha256": "0" * 64}]
    with pytest.raises(AssertionError, match="frame.jpg"):
        verify.check_prompt(record, tmp_path, "lift")


def test_gui_harness_metrics_by_stage_and_variant(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(metrics, "root", tmp_path)
    (tmp_path / "checks").mkdir()
    rows = []
    for i, (stage, variant) in enumerate([("demo", "X"), ("demo", "Y"), ("other", "X"), ("demo", "X")]):
        folder = tmp_path / "clips" / str(i)
        folder.mkdir(parents=True)
        (folder / "report.json").write_text('{"turns": []}')
        rows.append(dict(trial=str(i), stage=stage, variant=variant, success=True, stop="model", duration=i))
    (tmp_path / "checks/trials.json").write_text(json.dumps(rows))
    metrics.main()
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[:3] for line in lines] == [["demo", "X", "2"], ["demo", "Y", "1"], ["other", "X", "1"]]
    assert "median_s 1.5" in lines[0]


@pytest.mark.parametrize("box", CAMERAS)
def test_gui_harness_pixel_contract(box):
    x, y, w, h = box
    for u in range(1000):
        v = 999 - u
        x1, y1 = inputs.locate(box, f"{u} {v}", {})
        assert x <= x1 < x + w and y <= y1 < y + h
        assert abs(x + u * w / 1000 - x1) < 1 and abs(y + v * h / 1000 - y1) < 1
        assert (x1, y1) == inputs.locate(box, "P1", {"P1": [u, v, 0, 0, 0]})
    for amount in range(-150, 151):
        path = inputs.vertical(box, amount / 10)
        if abs(amount) < 2:
            assert not path
            continue
        pt1, pt2 = path
        assert pt1[0] == pt2[0] and y <= pt1[1] < y + h and y <= pt2[1] < y + h
        assert abs((pt1[1] - pt2[1]) * 300 / h - amount) < 0.5
    assert not inputs.vertical(box, 15.01)


class _NoInput:
    layout = {"head": CAMERAS[0]}

    def __getattr__(self, name):
        raise AssertionError("side effect " + name)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "hover P800",
        "drag P800",
        "hover 1000 1",
        "drag_z nan",
        "drag_z -17",
        "drag_z 0",
        "arm dual",
        "grasp_lift",
        "reset",
        "l left 1",
        "r left 99",
        "r up nan",
        "grasp\nrelease",
        "r yaw 0.2; reset",
        "click 0 0",
        "release then grasp",
    ],
)
def test_gui_harness_invalid_input_has_no_side_effect(raw):
    assert isinstance(inputs.execute(_NoInput(), raw, dict(arms={"right": {}}, points={}), None), str)


def test_gui_harness_visible_numbers_only():
    previous = [
        dict(action="previous string", clicked_xyz_mm=[50, 83, 22], audit=dict(success=True), reward=1)
    ]
    frame = Image.new("RGB", (180, 100))
    observer = enhanced.Observer()
    for seq in (0, 1):
        view = dict(active="right", arms={"right": dict(tcp_mm=[15, 105, 27], open_pct=11)})
        data, pics = policy.packet("dummy goal", view, previous, frame, frame, 20)
        observer.apply(data, pics, frame, frame)
        assert len(pics) == seq + 2
        assert not any(
            s in str(data) for s in ("success", "audit", "reward", "review", "受阻", "ineffective")
        )


def test_gui_harness_references_are_task_independent():
    rgb = np.full((180, 320, 3), 200, dtype=np.uint8)
    rgb[50:100, 57:63] = [85, 85, 85]
    pic = Image.fromarray(rgb)
    pts = enhanced.regions(pic)
    assert any(178 <= x < 197 and 278 <= y <= 556 for x, y, *_ in pts)
    obs = enhanced.Observer()
    a = obs.match(pts)
    b = obs.match([[x + 3, y + 1, *c] for x, y, *c in pts])
    assert set(a) == set(b)
    assert obs.match([]) == {}
    assert not set(a).intersection(obs.match(pts))


def test_gui_harness_model_boundary():
    for mod in (policy, inputs, enhanced):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                assert not any(
                    a.name in {"socket", "httpx", "requests", "subprocess", "os", "pathlib"}
                    for a in node.names
                )
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("freefall"):
                assert node.module in ("freefall.sim.dsl", "freefall.sim.rgb_points")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not any(
                    s in node.value.lower()
                    for s in (
                        "robotwin",
                        "robodojo",
                        "libero",
                        "/api/",
                        "guide_packet",
                        "ineffective_request",
                        "check_success",
                        "reward_manager",
                    )
                )


def test_gui_harness_keyboard_text_must_match(monkeypatch):
    log = []

    class DryRun:
        layout = _NoInput.layout

        def control(self, key):
            log.append(key)

        def key(self, k, down):
            pass

        def tap(self, key):
            pass

        def text(self, key):
            return "mismatched field"

    monkeypatch.setattr(inputs.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="keyboard mismatch"):
        inputs.execute(DryRun(), "r yaw -0.21", dict(arms={"right": {}}, points={}), None)
    assert log == ["srl-input"]


def test_gui_harness_srl_roundtrip(monkeypatch):
    class Buffer:
        layout = _NoInput.layout

        def __init__(self):
            self.presses = []
            self.operations = []

        def key(self, k, down):
            pass

        def tap(self, k):
            self.presses.append(k)

        def control(self, k):
            self.operations.append(k)

        def text(self, k):
            return "".join({"space": " ", "minus": "-", "period": "."}.get(p, p) for p in self.presses[1:])

        def event(self, kind, s):
            assert (kind, s) == ("typed", self.text(""))

    monkeypatch.setattr(inputs.time, "sleep", lambda _: None)
    for text in ("r yaw -0.25", "left pitch 0.13 roll -0.31"):
        buf = Buffer()
        assert inputs.execute(buf, "SRL " + text, dict(arms={"right": {}, "left": {}}), None) is None
        assert buf.text("") == text and buf.operations == ["srl-input", "execute"]
