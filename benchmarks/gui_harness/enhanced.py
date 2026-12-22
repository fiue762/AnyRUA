"""Additional evidence derived exclusively from screen pixels and visible readings."""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from scipy import ndimage as ndi

LEGEND = """
图像说明：
- 图 1：主相机视觉参考点标注图（含 50/100 坐标网格线与边缘 0..999 刻度；青色圆点为 points 对应 P 编号的精确像素，橙色空心圈为最近点击位置，绿色空心圈为最近水平 drag 终点；标注仅为几何定位参考，不代表推荐）。
- 图 2：按臂腕部视图（高亮大框为当前活动臂 `ACTIVE · LEFT/RIGHT WRIST`，变暗小框为非活动臂 `INACTIVE`，边缘为 0..999 坐标刻度，双指位于画面下沿）。
- 图 3（第 2 轮起）：主相机进度对照条（左 START 初始画面，右 NOW 当前画面，含 100 网格线），用于核对物体是否真的离开原位或完成目标。

读数说明：单位均为厘米。recent 为近期操作、上步实测位移、当前 Z 高度、开度变化与 GUI 状态栏原文；界面测量仅在悬停定位及尚未抓取的连续下降阶段显示（当 dZ <= 1.5cm 或为负时即已到达/包住表面），执行抓取/抬升/横移后不再显示。"""


def _font(size):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def regions(head):
    rgb = np.asarray(head)
    h, w = rgb.shape[:2]
    clean = ndi.median_filter(rgb, size=(3, 3, 1)) if h >= 8 and w >= 8 else rgb
    data = ndi.gaussian_filter(clean.astype(np.float32), (1.0, 1.0, 0))
    peak = data.max(axis=2)
    chroma = peak - data.min(axis=2)
    contrast_fine = np.abs(peak - ndi.gaussian_filter(peak, 3.5))
    contrast_mid = np.abs(peak - ndi.gaussian_filter(peak, 11.0))
    bg_local = ndi.gaussian_filter(data, (26.0, 26.0, 0))
    color_diff = np.sqrt(((data - bg_local) ** 2).mean(axis=2))
    chroma_contrast = np.abs(chroma - ndi.gaussian_filter(chroma, 10.0))
    fg_core = (color_diff > 15) | (contrast_mid > 17) | (chroma_contrast > 22)
    fg_filled = ndi.binary_fill_holes(fg_core)
    candidates = []
    masks = (
        (fg_filled, 1, 1.28, True, False),
        (color_diff > 16, 1, 1.15, False, True),
        (contrast_mid > 18, 1, 1.05, False, False),
        (contrast_fine > 18, 0, 1.02, False, False),
        ((chroma_contrast > 22) | (chroma > 48), 1, 1.25, False, False),
    )
    for mask, opening_iter, mask_boost, allow_interior, check_halo in masks:
        work = ndi.binary_opening(mask, iterations=opening_iter) if opening_iter else mask
        labels, _ = ndi.label(work)
        for n, (sy, sx) in enumerate(ndi.find_objects(labels), 1):
            if sx.start <= 1 or sy.start <= 1 or sx.stop >= w - 1 or sy.stop >= h - 1:
                continue
            region = labels[sy, sx] == n
            count = int(region.sum())
            if not 14 <= count <= 0.14 * h * w:
                continue
            distance = ndi.distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1]
            yy, xx = np.nonzero(region)
            radius = np.hypot(xx - xx.mean(), yy - yy.mean())
            idx = (distance[yy, xx] / max(distance.max(), 1) - 0.55 * radius / max(radius.max(), 1)).argmax()
            x, y = sx.start + int(xx[idx]), sy.start + int(yy[idx])
            cd_mean = float(color_diff[sy, sx][region].mean())
            c_mean = float(contrast_mid[sy, sx][region].mean())
            f_mean = float(contrast_fine[sy, sx][region].mean())
            ch_mean = float(chroma[sy, sx][region].mean())
            if max(cd_mean, c_mean, f_mean) < 13.0 and ch_mean < 28.0:
                continue
            pt_cd = float(color_diff[y, x])
            pt_cm = float(contrast_mid[y, x])
            pt_cf = float(contrast_fine[y, x])
            pt_ch = float(chroma[y, x])
            pt_sal = max(pt_cd, pt_cm, pt_cf, float(chroma_contrast[y, x]))
            if not allow_interior and pt_sal < 12.0:
                continue
            if check_halo and pt_cf < 6.0 and pt_cm < 14.0 and pt_ch < 24.0:
                continue
            if allow_interior and pt_sal < 10.0:
                bb_area = (sy.stop - sy.start) * (sx.stop - sx.start)
                if count / max(bb_area, 1) < 0.48:
                    continue
            size_term = math.log(count + 2)
            salience = 1.0 + min(max(cd_mean, c_mean, f_mean), 55.0) / 25.0 + min(ch_mean, 90.0) / 120.0
            compact_bonus = 1.32 if 14 <= count <= 340 and max(f_mean, c_mean, cd_mean) > 16 else 1.0
            vy = y / max(h, 1)
            vx = x / max(w, 1)
            edge_penalty = (
                0.50
                if vy < 0.16 or vy > 0.92
                else (0.72 if (vy > 0.65 and (vx < 0.16 or vx > 0.84)) else 1.0)
            )
            weight = size_term * salience * compact_bonus * edge_penalty * mask_boost
            candidates.append((weight, [round(1000 * x / w), round(1000 * y / h), *map(int, clean[y, x])]))
    return [v for _, v in sorted(candidates, reverse=True)]


def _blend_grid(image, step=50, alpha=64):
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    w, h = base.size
    for u in range(step, 1000, step):
        x = round(u * w / 1000)
        if u % 100 == 0:
            col = (255, 224, 102, alpha + 28) if u % 200 == 0 else (255, 224, 102, alpha)
        else:
            col = (255, 224, 102, max(20, alpha // 2))
        od.line((x, 0, x, h), fill=col, width=1)
    for v in range(step, 1000, step):
        y = round(v * h / 1000)
        if v % 100 == 0:
            col = (255, 224, 102, alpha + 28) if v % 200 == 0 else (255, 224, 102, alpha)
        else:
            col = (255, 224, 102, max(20, alpha // 2))
        od.line((0, y, w, y), fill=col, width=1)
    return Image.alpha_composite(base, overlay).convert("RGB")


def _draw_rulers(draw, w, h, step=100, font=None, label_every=100):
    font = font or _font(10)
    for u in range(step, 1000, step):
        x = round(u * w / 1000)
        draw.line((x, 0, x, 5), fill="#000000", width=3)
        draw.line((x, 0, x, 4), fill="#ffe066", width=1)
        draw.line((x, h - 5, x, h), fill="#000000", width=3)
        draw.line((x, h - 4, x, h), fill="#ffe066", width=1)
        if u % label_every == 0:
            draw.rectangle((x - 12, 5, x + 12, 16), fill="#0a0e14")
            draw.text((x, 10), str(u), font=font, anchor="mm", fill="#ffe066")
    for v in range(step, 1000, step):
        y = round(v * h / 1000)
        draw.line((0, y, 5, y), fill="#000000", width=3)
        draw.line((0, y, 4, y), fill="#ffe066", width=1)
        draw.line((w - 5, y, w, y), fill="#000000", width=3)
        draw.line((w - 4, y, w, y), fill="#ffe066", width=1)
        if v % label_every == 0:
            draw.rectangle((5, y - 6, 29, y + 6), fill="#0a0e14")
            draw.text((17, y), str(v), font=font, anchor="mm", fill="#ffe066")


def draw_grid_only(head_img):
    """Unobstructed coordinate-grid head view (no P# label clutter) for ANCHOR and VERIFY."""
    image = _blend_grid(head_img, step=50, alpha=70)
    draw = ImageDraw.Draw(image)
    _draw_rulers(draw, image.size[0], image.size[1], step=100, font=_font(10), label_every=100)
    return image


def draw_som(head_img, points, last_click_xy=None, last_drag_xy=None):
    image = _blend_grid(head_img, step=50, alpha=52)
    draw = ImageDraw.Draw(image)
    w, h = image.size
    _draw_rulers(draw, w, h, step=100, font=_font(10), label_every=100)
    if last_click_xy:
        lx = round(last_click_xy[0] * w / 1000)
        ly = round(last_click_xy[1] * h / 1000)
        draw.ellipse((lx - 8, ly - 8, lx + 8, ly + 8), outline="#ff9f0a", width=2)
    if last_drag_xy:
        dx = round(last_drag_xy[0] * w / 1000)
        dy = round(last_drag_xy[1] * h / 1000)
        draw.ellipse((dx - 9, dy - 9, dx + 9, dy + 9), outline="#30d158", width=2)
    font = _font(10)
    anchors = [(round(v[0] * w / 1000), round(v[1] * h / 1000)) for v in points.values()]
    boxes = []
    offsets = [
        (22, -16),
        (-22, -16),
        (22, 16),
        (-22, 16),
        (0, -24),
        (0, 24),
        (34, 0),
        (-34, 0),
        (32, -24),
        (-32, -24),
        (32, 24),
        (-32, 24),
        (44, -14),
        (-44, -14),
        (44, 14),
        (-44, 14),
    ]

    def penalty(cx, cy, bw):
        bh = 7
        x0, y0, x1, y1 = cx - bw - 2, cy - bh - 2, cx + bw + 2, cy + bh + 2
        score = 0.0
        for bx0, by0, bx1, by1 in boxes:
            ox = max(0, min(x1, bx1) - max(x0, bx0))
            oy = max(0, min(y1, by1) - max(y0, by0))
            if ox and oy:
                score += 1000 + ox * oy
        for ax, ay in anchors:
            if x0 <= ax <= x1 and y0 <= ay <= y1:
                score += 400
            else:
                d = math.hypot(cx - ax, cy - ay)
                if d < 24:
                    score += (24 - d) * 3
        return score

    for name, (x, y) in zip(points, anchors):
        bw = max(11, 3 * len(name) + 5)
        bh = 7
        options = [
            (x + dx, y + dy)
            for dx, dy in offsets
            if bw + 8 <= x + dx < w - bw - 8 and 20 <= y + dy < h - 12
        ]
        if not options:
            a, b = max(bw + 8, min(w - bw - 8, x)), max(20, min(h - 12, y - 14))
        else:
            a, b = min(options, key=lambda p: (penalty(p[0], p[1], bw), math.hypot(p[0] - x, p[1] - y) * 0.2))
        boxes.append((a - bw, b - bh, a + bw, b + bh))
        ink = "#00f0ff"
        draw.line((x, y, a, b), fill="#000000", width=3)
        draw.line((x, y, a, b), fill=ink, width=1)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline="#000000", width=2)
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline=ink, width=1)
        draw.point((x, y), fill="#ffffff")
        draw.rounded_rectangle((a - bw, b - bh, a + bw, b + bh), radius=3, fill="#09131c", outline=ink, width=1)
        draw.text((a, b), name, font=font, anchor="mm", fill="#ffffff")
    return image


def build_wrists(wrist_crops, active_arm, fallback):
    if not wrist_crops:
        return fallback
    sides = [s for s in ("left", "right") if s in wrist_crops]
    if not sides:
        return fallback
    panels = []
    title_font = _font(11)
    ruler_font = _font(10)
    dual = len(sides) == 2
    for side in sides:
        crop = wrist_crops[side]
        is_active = side == active_arm
        tw = 520 if not dual else (440 if is_active else 250)
        th = max(60, round(tw * crop.height / max(crop.width, 1)))
        panel = crop.resize((tw, th), Image.Resampling.LANCZOS)
        if dual and not is_active:
            panel = ImageEnhance.Brightness(panel).enhance(0.62)
        draw = ImageDraw.Draw(panel)
        if is_active:
            _draw_rulers(draw, tw, th, step=200, font=ruler_font, label_every=200)
            accent = "#ff9f0a" if side == "right" else "#38f0ff"
            draw.rectangle((0, 0, tw - 1, th - 1), outline=accent, width=3)
            label = f"ACTIVE · {side.upper()} WRIST"
            bw = 86
            draw.rectangle((tw // 2 - bw, 3, tw // 2 + bw, 20), fill="#090d14", outline=accent, width=2)
            draw.text((tw // 2, 11), label, font=title_font, anchor="mm", fill=accent)
        else:
            accent = "#8896a6"
            draw.rectangle((0, 0, tw - 1, th - 1), outline=accent, width=1)
            label = f"INACTIVE · {side.upper()}"
            bw = 66
            draw.rectangle((tw // 2 - bw, 3, tw // 2 + bw, 19), fill="#090d14", outline=accent, width=1)
            draw.text((tw // 2, 11), label, font=_font(10), anchor="mm", fill=accent)
        panels.append(panel)
    if len(panels) == 1:
        return panels[0]
    gap = 8
    out_h = max(p.height for p in panels)
    out = Image.new("RGB", (panels[0].width + panels[1].width + gap, out_h), (12, 14, 18))
    out.paste(panels[0], (0, (out_h - panels[0].height) // 2))
    out.paste(panels[1], (panels[0].width + gap, (out_h - panels[1].height) // 2))
    return out


def build_progress_strip(first_head, curr_head, w=450):
    h = max(60, round(w * curr_head.height / max(curr_head.width, 1)))
    gap = 4
    items = [("START", first_head, "#a9bad0"), ("NOW", curr_head, "#00f0ff")]
    strip = Image.new("RGB", (w * 2 + gap, h), (255, 224, 102))
    font = _font(11)
    rfont = _font(9)
    for idx, (tag, frame, color) in enumerate(items):
        ox = idx * (w + gap)
        tile = _blend_grid(frame.resize((w, h), Image.Resampling.LANCZOS), step=100, alpha=50)
        td = ImageDraw.Draw(tile)
        _draw_rulers(td, w, h, step=200, font=rfont, label_every=200)
        td.rectangle((5, 4, 58, 19), fill="#090d14", outline=color, width=1)
        td.text((31, 11), tag, font=font, anchor="mm", fill=color)
        strip.paste(tile, (ox, 0))
    return strip


def difference(a, b):
    return [round((v - u) / 10, 1) for v, u in zip(a, b)]


def _is_pure_descend(action):
    a = (action or "").strip()
    if a.startswith("drag_z -"):
        return True
    parts = a.removeprefix("SRL ").split()
    if len(parts) >= 3 and parts[0] in ("l", "r", "left", "right"):
        dirs = parts[1::2]
        return bool(dirs) and all(d == "down" for d in dirs)
    return False


class Observer:
    def __init__(self):
        self.previous = {}
        self.previous_open = {}
        self.first = None
        self.counter = 0
        self.points = {}
        self.log = []
        self.compact_log = []

    def match(self, values):
        ret = {}
        for point in values:

            def dist(v, point=point):
                return math.hypot(point[0] - v[0], point[1] - v[1])

            if any(dist(v) < 48 for v in ret.values()):
                continue
            close = [
                (dist(v), k)
                for k, v in self.points.items()
                if k not in ret and dist(v) < 36 and math.dist(v[2:], point[2:]) < 85
            ]
            if close:
                key = min(close)[1]
            else:
                self.counter += 1
                key = f"P{self.counter}"
            ret[key] = point
            if len(ret) == 14:
                break
        self.points = ret
        return ret

    def apply(self, data, pics, head, wrist, wrist_crops=None):
        # Pure screen pixels and visible GUI readings only. No advice or hidden state.
        data["points"] = self.match([*regions(head), *data["points"].values()])
        last_head_xy = None
        last_drag_xy = None
        for entry in reversed(data["history"]):
            if last_head_xy is None:
                meta = entry.get("clicked_meta")
                if meta and meta.get("camera") == "head" and "xy" in meta:
                    last_head_xy = meta["xy"]
            if last_drag_xy is None:
                dmeta = entry.get("drag_meta")
                if dmeta and "xy" in dmeta:
                    last_drag_xy = dmeta["xy"]
            if last_head_xy is not None and last_drag_xy is not None:
                break
        head_raw = pics[0][1]
        som = draw_som(head_raw, data["points"], last_click_xy=last_head_xy, last_drag_xy=last_drag_xy)
        crisp_wrist = build_wrists(wrist_crops, data["active"], wrist)
        pics[:] = [("head_som", som), ("wrist", crisp_wrist)]
        if self.first is None:
            self.first = head
        else:
            pics.append(("comparison", build_progress_strip(self.first, head)))

        xyz = {k: v["tcp_mm"] for k, v in data["arms"].items()}
        opens = {k: v["open_pct"] for k, v in data["arms"].items()}
        for _k, v in data["arms"].items():
            v["TCP_XYZ_cm"] = [round(n / 10, 1) for n in v.pop("tcp_mm")]

        if "left" in xyz and "right" in xyz:
            data["双臂相对位置_右减左_cm"] = difference(xyz["right"], xyz["left"])

        deltas = {k: difference(v, self.previous[k]) for k, v in xyz.items() if k in self.previous}
        open_deltas = {k: opens[k] - self.previous_open[k] for k in opens if k in self.previous_open}

        last_dz = None
        if self.previous and data["history"]:
            last = data["history"][-1]
            t_idx = len(data["history"])
            active = data["active"]
            d_act = deltas.get(active, [0.0, 0.0, 0.0])
            last_dz = d_act[2]
            cur_z = data["arms"][active]["TCP_XYZ_cm"][2]
            cur_open = data["arms"][active]["open_pct"]
            prev_open = self.previous_open.get(active, cur_open)
            open_str = f"{prev_open}%->{cur_open}%" if prev_open != cur_open else f"{cur_open}%"
            entry = dict(
                输入=last["action"],
                活动臂=active,
                实际位移XYZ_cm=d_act,
                各臂实测位移XYZ_cm=deltas,
                各臂开度变化_pct=open_deltas,
                开度百分比=cur_open,
            )
            parts = [
                f"T{t_idx}: {last['action']} -> {active} 位移={d_act}cm Z={cur_z}cm open={open_str}"
            ]
            if len(deltas) > 1:
                other = "left" if active == "right" else "right"
                if other in deltas and any(deltas[other]):
                    parts.append(f"{other} 位移={deltas[other]}cm")
            if last.get("http_status") and last["http_status"] != 200:
                entry["界面提交状态"] = f"HTTP {last['http_status']}"
                parts.append(f"HTTP {last['http_status']}")
            if last.get("pipeline"):
                entry["界面状态栏"] = last["pipeline"]
                parts.append(f"GUI={last['pipeline'][:64]}")
            if last.get("ui_error"):
                entry["界面提示"] = last["ui_error"]
                parts.append(f"ERR={last['ui_error'][:40]}")
            if "input_error" in last:
                entry["语法"] = last["input_error"]
                parts.append(f"SYNTAX={last['input_error']}")
            self.log.append(entry)
            self.compact_log.append(" | ".join(parts))
        self.previous = xyz
        self.previous_open = opens

        clicks = []
        for i, entry in enumerate(data["history"], 1):
            pt = entry.get("clicked_xyz_mm")
            if pt:
                meta = entry.get("clicked_meta") or {}
                item = dict(turn=i, surface_XYZ_cm=[round(v / 10, 1) for v in pt])
                if "camera" in meta:
                    item["camera"] = meta["camera"]
                if "xy" in meta:
                    item["xy"] = meta["xy"]
                clicks.append((pt, item))
        if clicks:
            data["历史点击表面_cm"] = [item for _, item in clicks[-4:]]
            latest_pt, latest_item = clicks[-1]
            dx, dy, dz = difference(xyz[data["active"]], latest_pt)
            after_click = data["history"][latest_item["turn"] :]
            only_descend = all(_is_pure_descend(e.get("action", "")) for e in after_click)
            last_act = data["history"][-1].get("action", "") if data["history"] else ""
            down_stalled = (
                _is_pure_descend(last_act) and last_dz is not None and abs(last_dz) < 1.0
            )
            if (
                last_act.startswith(("hover ", "wrist_click "))
                or (only_descend and not down_stalled and math.hypot(dx, dy) <= 4.0 and dz >= -4.0)
                or len(data["history"]) == 1
            ):
                arm = data["active"]
                data["界面测量"] = (
                    f"第{latest_item['turn']}轮点击显示的表面XYZ为{latest_item['surface_XYZ_cm']}厘米。"
                    f"{arm}臂TCP相对它的坐标差为 X {dx:+.1f}厘米，Y {dy:+.1f}厘米，Z {dz:+.1f}厘米（dZ={dz:+.1f}cm）。"
                )

        for item in data["history"]:
            for k in ("clicked_xyz_mm", "clicked_meta", "drag_meta", "pipeline", "ui_error", "http_status"):
                item.pop(k, None)
        data["points"] = data.pop("points")
        data["history"] = [
            {k: v for k, v in e.items() if k in ("输入", "活动臂", "实际位移XYZ_cm", "开度百分比", "界面状态栏", "语法")}
            for e in self.log[-6:]
        ]
        if self.compact_log:
            data["recent"] = self.compact_log[-6:]
        for key in ["active", "arms", "goal"]:
            data[key] = data.pop(key)
        if "界面测量" in data:
            data["界面测量"] = data.pop("界面测量")
