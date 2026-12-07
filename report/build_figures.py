import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cbook import is_math_text
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.textpath import TextPath
from matplotlib.transforms import Bbox
from PIL import Image

from report.publication_figures import (
    AXIS_COLORS,
    COLORS,
    PALETTE,
    _check_collisions,
    _check_pdf,
    build_report,
    style,
)


ROOT = Path(__file__).resolve().parents[1]
W, H = 396, 184
MODULE_COLORS = {
    "data": (PALETTE["data_fill"], PALETTE["data_stroke"]),
    "frozen": (PALETTE["frozen_fill"], PALETTE["frozen_stroke"]),
    "trainable": (PALETTE["trainable_fill"], PALETTE["trainable_stroke"]),
}
SLAB_COLORS = {
    "frozen": ("#DCEBFA", "#A7CBEF", "#72A4D8", PALETTE["frozen_stroke"]),
    "trainable": ("#FCDCE3", "#EEA9BA", "#D6748D", PALETTE["trainable_stroke"]),
}


class Diagram:
    def __init__(self):
        self.fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
        self.ax = self.fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0))
        self.ax.set_axis_off()
        self.outlines = []
        self.icons = []

    def box(self, x, y, w, h, fill, edge, *, radius=2.4, lw=0.6, dash="solid", order=2):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=fill, edgecolor=edge, linewidth=lw, linestyle=dash, zorder=order,
        )
        self.outlines.append(self.ax.add_patch(patch))

    def text(self, x, y, value, *, size=7.3, weight="normal", color=None, ha="center"):
        self.ax.text(
            x, y, value, ha=ha, va="center", fontsize=size, fontweight=weight,
            color=color or PALETTE["ink"], zorder=8, clip_on=False,
        )

    def line(self, points, *, color=None, lw=0.55, dash="solid", order=4):
        xs, ys = zip(*points, strict=True)
        (artist,) = self.ax.plot(
            xs, ys, color=color or PALETTE["edge"], linewidth=lw,
            linestyle=dash, solid_capstyle="round", zorder=order,
        )
        self.outlines.append(artist)

    def arrow(self, *points, color=None):
        color = color or PALETTE["edge"]
        if len(points) > 2:
            self.line(points[:-1], color=color)
        patch = FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=4.8,
            shrinkA=0, shrinkB=0.35, linewidth=0.55, color=color, zorder=5,
        )
        self.outlines.append(self.ax.add_patch(patch))

    def dot(self, x, y, color):
        self.ax.add_patch(Circle((x, y), 1.0, facecolor=color, edgecolor="none", zorder=6))

    def slabs(self, x, y, kind):
        top, front, side, stroke = SLAB_COLORS[kind]
        for shift in (4.4, 2.2, 0.0):
            top_y = y + shift
            left, back = (x, top_y + 1.5), (x + 4.9, top_y)
            right, tip = (x + 9, top_y + 1.7), (x + 4.1, top_y + 3.2)
            lower_left = (left[0], left[1] + 1.45)
            lower_tip = (tip[0], tip[1] + 1.45)
            lower_right = (right[0], right[1] + 1.45)
            for points, color in (
                ((left, tip, lower_tip, lower_left), front),
                ((tip, right, lower_right, lower_tip), side),
                ((left, back, right, tip), top),
            ):
                face = Polygon(points, closed=True, facecolor=color, edgecolor=stroke, lw=0.32, zorder=6)
                self.icons.append(self.ax.add_patch(face))

    def module(self, x, y, w, h, title, subtitle=None, *, kind="data", icon=False, weight="bold"):
        fill, stroke = MODULE_COLORS[kind]
        self.box(x, y, w, h, fill, stroke, radius=2.0, lw=0.55, order=3)
        center = x + w / 2
        if icon:
            self.slabs(x + 2.9, y + h / 2 - 4.5, kind)
            center += 5.95
        mid = y + h / 2
        self.text(center, mid - 5.55 if subtitle else mid, title, weight=weight)
        if subtitle:
            self.text(center, mid + 5.55, subtitle, color=PALETTE["muted"])

    def operation(self, x, y, symbol, *, radius=4.1):
        circle = Circle((x, y), radius, facecolor="white", edgecolor=PALETTE["edge"], lw=0.62, zorder=6)
        self.outlines.append(self.ax.add_patch(circle))
        arm = radius * 0.56
        if symbol == "add":
            self.line(((x - arm, y), (x + arm, y)), order=7)
            self.line(((x, y - arm), (x, y + arm)), order=7)
        else:
            arm *= 0.8
            self.line(((x - arm, y - arm), (x + arm, y + arm)), order=7)
            self.line(((x - arm, y + arm), (x + arm, y - arm)), order=7)

    def panel(self, x, y, w, h, mode):
        featured = mode == "cross_attention"
        self.box(
            x, y, w, h,
            PALETTE["featured_panel"] if featured else PALETTE["baseline_panel"],
            COLORS[mode] if featured else PALETTE["secondary_frame"],
            radius=3, lw=0.8 if featured else 0.65,
            dash="solid" if featured else (0, (3.1, 2.1)), order=1,
        )

    def verify_layout(self):
        gap_pt = 3
        _check_collisions(self.fig, "architecture", min_gap=gap_pt)
        renderer = self.fig.canvas.get_renderer()
        outlines = []
        for artist in self.outlines:
            path = artist.get_transform().transform_path(artist.get_path())
            outlines.append((path, path.get_extents(), artist.get_linewidth()))
        icons = [artist.get_window_extent(renderer) for artist in self.icons]
        issues = []
        for label in self.ax.texts:
            text = label.get_text()
            font = label.get_fontproperties()
            frame = label.get_window_extent(renderer)
            _, _, descent = renderer.get_text_width_height_descent(text, font, is_math_text(text))
            _, _, font_descent = renderer.get_text_width_height_descent("lp", font, False)
            baseline = frame.y0 + max(descent, font_descent)
            glyphs = TextPath((0, 0), text, prop=font).get_extents()
            bounds = Bbox(renderer.points_to_pixels(glyphs.get_points()) + (frame.x0, baseline))
            guard = bounds.padded(renderer.points_to_pixels(gap_pt))
            if any(guard.overlaps(icon) for icon in icons):
                issues.append(f"图标与文字间距不足：{text}")
            for path, extent, linewidth in outlines:
                margin = renderer.points_to_pixels(gap_pt + linewidth / 2)
                guard = bounds.padded(margin)
                if not extent.overlaps(guard):
                    continue
                clearance = FancyBboxPatch(
                    guard.p0, guard.width, guard.height,
                    boxstyle=f"round,pad=0,rounding_size={margin}",
                ).get_path()
                if path.intersects_path(clearance, filled=False) or clearance.contains_points(path.vertices).any():
                    pos = self.ax.transData.inverted().transform(extent.get_points())
                    label_pos = self.ax.transData.inverted().transform(bounds.get_points())
                    issues.append(f"{text} {np.round(label_pos.flatten(), 1)}：{np.round(pos.flatten(), 1)}")
        if issues:
            raise ValueError(f"architecture: 间距须达到 {gap_pt} pt\n" + "\n".join(issues))


def _left_sensor_column(d, case):
    d.box(2, 2, 83, 166, PALETTE["sensor_panel"], PALETTE["sensor_border"], radius=3, order=1)
    d.text(43.5, 9.5, "Sensor window", size=8.2, weight="bold")
    d.box(6, 17.5, 75, 56.8, "white", "#D5E0EC")
    with Image.open(ROOT / "report/architecture/sensor_waist_icon.png") as source:
        icon = np.asarray(source.convert("RGBA"))
    top, bottom = 21, 58
    half_width = (bottom - top) * icon.shape[1] / (2 * icon.shape[0])
    d.icons.append(d.ax.imshow(
        icon, extent=(43.5 - half_width, 43.5 + half_width, bottom, top),
        aspect="auto", interpolation="none", origin="upper", zorder=5,
    ))
    d.text(43.5, 65.6, "Waist-mounted phone", color=PALETTE["muted"])

    d.text(43.5, 81.15, "Tri-axial acceleration", size=7.65, weight="bold")
    d.box(6, 88, 75, 46.8, "white", "#D5E0EC")
    signal = np.asarray(case["signal_128x3"], dtype=float)
    assert signal.shape == (128, 3)
    centered = signal - np.median(signal, axis=0)
    amplitude = np.max(np.abs(centered))
    t = 16.9 + (76 - 16.9) * np.arange(128) / 128
    for axis, values, color, y in zip("xyz", centered.T, AXIS_COLORS, (96, 106.2, 116.4), strict=True):
        d.line(((16.9, y), (76, y)), color=PALETTE["grid"], lw=0.4, dash=(0, (2.6, 2.0)))
        d.line(tuple(zip(t, y - values / amplitude * 3.8, strict=True)), color=color, lw=0.65)
        d.text(11.3, y, axis, weight="bold", color=color)
    d.text(16.9, 128, "0", color=PALETTE["muted"], ha="left")
    d.text(76, 128, "2.56 s", color=PALETTE["muted"], ha="right")

    d.text(43.5, 142, f"UCI HAR · {case['window_id']}", color=PALETTE["muted"])
    d.text(43.5, 152, "128 samples × 3 axes", weight="bold")
    d.text(43.5, 162, "50 Hz · total acceleration", color=PALETTE["muted"])


def _interface_rows(d):
    rows = (
        (2, 43.4, "(a) Numerical text", "numeric_text", 9222),
        (48.5, 43, "(b) Soft prompt", "plain", 110086),
        (95, 73, "(c) Cross-attention", "cross_attention", 112646),
    )
    for y, height, title, mode, parameters in rows:
        d.panel(91, y, 182, height, mode)
        title_y = y + (8 if mode == "cross_attention" else 7.55)
        d.text(95.5, title_y, title, size=8.15, weight="bold", ha="left", color=COLORS[mode])
        d.text(269, title_y, f"{parameters:,} trainable parameters", color=PALETTE["muted"], ha="right")

    d.module(95, 16.8, 62.5, 25.4, "128 CSV rows", "+ activity question")
    d.module(163, 16.8, 56, 25.4, "Qwen", "Layers 0–27", kind="frozen", icon=True)
    d.module(225, 16.8, 44, 25.4, "6-class head", 'at “?”', kind="trainable")
    for start, end in ((85, 95), (157.5, 163), (219, 225)):
        d.arrow((start, 29.5), (end, 29.5), color=COLORS["numeric_text"])

    d.module(95, 63.3, 42, 24.7, "Signal", "encoder", kind="trainable", icon=True)
    d.module(140.8, 63.3, 36, 24.7, "Linear", "64→1536", kind="trainable")
    d.module(180.65, 63.3, 29.3, 24.7, "Soft", "tokens")
    d.module(213.8, 63.3, 25.8, 24.7, "Qwen", "0–27", kind="frozen")
    d.module(243.45, 63.3, 26.85, 24.7, "6-class", "head", kind="trainable")
    for start, end in ((85, 95), (137, 140.8), (176.8, 180.65), (209.95, 213.8), (239.6, 243.45)):
        d.arrow((start, 75.65), (end, 75.65), color=COLORS["plain"])

    cerulean = COLORS["cross_attention"]
    d.module(95, 128, 35, 17.5, "Question")
    d.module(134.5, 124.8, 41, 24.2, "Qwen", "0–23", kind="frozen", icon=True)
    d.module(95, 150.6, 66.8, 14.1, "Signal encoder", kind="trainable", icon=True)
    d.module(189, 151.65, 59, 13.6, "Cross-attn (d)", kind="trainable", icon=True, weight="normal")
    fill, stroke = MODULE_COLORS["frozen"]
    d.box(213, 113.25, 26.6, 35.7, fill, stroke, radius=2.0, lw=0.55, order=3)
    d.slabs(221.8, 116.6, "frozen")
    d.text(226.3, 132.15, "Qwen", weight="bold")
    d.text(226.3, 142.65, "24–27", color=PALETTE["muted"])
    d.module(243.45, 124.8, 26.85, 24.2, "6-class", "head", kind="trainable")
    d.operation(204.5, 136.75, "add")
    d.arrow((130, 136.75), (134.5, 136.75), color=cerulean)
    d.line(((175.5, 136.75), (182.5, 136.75)), color=cerulean)
    d.arrow((182.5, 136.75), (182.5, 123), (204.5, 123), (204.5, 132.65), color=cerulean)
    d.dot(182.5, 136.75, cerulean)
    d.text(169, 115.9, "Residual from layer 23", color=PALETTE["muted"])
    d.arrow((182.5, 136.75), (182.5, 155.5), (189, 155.5), color=cerulean)
    d.text(190, 141.8, "$Q$", color=cerulean)
    d.arrow((85, 157.4), (95, 157.4), color=cerulean)
    d.arrow((161.8, 162.9), (189, 162.9), color=cerulean)
    d.text(172.25, 155.8, "$K,V$", color=cerulean)
    d.arrow((204.5, 151.65), (204.5, 140.85), color=cerulean)
    d.arrow((208.6, 136.75), (213, 136.75), color=cerulean)
    d.arrow((239.6, 136.75), (243.45, 136.75), color=cerulean)


def _attention_detail(d):
    cerulean = COLORS["cross_attention"]
    d.line(((276.5, 2), (276.5, 168)), color=PALETTE["secondary_frame"], dash=(0, (3.2, 2.2)), order=1)
    d.panel(280, 2, 114, 166, "cross_attention")
    d.text(337, 9.5, "(d) Cross-attention block", size=8.15, weight="bold", color=cerulean)

    d.module(286.6, 17.5, 43.8, 14.5, "Text state $H$", kind="frozen", weight="normal")
    d.module(335, 17.5, 55, 15.6, "Signal patches $S$", weight="normal")
    d.module(287.5, 38, 42, 14.5, "LayerNorm", weight="normal")
    d.module(343, 38, 44, 14.5, "LayerNorm", weight="normal")
    for x, y_top, y_bottom in ((308.5, 32, 38), (362.5, 33.1, 38), (308.5, 52.5, 60)):
        d.arrow((x, y_top), (x, y_bottom))

    for x, name in ((308.5, "$W_q$"), (349.5, "$W_k$"), (380, "$W_v$")):
        d.module(x - 9, 60, 18, 14, name, kind="trainable", weight="normal")
    d.arrow((365, 52.5), (365, 55.5), (349.5, 55.5), (349.5, 60))
    d.arrow((365, 55.5), (380, 55.5), (380, 60))
    d.dot(365, 55.5, PALETTE["edge"])

    d.module(294, 81.5, 72, 17, r"Softmax($QK^{\top}/\sqrt{8}$)", weight="normal")
    d.arrow((308.5, 74), (308.5, 81.5))
    d.arrow((349.5, 74), (349.5, 81.5))
    d.operation(380, 90, "multiply")
    d.arrow((380, 74), (380, 85.9))
    d.arrow((366, 90), (375.9, 90))

    d.module(328, 108, 32, 13.5, "$W_o$", kind="trainable", weight="normal")
    d.arrow((380, 94.1), (380, 103), (344, 103), (344, 108))
    d.operation(344, 138.8, "add")
    d.arrow((344, 121.5), (344, 134.7), color=cerulean)
    d.arrow((286.6, 24.75), (284, 24.75), (284, 138.8), (339.9, 138.8), color=cerulean)
    d.text(312, 130.2, "Text residual $H$", color=cerulean)
    d.module(303, 150, 82, 13.5, "Layer 24 input · BF16", kind="frozen")
    d.arrow((344, 142.9), (344, 150))


def _legend(d):
    d.line(((2, 171), (394, 171)), color=PALETTE["grid"], lw=0.48, order=1)
    entries = (
        (2, "frozen", "Frozen Qwen2.5-1.5B-Instruct"),
        (105, "trainable", "Trainable module"),
        (169.4, "data", "Data or fixed operation"),
    )
    for x, kind, label in entries:
        fill, stroke = MODULE_COLORS[kind]
        d.box(x, 174.1, 6, 6.5, fill, stroke, radius=1.1, lw=0.5)
        d.text(x + 9.5, 177.4, label, ha="left")
    d.operation(254, 177.4, "add", radius=3.45)
    d.text(260.95, 177.4, "Residual add", ha="left")
    d.operation(306.5, 177.4, "multiply", radius=3.45)
    d.text(313.45, 177.4, "Attention weights × values", ha="left")


def build_architecture():
    style()
    cases = json.loads((ROOT / "runs/eval/case_studies.json").read_text(encoding="utf-8"))
    d = Diagram()
    _left_sensor_column(d, cases["activity_p8"]["correct_case"])
    _interface_rows(d)
    _attention_detail(d)
    _legend(d)
    d.verify_layout()
    pdf_path = ROOT / "report/figures/architecture.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    d.fig.savefig(pdf_path)
    min_pt, max_pt = _check_pdf(pdf_path)
    plt.close(d.fig)
    print(f"architecture.pdf: {min_pt:.2f}–{max_pt:.2f} pt，文字与图形通过间距检查。")


def main():
    build_architecture()
    build_report()


if __name__ == "__main__":
    main()
