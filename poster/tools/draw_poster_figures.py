import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
from PIL import Image


POSTER_PURPLE = "#7030A0"
POSTER_GOLD = "#F3E8AA"
INK = "#26212B"
MUTED = "#514A59"
EDGE = "#4E4557"
GRID = "#CEC5D6"
COLORS = {
    "numeric_text": "#595663",
    "plain": "#365D80",
    "qa": "#2F6B61",
    "binary": "#744F13",
    "cross_attention": POSTER_PURPLE,
    "text_only": "#403747",
}
AXIS_COLORS = (COLORS["plain"], POSTER_PURPLE, COLORS["binary"])
MOTIVATION_FRAME = (7014380, 5560858)
ARCHITECTURE_FRAME = (7106302, 4283921)
TIME = np.arange(128) / 50


def tint(color, color_share):
    return to_hex([1 - color_share * (1 - channel) for channel in to_rgb(color)])


FROZEN = tint(POSTER_PURPLE, 0.16)
TRAINABLE = tint(POSTER_GOLD, 0.68)
DATA = "#FDFCFA"


def signal_limits(signals, top):
    low = min(float(signal.min()) for signal in signals)
    high = max(float(signal.max()) for signal in signals)
    return low - (high - low) * 0.065, high + (high - low) * top


def signal_plot(axis, signal, limits, halves=None):
    assert signal.shape == (128, 3)
    labels = []
    if halves is not None:
        axis.axvspan(0, 1.28, color=tint(POSTER_GOLD, 0.50), lw=0, zorder=0)
        axis.axvspan(1.28, 2.56, color=tint(POSTER_PURPLE, 0.08), lw=0, zorder=0)
        axis.axvline(1.28, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=2)
        for x, half, value in zip((0.25, 0.75), ("First", "Second"), halves, strict=True):
            labels.append(axis.text(x, 0.962, f"{half} · {value:.5f} g²", transform=axis.transAxes,
                                    ha="center", va="top", fontsize=11.3, weight="bold"))
    for channel, color in zip(signal.T, AXIS_COLORS, strict=True):
        axis.plot(TIME, channel, color=color, lw=1.65, zorder=3)
    axis.set(xlim=(0, 2.56), ylim=limits, xticks=[0, 1.28, 2.56], xticklabels=["0", "1.28", "2.56"])
    ticks = MaxNLocator(nbins=3).tick_values(*limits)
    axis.set_yticks(ticks[(ticks >= limits[0]) & (ticks <= limits[1])])
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, lw=0.75, ls=(0, (4, 3)))
    axis.tick_params(labelsize=11.2, width=0.7, length=3, pad=2.5)
    return labels


def motivation(walking, subjects, original, reversal, variances, answers, window):
    fig = plt.figure(figsize=tuple(extent / 914400 for extent in MOTIVATION_FRAME))
    a, b, c, d = [fig.add_axes((x, y, 0.432, 0.338)) for x, y in (
        (0.068, 0.562), (0.544, 0.562), (0.068, 0.088), (0.544, 0.088),
    )]
    fig.text(0.068, 0.986, "(a) The same activity across two people", fontsize=15.5, weight="bold", va="top")
    fig.text(0.068, 0.506, "(b) Which half has greater variability?", fontsize=15.5, weight="bold", va="top")
    activity = window["activity"].removeprefix("WALKING_").replace("_", " ").capitalize()
    fig.text(0.976, 0.499, f"{window['window_id']} · S{window['subject_id']} · {activity}",
             fontsize=11.5, ha="right", va="top", color=MUTED)
    handles = [Line2D([0], [0], color=color, lw=1.75) for color in AXIS_COLORS]
    fig.legend(handles, ["x-axis", "y-axis", "z-axis"], loc="upper right", bbox_to_anchor=(0.976, 0.988),
               ncols=3, borderaxespad=0, handlelength=1.4, handletextpad=0.4, columnspacing=0.85,
               borderpad=0.38, fontsize=11, facecolor=tint(POSTER_PURPLE, 0.035), edgecolor=GRID)

    walking_limits = signal_limits(walking, top=0.08)
    for axis, record, signal in zip((a, b), subjects, walking, strict=True):
        signal_plot(axis, signal, walking_limits)
        group = {"train": "Training", "validation": "Validation"}[record["split"]]
        axis.text(0, 1.028, f"{group} S{record['subject_id']} · Walking · {record['window_id']}",
                  transform=axis.transAxes, fontsize=12.5, weight="bold", va="bottom")

    limits = signal_limits((original,), top=0.25)
    variance_labels = []
    for axis, signal, halves, order, answer in zip(
            (c, d), (original, reversal), variances, ("Original", "Reversed"), answers, strict=True):
        labels = signal_plot(axis, signal, limits, halves=halves)
        variance_labels.append((axis, labels, signal.max()))
        axis.text(0, 1.028, f"{order} order · Answer {answer}", transform=axis.transAxes,
                  fontsize=12.5, weight="bold", va="bottom")
        axis.set_xlabel("Time (s)", fontsize=11.5, weight="bold", labelpad=2)
    for axis in (a, c):
        axis.set_ylabel("Acceleration (g)", fontsize=11.5, weight="bold", labelpad=3)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for axis, labels, signal_max in variance_labels:
        top_of_signal = axis.transData.transform((0, signal_max))[1]
        for index, label in enumerate(labels):
            extent = label.get_window_extent(renderer)
            left, right = axis.transAxes.transform(((index / 2, 0), ((index + 1) / 2, 0)))[:, 0]
            if extent.x0 <= left or extent.x1 >= right or extent.y0 <= top_of_signal + renderer.points_to_pixels(1.65):
                raise ValueError(f"方差标注需要独立留白：{label.get_text()}")
    return fig


class Diagram:
    def __init__(self):
        width = 11.60
        height = width * ARCHITECTURE_FRAME[1] / ARCHITECTURE_FRAME[0]
        self.figure = plt.figure(figsize=(width, height))
        self.axes = self.figure.add_axes((0, 0, 1, 1), xlim=(0, width * 100), ylim=(height * 100, 0))
        self.axes.set_axis_off()
        self.module_labels = []
        self.icons = []

    def label(self, x, y, value, size=13.0, *, align="center", bold=False, color=INK):
        return self.axes.text(x, y, value, ha=align, va="center", fontsize=size,
                              fontweight="bold" if bold else "normal", color=color, zorder=8)

    def box(self, x, y, width, height, fill, *, radius=8, line=1.15, edge=INK, order=2):
        self.axes.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
            linewidth=line, edgecolor=edge, facecolor=fill, zorder=order,
        ))

    def line(self, points, *, color=INK, width=1.15, dash="solid", order=4):
        x, y = zip(*points, strict=True)
        self.axes.plot(x, y, color=color, lw=width, ls=dash, solid_capstyle="round", zorder=order)

    def arrow(self, *points, color=INK):
        if len(points) > 2:
            self.line(points[:-1], color=color, width=1.22)
        self.axes.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=10.0,
            shrinkA=0, shrinkB=0, linewidth=1.22, color=color, zorder=5,
        ))

    def face(self, points, fill):
        patch = Polygon(points, closed=True, facecolor=fill, edgecolor=INK, lw=0.85, zorder=5)
        self.icons.append(self.axes.add_patch(patch))

    def slabs(self, x, y, kind):
        colors = {
            "frozen": (FROZEN, tint(POSTER_PURPLE, 0.08), tint(POSTER_PURPLE, 0.44)),
            "trainable": (TRAINABLE, tint(POSTER_GOLD, 0.36), "#D1BD84"),
        }
        front, top, side = colors[kind]
        for shift, height in ((0, 28), (8, 23), (16, 19)):
            left, upper = x + shift, y + (28 - height) / 2
            right, lower, depth = left + 7, upper + height, 5.5
            self.face(((left, upper), (left + depth, upper - depth), (right + depth, upper - depth), (right, upper)), top)
            self.face(((right, upper), (right + depth, upper - depth), (right + depth, lower - depth), (right, lower)), side)
            self.face(((left, upper), (right, upper), (right, lower), (left, lower)), front)

    def module(self, x, y, width, height, title, subtitle=None, *, kind="data", icon=False, size=12.8, sub_size=10.8):
        fill = {"data": DATA, "frozen": FROZEN, "trainable": TRAINABLE}[kind]
        self.box(x, y, width, height, fill, radius=6, line=1.08, order=3)
        left, right = x + 4, x + width - 4
        if icon:
            self.slabs(x + 9, y + (height - 28) / 2 + 1, kind)
            left, right = x + 44, x + width - 6
        center = (left + right) / 2
        title_label = self.label(center, y + height / 2 - (12 if subtitle else 0), title, size, bold=True)
        self.module_labels.append((title_label, left, y + 3, right, y + height - 3))
        if subtitle:
            subtitle_label = self.label(center, y + height / 2 + 14, subtitle, sub_size, color=MUTED)
            self.module_labels.append((subtitle_label, left, y + 3, right, y + height - 3))

    def operation(self, x, y, kind):
        self.axes.add_patch(Circle((x, y), 12, facecolor=DATA, edgecolor=INK, lw=1.12, zorder=6))
        if kind == "add":
            self.line(((x - 7, y), (x + 7, y)), order=7)
            self.line(((x, y - 7), (x, y + 7)), order=7)
        elif kind == "multiply":
            self.line(((x - 5.5, y - 5.5), (x + 5.5, y + 5.5)), order=7)
            self.line(((x - 5.5, y + 5.5), (x + 5.5, y - 5.5)), order=7)
        else:
            raise ValueError(kind)

    def verify_layout(self):
        self.figure.canvas.draw()
        renderer = self.figure.canvas.get_renderer()
        for label, left, top, right, bottom in self.module_labels:
            bounds = label.get_window_extent(renderer)
            region = Bbox(self.axes.transData.transform(((left, bottom), (right, top))))
            if not (region.contains(*bounds.p0) and region.contains(*bounds.p1)):
                raise ValueError(f"方法图文字超出模块的文字区域：{label.get_text()}")
        icon_bounds = [icon.get_window_extent(renderer) for icon in self.icons]
        for label in self.axes.texts:
            bounds = label.get_window_extent(renderer)
            if any(bounds.overlaps(icon) for icon in icon_bounds):
                raise ValueError(f"方法图文字与图标重叠：{label.get_text()}")


def sensor_input(d, signals, window_id, sensor_icon):
    d.box(8, 10, 154, 628, tint(POSTER_PURPLE, 0.055), radius=12, line=1.45)
    d.label(85, 36, "Sensor window", 14.8, bold=True)
    d.box(18, 60, 134, 188, "white", radius=7, line=0.85, edge=EDGE, order=3)
    with Image.open(sensor_icon) as source:
        icon = np.asarray(source.convert("RGBA"))
    top, bottom = 69, 219
    half_width = (bottom - top) * icon.shape[1] / (2 * icon.shape[0])
    d.icons.append(d.axes.imshow(
        icon, extent=(85 - half_width, 85 + half_width, bottom, top),
        aspect="auto", interpolation="none", origin="upper", zorder=5,
    ))
    d.label(85, 234, "Waist-mounted phone", 9.8)

    d.label(85, 276, "Tri-axial acceleration", 10.6, bold=True)
    d.box(18, 296, 134, 210, "white", radius=7, line=0.88, edge=EDGE, order=3)
    signals = np.asarray(signals, dtype=float)
    assert signals.shape == (128, 3)
    centered = signals - np.median(signals, axis=0)
    amplitude = np.max(np.abs(centered))
    t = 38 + 106 * TIME / 2.56
    for name, values, color, center in zip("xyz", centered.T, AXIS_COLORS, (332, 390, 448), strict=True):
        d.line(((38, center), (144, center)), color=GRID, width=0.65, dash=(0, (3, 2)))
        d.line(tuple(zip(t, center - values / amplitude * 24, strict=True)), color=color, width=1.15)
        d.label(28, center, name, 11.4, bold=True, color=color)
    d.label(38, 488, "0", 10.0)
    d.label(144, 488, "2.56 s", 10.0, align="right")
    d.label(85, 535, f"UCI HAR · {window_id}", 10.4, color=MUTED)
    d.label(85, 569, "128 samples × 3 axes", 10.5, bold=True)
    d.label(85, 601, "50 Hz · total accel.", 10.0, color=MUTED)


def interfaces(d, parameters):
    sections = (
        (10, 152, "(a) Numerical text", "numeric_text"),
        (176, 174, "(b) Soft prompt", "plain"),
        (364, 274, "(c) Cross-attention", "cross_attention"),
    )
    for y, height, title, mode in sections:
        method_color = COLORS[mode]
        d.box(176, y, 662, height, tint(method_color, 0.085), radius=12, line=1.45)
        d.label(192, y + 27, title, 16.5, align="left", bold=True, color=method_color)
        d.label(822, y + 27, f"{parameters[mode]:,} trainable params", 13.0, align="right", bold=True)

    d.module(192, 68, 172, 74, "128 CSV rows", "+ question (~2.4K tok)")
    d.module(394, 68, 206, 74, "Frozen Qwen", "Layers 0–27", kind="frozen", icon=True)
    d.module(694, 68, 128, 74, "6-class head", 'Readout at “?”', kind="trainable")
    for start, end in ((162, 192), (364, 394), (600, 694)):
        d.arrow((start, 105), (end, 105), color=COLORS["numeric_text"])
    d.label(647, 86, 'Cached “?”', 11.4, color=MUTED)

    d.module(192, 234, 178, 74, "Signal encoder", "Patch features", kind="trainable", icon=True)
    d.module(382, 234, 86, 74, "Linear", "64 → 1536", kind="trainable")
    d.module(480, 234, 114, 74, "Soft tokens", "+ question")
    d.module(606, 234, 98, 74, "Qwen", "Layers 0–27", kind="frozen")
    d.module(716, 234, 106, 74, "6-class", 'head (“?”)', kind="trainable")
    for start, end in ((162, 192), (370, 382), (468, 480), (594, 606), (704, 716)):
        d.arrow((start, 271), (end, 271), color=COLORS["plain"])
    d.label(192, 330, "Auxiliary options: Temporal QA suffix or matched binary head", 12.2, align="left", color=MUTED)

    d.module(192, 430, 96, 72, "Activity", "question")
    d.module(306, 430, 120, 72, "Qwen", "Layers 0–23", kind="frozen")
    d.module(192, 530, 178, 68, "Signal encoder", "Patch features", kind="trainable", icon=True)
    d.module(456, 526, 122, 74, "Cross-attn", "See panel (d)", kind="trainable", size=12.8)
    d.module(618, 430, 102, 72, "Qwen", "Layers 24–27", kind="frozen")
    d.module(734, 430, 88, 72, "6-class", 'head', kind="trainable")
    d.operation(596, 466, "add")
    d.arrow((288, 466), (306, 466), color=POSTER_PURPLE)
    d.arrow((426, 466), (584, 466), color=POSTER_PURPLE)
    d.arrow((440, 466), (440, 546), (456, 546), color=POSTER_PURPLE)
    d.axes.add_patch(Circle((440, 466), 3.0, facecolor=POSTER_PURPLE, edgecolor="none", zorder=6))
    d.arrow((162, 564), (192, 564), color=POSTER_PURPLE)
    d.arrow((370, 574), (456, 574), color=POSTER_PURPLE)
    d.arrow((578, 564), (596, 564), (596, 478), color=POSTER_PURPLE)
    d.arrow((608, 466), (618, 466), color=POSTER_PURPLE)
    d.arrow((720, 466), (734, 466), color=POSTER_PURPLE)
    d.label(512, 446, "Residual from layer 23", 11.8, color=MUTED)
    d.label(426, 518, "$Q$", 13.4)
    d.label(408, 556, r"$K,\,V$", 13.4)
    d.label(614, 530, r"$\Delta$", 13.4)
    d.label(192, 619, "Signal encoder: Conv1d → GELU → avg pooling → sinusoidal PE", 12.0, align="left")
    d.label(822, 619, "$p=16$ or $8$", 12.0, align="right", color=MUTED)


def attention_detail(d):
    d.line(((850, 10), (850, 638)), width=1.1, dash=(0, (5, 4)), order=1)
    d.box(862, 10, 290, 628, tint(POSTER_PURPLE, 0.085), radius=12, line=1.45)
    d.label(1007, 37, "(d) Cross-attention block", 16.0, bold=True, color=POSTER_PURPLE)
    d.module(884, 68, 114, 66, "Text $H$", "Layer 23 · 1536", kind="frozen", size=13.0, sub_size=10.6)
    d.module(1010, 68, 130, 66, "Patches $S$", "$P$ patches · 64", size=13.0, sub_size=10.6)
    d.module(887, 166, 108, 38, "LayerNorm", size=12.0)
    d.module(1021, 166, 108, 38, "LayerNorm", size=12.0)
    d.module(914, 238, 54, 42, "$W_q$", kind="trainable", size=14.8)
    d.module(1008, 238, 54, 42, "$W_k$", kind="trainable", size=14.8)
    d.module(1084, 238, 54, 42, "$W_v$", kind="trainable", size=14.8)
    d.arrow((941, 134), (941, 166))
    d.arrow((1075, 134), (1075, 166))
    d.arrow((941, 204), (941, 238))
    d.arrow((1075, 204), (1075, 221), (1035, 221), (1035, 238))
    d.arrow((1075, 221), (1111, 221), (1111, 238))
    d.axes.add_patch(Circle((1075, 221), 2.9, facecolor=INK, edgecolor="none", zorder=6))
    d.module(888, 322, 184, 76, r"$\mathrm{Softmax}(QK^{\mathsf{T}}/\sqrt{8})$",
             "4 heads × 8 dim", size=14.0, sub_size=11.4)
    d.operation(1111, 360, "multiply")
    d.arrow((941, 280), (941, 322))
    d.arrow((1035, 280), (1035, 322))
    d.arrow((1111, 280), (1111, 348))
    d.arrow((1072, 360), (1099, 360))
    d.label(924, 301, "$Q$", 13.4)
    d.label(1018, 301, "$K$", 13.4)
    d.label(1128, 304, "$V$", 13.4)
    d.module(970, 440, 74, 44, "$W_o$", kind="trainable", size=14.8)
    d.arrow((1111, 372), (1111, 418), (1007, 418), (1007, 440))
    d.operation(1007, 534, "add")
    d.arrow((1007, 484), (1007, 522))
    d.label(1025, 504, r"$\Delta$", 13.4)
    d.arrow((884, 101), (872, 101), (872, 534), (995, 534))
    d.label(934, 514, "Text residual $H$", 11.4, color=MUTED)
    d.module(899, 576, 216, 44, "Layer 24 input · BF16", kind="frozen", size=12.6)
    d.arrow((1007, 546), (1007, 576))


def architecture(window, parameters, sensor_icon):
    diagram = Diagram()
    sensor_input(diagram, window["signal_128x3"], window["window_id"], sensor_icon)
    interfaces(diagram, parameters)
    attention_detail(diagram)
    for x, label, color in ((12, "Frozen Qwen2.5-1.5B-Instruct", FROZEN),
                            (332, "Trainable module", TRAINABLE), (534, "Data or fixed op", DATA)):
        diagram.box(x, 661, 20, 16, color, radius=3, line=0.9, order=3)
        diagram.label(x + 28, 669, label, 12.8, align="left")
    diagram.operation(730, 669, "add")
    diagram.label(750, 669, "Residual add", 12.8, align="left")
    diagram.operation(906, 669, "multiply")
    diagram.label(926, 669, "Attention × values", 12.8, align="left")
    diagram.verify_layout()
    return diagram.figure
