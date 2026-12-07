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
MOTIVATION_FRAME = (7014380, 4640858)
ARCHITECTURE_FRAME = (7106302, 3103921)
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
    a, b, c, d = [fig.add_axes((x, y, 0.423, 0.313)) for x, y in (
        (0.087, 0.573), (0.557, 0.573), (0.087, 0.097), (0.557, 0.097),
    )]
    fig.text(0.087, 0.985, "(a) The same activity across two people", fontsize=15.5, weight="bold", va="top")
    fig.text(0.087, 0.518, "(b) Which half has greater variability?", fontsize=15.5, weight="bold", va="top")
    activity = window["activity"].removeprefix("WALKING_").replace("_", " ").capitalize()
    fig.text(0.98, 0.510, f"{window['window_id']} · S{window['subject_id']} · {activity}",
             fontsize=11.5, ha="right", va="top", color=MUTED)
    handles = [Line2D([0], [0], color=color, lw=1.75) for color in AXIS_COLORS]
    fig.legend(handles, ["x-axis", "y-axis", "z-axis"], loc="upper right", bbox_to_anchor=(0.98, 0.987),
               ncols=3, borderaxespad=0, handlelength=1.4, handletextpad=0.4, columnspacing=0.85,
               borderpad=0.38, fontsize=11, facecolor=tint(POSTER_PURPLE, 0.035), edgecolor=GRID)

    walking_limits = signal_limits(walking, top=0.08)
    for axis, record, signal in zip((a, b), subjects, walking, strict=True):
        signal_plot(axis, signal, walking_limits)
        group = {"train": "Training", "validation": "Validation"}[record["split"]]
        axis.text(0, 1.035, f"{group} S{record['subject_id']} · Walking · {record['window_id']}",
                  transform=axis.transAxes, fontsize=12.5, weight="bold", va="bottom")

    limits = signal_limits((original,), top=0.27)
    variance_labels = []
    for axis, signal, halves, order, answer in zip(
            (c, d), (original, reversal), variances, ("Original", "Reversed"), answers, strict=True):
        labels = signal_plot(axis, signal, limits, halves=halves)
        variance_labels.append((axis, labels, signal.max()))
        axis.text(0, 1.035, f"{order} order · Answer {answer}", transform=axis.transAxes,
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
        width = 6.36 * ARCHITECTURE_FRAME[0] / ARCHITECTURE_FRAME[1]
        self.figure = plt.figure(figsize=(width, 6.36))
        self.axes = self.figure.add_axes((0, 0, 1, 1), xlim=(0, width * 100), ylim=(636, 0))
        self.axes.set_axis_off()
        self.module_labels = []
        self.icons = []

    def label(self, x, y, value, size=12.4, *, align="center", bold=False, color=INK):
        return self.axes.text(x, y, value, ha=align, va="center", fontsize=size,
                              fontweight="bold" if bold else "normal", color=color, zorder=8)

    def box(self, x, y, width, height, fill, *, radius=8, line=1.05, edge=INK, order=2):
        self.axes.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
            linewidth=line, edgecolor=edge, facecolor=fill, zorder=order,
        ))

    def line(self, points, *, color=INK, width=1.05, dash="solid", order=4):
        x, y = zip(*points, strict=True)
        self.axes.plot(x, y, color=color, lw=width, ls=dash, solid_capstyle="round", zorder=order)

    def arrow(self, *points, color=INK):
        if len(points) > 2:
            self.line(points[:-1], color=color, width=1.12)
        self.axes.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=9.5,
            shrinkA=0, shrinkB=0, linewidth=1.12, color=color, zorder=5,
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
        for shift, height in ((0, 29), (9, 24), (18, 20)):
            left, upper = x + shift, y + (29 - height) / 2
            right, lower, depth = left + 8, upper + height, 6
            self.face(((left, upper), (left + depth, upper - depth), (right + depth, upper - depth), (right, upper)), top)
            self.face(((right, upper), (right + depth, upper - depth), (right + depth, lower - depth), (right, lower)), side)
            self.face(((left, upper), (right, upper), (right, lower), (left, lower)), front)

    def module(self, x, y, width, height, title, subtitle=None, *, kind="data", icon=False, size=13.1):
        fill = {"data": DATA, "frozen": FROZEN, "trainable": TRAINABLE}[kind]
        self.box(x, y, width, height, fill, radius=6, line=1.0, order=3)
        left, right = x + 5, x + width - 5
        if icon:
            self.slabs(x + 11, y + (height - 29) / 2 + 1, kind)
            left, right = x + 52, x + width - 9
        center = (left + right) / 2
        title_label = self.label(center, y + height / 2 - (10 if subtitle else 0), title, size, bold=True)
        self.module_labels.append((title_label, left, y + 3, right, y + height - 3))
        if subtitle:
            subtitle_label = self.label(center, y + height / 2 + 13, subtitle, 11.2, color=MUTED)
            self.module_labels.append((subtitle_label, left, y + 3, right, y + height - 3))

    def operation(self, x, y, kind):
        self.axes.add_patch(Circle((x, y), 11, facecolor=DATA, edgecolor=INK, lw=1.05, zorder=6))
        if kind == "add":
            self.line(((x - 7, y), (x + 7, y)), order=7)
            self.line(((x, y - 7), (x, y + 7)), order=7)
        elif kind == "multiply":
            self.line(((x - 5, y - 5), (x + 5, y + 5)), order=7)
            self.line(((x - 5, y + 5), (x + 5, y - 5)), order=7)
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
    d.box(13, 15, 167, 560, tint(POSTER_PURPLE, 0.055), radius=13, line=1.4)
    d.label(96.5, 43, "Sensor window", 14, bold=True)
    d.box(27, 69, 139, 168, "white", radius=7, line=0.8, edge=EDGE, order=3)
    with Image.open(sensor_icon) as source:
        icon = np.asarray(source.convert("RGBA"))
    top, bottom = 79, 213
    half_width = (bottom - top) * icon.shape[1] / (2 * icon.shape[0])
    d.icons.append(d.axes.imshow(
        icon, extent=(96.5 - half_width, 96.5 + half_width, bottom, top),
        aspect="auto", interpolation="none", origin="upper", zorder=5,
    ))
    d.label(96.5, 224, "Waist-mounted phone", 9.8)

    d.label(96.5, 263, "Tri-axial acceleration", 11.25, bold=True)
    d.box(26, 284, 141, 167, "white", radius=7, line=0.85, edge=EDGE, order=3)
    signals = np.asarray(signals, dtype=float)
    assert signals.shape == (128, 3)
    centered = signals - np.median(signals, axis=0)
    amplitude = np.max(np.abs(centered))
    t = 43 + 115 * TIME / 2.56
    for name, values, color, center in zip("xyz", centered.T, AXIS_COLORS, (311, 357, 403), strict=True):
        d.line(((43, center), (158, center)), color=GRID, width=0.6, dash=(0, (3, 2)))
        d.line(tuple(zip(t, center - values / amplitude * 20, strict=True)), color=color, width=0.8)
        d.label(35, center, name, 9.8, bold=True, color=color)
    d.label(43, 434, "0", 8.6)
    d.label(157, 434, "2.56 s", 8.6, align="right")
    d.label(96.5, 475, f"UCI HAR · {window_id}", 10, color=MUTED)
    d.label(96.5, 509, "128 samples × 3 axes", 11.25, bold=True)
    d.label(96.5, 533, "50 Hz · total acceleration", 9.5, color=MUTED)


def interfaces(d, parameters):
    sections = (
        (15, 134, "(a) Numerical text", "numeric_text"),
        (162, 152, "(b) Soft prompt", "plain"),
        (327, 248, "(c) Cross-attention", "cross_attention"),
    )
    for y, height, title, mode in sections:
        method_color = COLORS[mode]
        d.box(197, y, 828, height, tint(method_color, 0.085), radius=13, line=1.4)
        d.label(214, y + 26, title, 17.3, align="left", bold=True, color=method_color)
        d.label(1008, y + 26, f"{parameters[mode]:,} trainable parameters", 13.0, align="right", bold=True)

    d.module(214, 65, 184, 62, "128 CSV rows", "+ activity question")
    d.module(431, 65, 242, 62, "Frozen Qwen", "Layers 0–27", kind="frozen", icon=True)
    d.module(854, 65, 154, 62, "6-class head", 'Readout at “?”', kind="trainable")
    for start, end in ((180, 214), (398, 431), (673, 854)):
        d.arrow((start, 96), (end, 96), color=COLORS["numeric_text"])
    d.label(763, 79, 'Cached “?” vector', 11.2, color=MUTED)

    d.module(214, 213, 192, 62, "Signal encoder", "Patch features", kind="trainable", icon=True)
    d.module(425, 213, 109, 62, "Linear layer", "64 → 1,536", kind="trainable")
    d.module(553, 213, 158, 62, "Soft tokens", "+ activity question")
    d.module(730, 213, 115, 62, "Qwen", "Layers 0–27", kind="frozen")
    d.module(864, 213, 144, 62, "6-class head", 'Readout at “?”', kind="trainable")
    for start, end in ((180, 214), (406, 425), (534, 553), (711, 730), (845, 864)):
        d.arrow((start, 244), (end, 244), color=COLORS["plain"])
    d.label(214, 294, "Training options: Temporal QA suffix or a binary head", 11.6, align="left", color=MUTED)

    d.module(214, 383, 120, 62, "Activity", "question")
    d.module(357, 383, 136, 62, "Qwen", "Layers 0–23", kind="frozen")
    d.module(214, 474, 197, 57, "Signal encoder", "Patch features", kind="trainable", icon=True)
    d.module(577, 461, 143, 65, "Cross-attention", "See panel (d)", kind="trainable", size=12.7)
    d.module(751, 383, 112, 62, "Qwen", "Layers 24–27", kind="frozen")
    d.module(884, 383, 124, 62, "6-class head", 'Readout at “?”', kind="trainable")
    d.operation(728, 414, "add")
    d.arrow((334, 414), (357, 414), color=POSTER_PURPLE)
    d.arrow((493, 414), (717, 414), color=POSTER_PURPLE)
    d.arrow((521, 414), (521, 476), (577, 476), color=POSTER_PURPLE)
    d.axes.add_patch(Circle((521, 414), 2.9, facecolor=POSTER_PURPLE, edgecolor="none", zorder=6))
    d.arrow((180, 502), (214, 502), color=POSTER_PURPLE)
    d.arrow((411, 502), (577, 502), color=POSTER_PURPLE)
    d.arrow((720, 490), (728, 490), (728, 425), color=POSTER_PURPLE)
    d.arrow((739, 414), (751, 414), color=POSTER_PURPLE)
    d.arrow((863, 414), (884, 414), color=POSTER_PURPLE)
    d.label(624, 397, "Residual from layer 23", 11.6, color=MUTED)
    d.label(545, 460, "$Q$", 13)
    d.label(490, 486, r"$K,\,V$", 13)
    d.label(746, 474, r"$\Delta$", 13)
    d.label(214, 552, "Signal encoder: Conv1d → GELU → average pooling → add sinusoidal position encoding", 11.8, align="left")
    d.label(1008, 552, "$p=16$ or $8$", 11.8, align="right", color=MUTED)


def attention_detail(d):
    d.line(((1039, 15), (1039, 575)), width=1.05, dash=(0, (5, 4)), order=1)
    d.box(1053, 15, 390, 560, tint(POSTER_PURPLE, 0.085), radius=13, line=1.4)
    d.label(1248, 43, "(d) Cross-attention block", 17.3, bold=True, color=POSTER_PURPLE)
    d.module(1086, 68, 142, 57, "Text state $H$", "Layer 23 · 1,536", kind="frozen")
    d.module(1261, 68, 162, 57, "Signal patches $S$", "$P$ patches · 64 features")
    d.module(1103, 158, 108, 33, "LayerNorm", size=12.1)
    d.module(1288, 158, 108, 33, "LayerNorm", size=12.1)
    d.module(1130, 223, 54, 37, "$W_q$", kind="trainable", size=14.5)
    d.module(1263, 223, 54, 37, "$W_k$", kind="trainable", size=14.5)
    d.module(1365, 223, 54, 37, "$W_v$", kind="trainable", size=14.5)
    d.arrow((1157, 125), (1157, 158))
    d.arrow((1342, 125), (1342, 158))
    d.arrow((1157, 191), (1157, 223))
    d.arrow((1342, 191), (1342, 207), (1290, 207), (1290, 223))
    d.arrow((1342, 207), (1392, 207), (1392, 223))
    d.axes.add_patch(Circle((1342, 207), 2.7, facecolor=INK, edgecolor="none", zorder=6))
    d.module(1104, 302, 205, 67, r"$\mathrm{Softmax}(QK^{\mathsf{T}}/\sqrt{8})$",
             "4 heads × 8 dimensions", size=14.0)
    d.operation(1362, 336, "multiply")
    d.arrow((1157, 260), (1157, 302))
    d.arrow((1290, 260), (1290, 302))
    d.arrow((1392, 260), (1392, 336), (1373, 336))
    d.arrow((1309, 336), (1351, 336))
    d.label(1141, 281, "$Q$", 13)
    d.label(1274, 281, "$K$", 13)
    d.label(1411, 282, "$V$", 13)
    d.module(1214, 407, 72, 37, "$W_o$", kind="trainable", size=14.5)
    d.arrow((1362, 347), (1362, 386), (1250, 386), (1250, 407))
    d.operation(1250, 490, "add")
    d.arrow((1250, 444), (1250, 479))
    d.label(1267, 464, r"$\Delta$", 13)
    d.arrow((1086, 96), (1070, 96), (1070, 490), (1239, 490))
    d.label(1150, 473, "Text residual $H$", 11.7, color=MUTED)
    d.module(1144, 526, 212, 34, "Layer 24 input · BF16", kind="frozen", size=12.5)
    d.arrow((1250, 501), (1250, 526))


def architecture(window, parameters, sensor_icon):
    diagram = Diagram()
    sensor_input(diagram, window["signal_128x3"], window["window_id"], sensor_icon)
    interfaces(diagram, parameters)
    attention_detail(diagram)
    for x, label, color in ((18, "Frozen Qwen2.5-1.5B-Instruct", FROZEN),
                            (395, "Trainable module", TRAINABLE), (635, "Data or fixed operation", DATA)):
        diagram.box(x, 597, 20, 15, color, radius=3, line=0.85, order=3)
        diagram.label(x + 27, 604.5, label, 12.4, align="left")
    diagram.operation(895, 604.5, "add")
    diagram.label(914, 604.5, "Residual add", 12.4, align="left")
    diagram.operation(1091, 604.5, "multiply")
    diagram.label(1110, 604.5, "Attention weights × values", 12.4, align="left")
    diagram.verify_layout()
    return diagram.figure
