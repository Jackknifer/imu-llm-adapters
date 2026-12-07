import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.colors as mcolors
import numpy as np
import pymupdf as fitz

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Bbox


ROOT = Path(__file__).resolve().parents[1]

PALETTE = {
    "ink": "#1E2430",
    "muted": "#526071",
    "edge": "#475569",
    "grid": "#E6ECF2",
    "secondary_frame": "#9EB0C4",
    "panel": "#F8FAFC",
    "sensor_panel": "#F6F9FC",
    "sensor_border": "#B8C7D9",
    "baseline_panel": "#F9FBFC",
    "featured_panel": "#F3F8FE",
    "highlight_band": "#EAF3FC",
    "patch_band": "#F4F7FB",
    "random_band": "#EEF2F6",
    "frozen_fill": "#EDF5FD",
    "frozen_stroke": "#4A83BD",
    "trainable_fill": "#FEF0F3",
    "trainable_stroke": "#CF627D",
    "data_fill": "#FFFFFF",
    "data_stroke": "#64748B",
    "error_accent": "#C44D6B",
    "apricot_fill": "#FEF4E8",
    "apricot_ink": "#B96B23",
}

COLORS = {
    "cross_attention": "#2B6CB0",  # crisp cobalt / cerulean blue (featured hero)
    "plain": "#D15B78",            # fresh coral rose (soft prompt primary baseline)
    "binary": "#1E9B82",           # clean mint teal (+ Binary auxiliary control)
    "qa": "#E08A3C",               # bright warm apricot (+ Temporal QA control)
    "numeric_text": "#7B8A9E",     # airy cool slate (serialization baseline)
    "text_only": "#334155",        # crisp charcoal slate (frozen text-only baseline)
}

AXIS_COLORS = ("#2B6CB0", "#D15B78", "#1E9B82")  # x / y / z tri-axial traces


def tint(color, share):
    """Blend ``color`` toward white by ``share`` (0 = white, 1 = color)."""
    rgb = np.asarray(mcolors.to_rgb(color))
    return mcolors.to_hex(1.0 - share * (1.0 - rgb))


TINTS = {
    "cross_attention": "#D3E6FA",
    "plain": "#F8DBE3",
    "binary": "#E5F7F3",
    "qa": "#FEF3E6",
    "numeric_text": "#EFF3F7",
    "text_only": "#E2E8F0",
}

SIZES = [4, 8, 12, 17]
TRAIN_WINDOWS = [1376, 2762, 4194, 5891]
LABELS = {
    "numeric_text": "Numerical text",
    "plain": "Soft prompt",
    "cross_attention": "Cross-attention",
    "qa": "+ Temporal QA",
    "binary": "+ Binary",
    "text_only": "Text only",
}
MARKERS = {
    "numeric_text": "D",
    "plain": "s",
    "cross_attention": "o",
    "qa": "^",
    "binary": "P",
}

SERIF_STACK = ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"]


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------
def load_sources():
    with (ROOT / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 40, len(rows)
    data = {
        name: json.loads((ROOT / "runs/eval" / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("activity_summary", "temporal_qa_summary", "arc_easy_summary", "case_studies")
    }
    return rows, data


def group(rows, mode, patch="16", subjects=17):
    selected = sorted(
        (
            row
            for row in rows
            if row["mode"] == mode
            and row["patch_size"] == patch
            and int(row["train_subjects"]) == subjects
        ),
        key=lambda row: int(row["seed"]),
    )
    assert [int(row["seed"]) for row in selected] == [42, 43], (mode, patch, subjects)
    return selected


def mean(rows, mode, field="test_macro_f1", patch="16", subjects=17):
    return float(np.mean([float(row[field]) for row in group(rows, mode, patch, subjects)]))


# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------
def style(size=7.6):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": SERIF_STACK,
            "mathtext.fontset": "stix",
            "font.size": size,
            "axes.labelsize": size,
            "axes.labelweight": "normal",
            "axes.titlesize": size + 0.6,
            "axes.titleweight": "bold",
            "xtick.labelsize": size - 0.3,
            "ytick.labelsize": size - 0.3,
            "legend.fontsize": size - 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "axes.edgecolor": PALETTE["edge"],
            "text.color": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "axes.grid": False,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.5,
            "grid.linestyle": (0, (3.2, 2.6)),
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.columnspacing": 1.25,
            "legend.handletextpad": 0.45,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.dpi": 144,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=PALETTE["grid"], linewidth=0.48, linestyle="-")
    ax.set_axisbelow(True)


def panel_title(ax, title, note=None, pad=4.0, note_gap=4.5, note_color=None, note_bold=False):
    title_offset = pad
    if note:
        title_offset += note_gap + 8.6
        ax.annotate(
            note, (0, 1), xycoords="axes fraction", xytext=(0, note_gap), textcoords="offset points",
            va="bottom", fontsize=7.55, fontweight="bold" if note_bold else "normal",
            color=note_color or PALETTE["muted"],
        )
    ax.annotate(
        title, (0, 1), xycoords="axes fraction", xytext=(0, title_offset), textcoords="offset points",
        va="bottom", fontsize=8.2, fontweight="bold",
    )


# ---------------------------------------------------------------------------
# PDF export checks: font floor, embedded TrueType, text inside page
# ---------------------------------------------------------------------------
def _check_pdf(pdf_path, min_pt=7.25):
    doc = fitz.open(pdf_path)
    page = doc[0]
    scale = 396.0 / page.rect.width
    sizes = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                text = span["text"].strip()
                if not text:
                    continue
                rect = fitz.Rect(span["bbox"])
                if not fitz.Rect(page.rect.x0 - 0.75, page.rect.y0 - 0.75, page.rect.x1 + 0.75, page.rect.y1 + 0.75).contains(rect):
                    raise ValueError(f"{pdf_path.name}: 文字超出页面 {span['text']!r}")
                if span["size"] * scale >= min_pt - 0.015 or len(text) >= 3:
                    sizes.append(span["size"] * scale)
    if not sizes:
        raise ValueError(f"{pdf_path.name}: PDF 缺少可检索文字")
    if min(sizes) < min_pt:
        raise ValueError(
            f"{pdf_path.name}: 缩放至 396pt 后最小字号 {min(sizes):.2f}pt < {min_pt}pt"
        )
    fonts = page.get_fonts()
    for _xref, ext, font_type, _base, *_rest in fonts:
        if font_type == "Type3" or ext not in ("ttf", "otf", "cff"):
            raise ValueError(f"{pdf_path.name}: 非 TrueType 嵌入字体 {font_type}/{ext}")
    doc.close()
    return min(sizes), max(sizes)


def _text_items(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    items = []
    for leg in fig.legends:
        if leg.get_visible():
            items.append(("figure legend", leg.get_window_extent(renderer)))
    for ax_idx, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        if ax.axison:
            for name, label in (("xlabel", ax.xaxis.label), ("ylabel", ax.yaxis.label)):
                if label.get_visible() and label.get_text().strip():
                    items.append((f"ax{ax_idx} {name} {label.get_text()!r}", label.get_window_extent(renderer)))
            leg = ax.get_legend()
            if leg is not None and leg.get_visible():
                items.append((f"ax{ax_idx} legend", leg.get_window_extent(renderer)))
            for kind, labels in (("xtick", ax.get_xticklabels()), ("ytick", ax.get_yticklabels())):
                visible = [lab for lab in labels if lab.get_visible() and lab.get_text().strip()]
                for left in visible:
                    items.append((f"ax{ax_idx} {kind} {left.get_text()!r}", left.get_window_extent(renderer)))
        for label in ax.get_children():
            if isinstance(label, Text) and label.get_visible() and label.get_text().strip():
                bounds = Text.get_window_extent(label, renderer)
                items.append((f"ax{ax_idx} text {label.get_text()!r}", bounds))
    for idx, text in enumerate(fig.texts):
        if text.get_visible() and text.get_text().strip():
            items.append((f"figure text {idx}", text.get_window_extent(renderer)))
    return items


def _check_collisions(fig, name, min_gap=3.0):
    items = _text_items(fig)
    renderer = fig.canvas.get_renderer()
    gap = renderer.points_to_pixels(min_gap)
    for index, (name_a, box_a) in enumerate(items):
        if not (fig.bbox.contains(*box_a.p0) and fig.bbox.contains(*box_a.p1)):
            raise ValueError(f"{name}: 文字超出画布 {name_a}")
        for name_b, box_b in items[index + 1 :]:
            x_gap = max(box_a.x0 - box_b.x1, box_b.x0 - box_a.x1, 0)
            y_gap = max(box_a.y0 - box_b.y1, box_b.y0 - box_a.y1, 0)
            distance = np.hypot(x_gap, y_gap)
            if distance < gap:
                points = distance * min_gap / gap
                raise ValueError(f"{name}: 文字间距 {points:.2f} pt，{name_a} / {name_b}")


def _check_marker_gap(ax, label, point, radius):
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    x, y = ax.transData.transform(point)
    marker_radius = renderer.points_to_pixels(radius)
    marker = Bbox.from_extents(x - marker_radius, y - marker_radius, x + marker_radius, y + marker_radius)
    if Text.get_window_extent(label, renderer).padded(renderer.points_to_pixels(3)).overlaps(marker):
        raise ValueError(f"标注与标记间距不足 3 pt：{label.get_text()}")


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    _check_collisions(fig, name)
    pdf_path = directory / f"{name}.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)
    min_pt, max_pt = _check_pdf(pdf_path)
    print(f"{pdf_path.name}: {min_pt:.2f}–{max_pt:.2f} pt，文字通过间距检查。")


def _seed_scatter(ax, ns, pairs, color, jitter=0.13):
    for n, pair in zip(ns, pairs, strict=True):
        ax.scatter(
            [n - jitter, n + jitter],
            pair,
            s=15,
            facecolors="white",
            edgecolors=color,
            linewidths=0.72,
            zorder=3,
        )


# ---------------------------------------------------------------------------
# Fig. 1  Data efficiency on unseen subjects
# ---------------------------------------------------------------------------
def data_efficiency(rows, directory):
    style()
    fig, ax = plt.subplots(figsize=(5.5, 2.44))
    fig.subplots_adjust(left=0.105, right=0.984, bottom=0.277, top=0.835)

    modes = ["numeric_text", "plain", "qa", "binary", "cross_attention"]
    styles = {
        "numeric_text": {"ls": (0, (5, 2)), "lw": 1.05, "z": 3},
        "plain": {"ls": "-", "lw": 1.35, "z": 5},
        "qa": {"ls": (0, (2.4, 1.8)), "lw": 1.2, "z": 4},
        "binary": {"ls": "none", "lw": 0.0, "z": 6},
        "cross_attention": {"ls": "-", "lw": 1.9, "z": 7},
    }
    endpoint = {}
    ax.axvspan(16.45, 17.48, color=PALETTE["highlight_band"], lw=0, zorder=0)
    for mode in modes:
        ns = [4, 17] if mode == "binary" else SIZES
        patch = "" if mode == "numeric_text" else "16"
        pairs = np.asarray(
            [[float(row["test_macro_f1"]) for row in group(rows, mode, patch, n)] for n in ns]
        )
        mean_values = pairs.mean(axis=1)
        endpoint[mode] = float(mean_values[-1])
        if mode in ("plain", "cross_attention"):
            ax.fill_between(
                ns,
                pairs.min(axis=1),
                pairs.max(axis=1),
                color=COLORS[mode],
                alpha=0.14,
                linewidth=0,
                zorder=1,
            )
        _seed_scatter(ax, ns, pairs, COLORS[mode])
        plot_x = [n + 0.32 for n in ns] if mode == "binary" else ns
        ax.plot(
            plot_x,
            mean_values,
            color=COLORS[mode],
            marker=MARKERS[mode],
            markersize=4.4 if mode != "binary" else 5.4,
            markeredgecolor="white",
            markeredgewidth=0.45,
            linewidth=styles[mode]["lw"],
            linestyle=styles[mode]["ls"],
            label=labels(mode),
            zorder=styles[mode]["z"],
        )

    gain_binary = round(endpoint["binary"], 4) - round(endpoint["plain"], 4)
    ax.annotate(
        "",
        xy=(17.72, endpoint["binary"]),
        xytext=(17.72, endpoint["plain"]),
        arrowprops={"arrowstyle": "<->", "color": COLORS["binary"], "lw": 0.85, "shrinkA": 0, "shrinkB": 0},
        zorder=8,
    )
    ax.annotate(
        f"+{gain_binary:.4f}",
        xy=(17.72, endpoint["binary"] + 0.002),
        xytext=(18.02, 0.810),
        color=COLORS["binary"],
        fontsize=7.7,
        fontweight="bold",
        ha="center",
        va="center",
        bbox={"boxstyle": "square,pad=0.10", "facecolor": "white", "edgecolor": "none"},
        arrowprops={"arrowstyle": "-", "color": COLORS["binary"], "lw": 0.55, "shrinkA": 1.5, "shrinkB": 1.5},
        zorder=9,
    )
    ax.set(
        xticks=SIZES,
        xticklabels=[f"{n}\n{w:,}" for n, w in zip(SIZES, TRAIN_WINDOWS, strict=True)],
        xlabel="Training subjects (training windows)",
        ylabel="Unseen-subject macro-F1",
        xlim=(3.45, 18.75),
        ylim=(0.34, 0.845),
        yticks=[0.4, 0.5, 0.6, 0.7, 0.8],
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.045),
        ncols=5,
        frameon=False,
        handlelength=1.35,
        columnspacing=1.1,
        handletextpad=0.45,
        borderaxespad=0,
    )
    grid(ax)
    save(fig, directory, "fig1_data_efficiency")


def labels(mode):
    if mode == "binary":
        return "+ Binary (4 & 17 subj.)"
    return LABELS[mode]


# ---------------------------------------------------------------------------
# Fig. 2  Main 17-subject comparison and zero-parameter patch ablation
# ---------------------------------------------------------------------------
def main_ablation(rows, directory):
    style()
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(5.5, 2.74),
        gridspec_kw={"width_ratios": [1.02, 1.0]},
    )
    fig.subplots_adjust(left=0.158, right=0.98, bottom=0.253, top=0.735, wspace=0.43)

    modes = ["numeric_text", "plain", "qa", "binary", "cross_attention"]
    base_x = 0.37
    a.axhspan(3.67, 4.33, color=PALETTE["highlight_band"], lw=0, zorder=0)
    for y, mode in enumerate(modes):
        patch = "" if mode == "numeric_text" else "16"
        vals = [float(r["test_macro_f1"]) for r in group(rows, mode, patch)]
        avg = float(np.mean(vals))
        a.hlines(y, min(vals), max(vals), color=COLORS[mode], linewidth=1.9, alpha=0.85, zorder=3)
        a.scatter(vals, [y, y], s=17, facecolors="white", edgecolors=COLORS[mode], linewidths=0.8, zorder=4)
        a.scatter(
            avg,
            y,
            s=34,
            color=COLORS[mode],
            edgecolors="white",
            linewidths=0.55,
            zorder=5,
            marker=MARKERS[mode],
        )
        a.text(
            0.893,
            y,
            f"{avg:.4f}",
            color=COLORS[mode] if mode in ("binary", "cross_attention") else PALETTE["ink"],
            fontsize=7.5,
            fontweight="bold" if mode in ("binary", "cross_attention") else "normal",
            ha="right",
            va="center",
        )
    a.set(
        yticks=range(5),
        yticklabels=[LABELS[mode] for mode in modes],
        xlim=(base_x, 0.905),
        ylim=(4.55, -0.55),
        xticks=[0.4, 0.5, 0.6, 0.7, 0.8],
        xlabel="Test macro-F1",
    )
    panel_title(a, "(a) Main activity comparison", "17 training subjects · $p=16$", pad=18)
    grid(a, "x")

    b.axvspan(0.78, 1.22, color=PALETTE["patch_band"], lw=0, zorder=0)
    endpoint_labels = []
    for mode in ("plain", "cross_attention"):
        vals = [mean(rows, mode, patch=p) for p in ("16", "8")]
        gain = round(vals[1], 4) - round(vals[0], 4)
        shift = -0.07 if mode == "plain" else 0.07
        positions = (shift, 1 + shift)
        b.plot(
            positions,
            vals,
            color=COLORS[mode],
            marker=MARKERS[mode],
            linewidth=1.8,
            markersize=5.0,
            markeredgecolor="white",
            markeredgewidth=0.55,
            label=f"{LABELS[mode]}  (+{gain:.4f})",
            zorder=5,
        )
        second = (0, 7, "center", "bottom") if mode == "plain" else (6.5, -8, "left", "top")
        for x, value, (dx, dy, ha, va) in zip(positions, vals, ((-6.5, 0, "right", "center"), second), strict=True):
            label = b.annotate(
                f"{value:.4f}", (x, value), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=7.5, fontweight="bold", color=COLORS[mode], zorder=6,
            )
            endpoint_labels.append((label, (x, value)))
    b.set(
        xticks=[0, 1],
        xticklabels=["$p=16$\n8 patches", "$p=8$\n16 patches"],
        xlabel="Pooling patch stride",
        ylabel="Test macro-F1",
        xlim=(-0.57, 1.59),
        ylim=(0.545, 0.897),
    )
    b.set_yticks([0.60, 0.70, 0.80])
    b.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.052),
        frameon=False,
        fontsize=7.35,
        handlelength=1.4,
        labelspacing=0.32,
        borderaxespad=0,
    )
    panel_title(b, "(b) Patch-length ablation", pad=31.1)
    grid(b)
    for label, _ in endpoint_labels:
        for _, marker in endpoint_labels:
            _check_marker_gap(b, label, marker, radius=2.5)
    save(fig, directory, "fig2_main_and_patch_ablation")


# ---------------------------------------------------------------------------
# Fig. 3  Confusion matrix and per-subject generalization
# ---------------------------------------------------------------------------
def confusion_subjects(activity, directory):
    style(7.6)
    runs = activity["runs"]
    best = runs["soft-prompt-plain-17-p8-s43-bfloat16"]
    cm = np.asarray(best["confusion_matrix"], dtype=float)
    assert int(cm.sum()) == activity["test_windows"]
    rates = cm / cm.sum(axis=1, keepdims=True)

    fig = plt.figure(figsize=(5.5, 5.12))
    outer = fig.add_gridspec(
        2, 1, height_ratios=[1.02, 1.0], hspace=0.62, left=0.11, right=0.985, top=0.916, bottom=0.094
    )
    top = outer[0].subgridspec(1, 2, width_ratios=[1.16, 0.84], wspace=0.16)
    a = fig.add_subplot(top[0])
    card = fig.add_subplot(top[1])
    b = fig.add_subplot(outer[1])

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "paper_cerulean",
        ["#FAFBFD", "#DCEBF9", "#8DBBE8", "#387AC2", "#1E4E8C"],
    )
    mesh = a.imshow(rates, vmin=0, vmax=1, cmap=cmap, aspect="equal")
    labels6 = ["Walk", "Up", "Down", "Sit", "Stand", "Lie"]
    a.set(
        xticks=range(6),
        xticklabels=labels6,
        yticks=range(6),
        yticklabels=labels6,
        xlabel="Predicted activity",
        ylabel="True activity",
    )
    panel_title(
        a,
        "(a) Confusion matrix",
        "soft prompt · $p=8$ · s43 · F1 = 0.8127",
        pad=4.0,
    )
    a.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    a.set_yticks(np.arange(-0.5, 6, 1), minor=True)
    a.grid(which="minor", color="white", linestyle="-", linewidth=1.3)
    a.tick_params(which="minor", bottom=False, left=False)
    for spine in a.spines.values():
        spine.set_visible(False)

    emphasis = {(1, 0), (3, 4), (4, 3)}
    for row in range(6):
        for col in range(6):
            value = rates[row, col]
            hi = (row, col) in emphasis
            if value == 0:
                color = "#94A3B8"
            elif value > 0.55:
                color = "white"
            elif hi:
                color = PALETTE["error_accent"]
            else:
                color = PALETTE["ink"]
            a.text(
                col,
                row,
                f"{100 * value:.0f}",
                ha="center",
                va="center",
                fontsize=7.35,
                fontweight="bold" if (hi or row == col) else "normal",
                color=color,
            )
    for row, col in emphasis:
        a.add_patch(
            Rectangle(
                (col - 0.465, row - 0.465),
                0.93,
                0.93,
                fill=False,
                edgecolor=PALETTE["error_accent"],
                linewidth=1.15,
                zorder=5,
            )
        )
    cbar = fig.colorbar(mesh, ax=a, fraction=0.042, pad=0.048, ticks=[0.0, 0.5, 1.0])
    cbar.ax.set_yticklabels(["0", "50", "100"], fontsize=7.35)
    cbar.set_label("Row share (%)", fontsize=7.4, labelpad=4.0)
    cbar.outline.set_linewidth(0.45)
    cbar.outline.set_edgecolor(PALETTE["grid"])
    cbar.ax.tick_params(width=0.45, length=2.0, pad=1.5)

    card.axis("off")
    card.set_xlim(0, 1)
    card.set_ylim(0, 1)
    panel = FancyBboxPatch(
        (0.02, 0.10),
        0.94,
        0.80,
        boxstyle="round,pad=0.012,rounding_size=0.035",
        facecolor=PALETTE["sensor_panel"],
        edgecolor=PALETTE["sensor_border"],
        linewidth=0.6,
        clip_on=False,
    )
    card.add_patch(panel)
    card.text(0.09, 0.815, "Dominant error modes", fontsize=7.7, fontweight="bold", color=PALETTE["ink"])
    card.text(
        0.09,
        0.665,
        "Stair vs. level gait",
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["error_accent"],
    )
    card.text(
        0.09,
        0.545,
        f"Up $\\rightarrow$ Walk: {100 * rates[1, 0]:.0f}% ({int(cm[1, 0])} w)",
        fontsize=7.3,
        color=PALETTE["muted"],
    )
    card.text(
        0.09,
        0.405,
        "Static posture ambiguity",
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["error_accent"],
    )
    card.text(
        0.09,
        0.285,
        f"Sit $\\rightarrow$ Stand: {100 * rates[3, 4]:.0f}% ({int(cm[3, 4])} w)",
        fontsize=7.3,
        color=PALETTE["muted"],
    )
    card.text(
        0.09,
        0.175,
        f"Stand $\\rightarrow$ Sit: {100 * rates[4, 3]:.0f}% ({int(cm[4, 3])} w)",
        fontsize=7.3,
        color=PALETTE["muted"],
    )

    subjects = [str(s) for s in activity["test_subjects"]]
    x = np.arange(len(subjects))
    width = 0.255
    method_specs = [
        ("numeric_text", "numeric-text-17", -width),
        ("plain", "soft-prompt-plain-17-p16", 0.0),
        ("cross_attention", "cross-attention-17-p16", +width),
    ]
    means = {}
    for idx in range(len(subjects)):
        if idx % 2 == 1:
            b.axvspan(idx - 0.45, idx + 0.45, color=PALETTE["panel"], zorder=0)
    for mode, prefix, offset in method_specs:
        seed_pairs = [
            [runs[f"{prefix}-s{seed}-bfloat16"]["per_subject"][n]["macro_f1"] for seed in (42, 43)]
            for n in subjects
        ]
        values = [float(np.mean(pair)) for pair in seed_pairs]
        means[mode] = values
        b.bar(
            x + offset,
            values,
            width=width * 0.86,
            color=TINTS[mode],
            edgecolor=COLORS[mode],
            linewidth=0.55,
            label=LABELS[mode],
            zorder=3,
        )
        b.vlines(
            x + offset,
            [min(pair) for pair in seed_pairs],
            [max(pair) for pair in seed_pairs],
            color=COLORS[mode],
            linewidth=0.8,
            alpha=0.85,
            zorder=4,
        )

    wins = int(np.sum(np.asarray(means["cross_attention"]) > np.asarray(means["plain"])))
    ca_mean = float(np.mean(means["cross_attention"]))
    sp_mean = float(np.mean(means["plain"]))
    b.set(
        xticks=x,
        xticklabels=[f"S{s}" for s in subjects],
        xlabel="Unseen test subject (bars: two-seed mean; ticks: seed range)",
        ylabel="Per-subject macro-F1",
        ylim=(0.0, 1.06),
        xlim=(-0.55, len(subjects) - 0.45),
        yticks=[0.0, 0.25, 0.50, 0.75, 1.00],
    )
    panel_title(
        b,
        "(b) Per-subject generalization across 9 unseen subjects",
        f"$p=16$ · cross-attention $>$ soft prompt on {wins}/{len(subjects)} "
        f"subjects ({ca_mean:.4f} vs. {sp_mean:.4f})",
        pad=4.0,
        note_gap=22,
        note_color=COLORS["cross_attention"],
        note_bold=True,
    )
    b.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.037),
        ncols=3,
        frameon=False,
        handlelength=1.1,
        columnspacing=0.8,
        handletextpad=0.35,
        borderaxespad=0,
    )
    grid(b)
    save(fig, directory, "fig3_confusion_and_subjects")


# ---------------------------------------------------------------------------
# Fig. 4  Temporal QA broken-axis consistency and ARC-Easy retention
# ---------------------------------------------------------------------------
def temporal_arc(rows, temporal, arc, directory):
    style(7.6)
    fig = plt.figure(figsize=(5.5, 3.17))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.36], wspace=0.49, left=0.105, right=0.985, top=0.75, bottom=0.18)
    left = outer[0].subgridspec(2, 1, height_ratios=[1.0, 3.0], hspace=0.13)
    top = fig.add_subplot(left[0])
    a = fig.add_subplot(left[1], sharex=top)
    b = fig.add_subplot(outer[1])

    chance = 100.0 / 16.0
    top.axhspan(chance - 0.10, chance + 0.10, color=PALETTE["random_band"], lw=0, zorder=0)
    top.axhline(chance, color=COLORS["text_only"], linestyle=(0, (4, 2.6)), linewidth=0.9, zorder=3)
    top.text(
        3.75,
        chance + 0.16,
        f"Random = {chance:.2f}%",
        color=COLORS["text_only"],
        fontsize=7.3,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    top.set_ylim(5.85, 6.85)
    top.set_yticks([chance])
    top.set_yticklabels(["6.25"])
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    panel_title(top, "(a) Four-question Temporal QA", "16 soft-prompt models · observed 0.00–0.98%", pad=4.0)
    grid(top)

    peak = (0.0, 0.0, "qa")
    for mode in ("plain", "qa"):
        pairs = np.asarray(
            [
                [
                    temporal["runs"][f"soft-prompt-{mode}-{n}-p16-s{seed}-bfloat16"]["all4_rate"] * 100.0
                    for seed in (42, 43)
                ]
                for n in SIZES
            ]
        )
        mean_values = pairs.mean(axis=1)
        _seed_scatter(a, SIZES, pairs, COLORS[mode])
        a.plot(
            SIZES,
            mean_values,
            color=COLORS[mode],
            marker=MARKERS[mode],
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.45,
            linewidth=1.25,
            label=LABELS[mode],
            zorder=4,
        )
        row, seed = np.unravel_index(np.argmax(pairs), pairs.shape)
        if pairs[row, seed] >= peak[0]:
            peak = (pairs[row, seed], SIZES[row] + (-0.13, 0.13)[seed], mode)
    peak_y, peak_x, peak_mode = peak
    peak_label = a.annotate(
        f"peak {peak_y:.2f}%",
        xy=(peak_x, peak_y),
        xytext=(-11, 7),
        textcoords="offset points",
        fontsize=7.55,
        color=COLORS[peak_mode],
        fontweight="bold",
        ha="right",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": COLORS[peak_mode], "lw": 0.55, "shrinkA": 3, "shrinkB": 4},
    )
    a.set(
        xticks=SIZES,
        xlabel="Training subjects",
        ylabel="All four correct (%)",
        ylim=(-0.07, 1.28),
        xlim=(3.35, 18.0),
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0.0", "0.5", "1.0"],
    )
    handles, names = a.get_legend_handles_labels()
    fig.legend(
        handles, names,
        loc="upper left",
        bbox_to_anchor=(0.105, 0.967),
        ncols=2,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.0,
        borderaxespad=0,
    )
    grid(a)
    d = 0.020
    for axis, y in ((top, 0.0), (a, 1.0)):
        axis.plot(
            (-d, +d),
            (y - d * 1.6, y + d * 1.6),
            transform=axis.transAxes,
            color=PALETTE["edge"],
            linewidth=0.7,
            clip_on=False,
            zorder=6,
        )
    _check_marker_gap(a, peak_label, (peak_x, peak_y), radius=2.3)

    # (b) ARC-Easy retention
    baseline = 100.0 * arc["text_only"]["accuracy"]
    b.axhspan(3.54, 4.46, color=PALETTE["highlight_band"], lw=0, zorder=0)
    b.axvline(baseline, color=COLORS["text_only"], linestyle=(0, (4, 2.6)), linewidth=0.85, zorder=1)
    entries = [
        ("text_only", "Text only", baseline, 0.0, COLORS["text_only"]),
        ("numeric_text", "Numerical", 100.0 * arc["numeric_text"]["accuracy"], 100.0 * arc["numeric_text"]["change_rate"], COLORS["numeric_text"]),
        ("plain", "Soft prompt", mean(rows, "plain", "arc_accuracy") * 100.0, mean(rows, "plain", "arc_change_rate") * 100.0, COLORS["plain"]),
        ("qa", "+ QA", mean(rows, "qa", "arc_accuracy") * 100.0, mean(rows, "qa", "arc_change_rate") * 100.0, COLORS["qa"]),
        ("cross_attention", "Cross-attn", mean(rows, "cross_attention", "arc_accuracy") * 100.0, mean(rows, "cross_attention", "arc_change_rate") * 100.0, COLORS["cross_attention"]),
    ]
    height = 0.31
    offset = 0.23
    for y, (mode, _name, accuracy, changed, color) in enumerate(entries):
        b.barh(y - offset, accuracy, height=height, color=TINTS[mode], edgecolor=color, linewidth=0.55, zorder=3)
        b.barh(y + offset, changed, height=height, color="white", edgecolor=color, linewidth=0.6, hatch="////", zorder=3)
        bold = mode in ("text_only", "plain", "cross_attention")
        b.text(
            accuracy + 2.65,
            y - offset,
            f"{accuracy:.2f}%",
            fontsize=7.3,
            fontweight="bold" if bold else "normal",
            color=color,
            ha="left",
            va="center",
            zorder=5,
            bbox={
                "boxstyle": "square,pad=0.08",
                "facecolor": PALETTE["highlight_band"] if mode == "cross_attention" else "white",
                "edgecolor": "none",
            },
        )
        b.text(
            changed + 2.55,
            y + offset,
            f"{changed:.2f}%",
            fontsize=7.35,
            fontweight="bold" if mode in ("plain", "cross_attention") else "normal",
            color=PALETTE["muted"],
            ha="left",
            va="center",
            zorder=5,
        )
    b.set(
        yticks=range(len(entries)),
        yticklabels=[name for _mode, name, *_rest in entries],
        xlabel="ARC-Easy answers (%)",
        xlim=(0.0, 118.0),
        ylim=(-0.95, 4.62),
        xticks=[0, 25, 50, 75, 100],
    )
    panel_title(b, "(b) ARC-Easy text retention", "17 subjects · 570 questions", pad=4.0)
    b.invert_yaxis()
    grid(b, "x")
    fig.legend(
        handles=[
            Patch(facecolor=TINTS["cross_attention"], edgecolor=COLORS["cross_attention"], linewidth=0.55, label="Accuracy"),
            Patch(facecolor="white", edgecolor=COLORS["cross_attention"], linewidth=0.6, hatch="////", label="Answers changed"),
            Line2D([0], [0], color=COLORS["text_only"], linestyle=(0, (4, 2.6)), linewidth=0.85, label="Text-only baseline"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.985, 0.967),
        ncols=3,
        frameon=False,
        handlelength=1.3,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    save(fig, directory, "fig4_temporal_qa_and_arc")


# ---------------------------------------------------------------------------
# Fig. 5  Test-window case studies
# ---------------------------------------------------------------------------
def cases_figure(cases, directory):
    style(7.6)
    t = np.arange(128) / 50.0

    correct = cases["activity_p8"]["correct_case"]
    error = cases["activity_p8"]["error_case"]
    temporal = cases["temporal_qa_poster_case"]

    panels = [
        (
            correct,
            "(a) Correct: Downstairs",
            f"test:755 · S9 · $\\hat{{P}}={correct['probabilities'][correct['pred_activity']]:.3f}$",
            False,
        ),
        (
            error,
            "(b) Upstairs $\\rightarrow$ Walking",
            f"test:878 · S9 · $\\hat{{P}}={error['probabilities'][error['pred_activity']]:.3f}$",
            False,
        ),
        (
            temporal,
            "(c) Temporal QA window",
            "test:520 · S4 · Sitting",
            True,
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.29))
    fig.subplots_adjust(left=0.105, right=0.974, bottom=0.235, top=0.67, wspace=0.31)

    for ax, (case, title, note, is_tqa) in zip(axes, panels, strict=True):
        signal = np.asarray(case["signal_128x3"], dtype=float)
        assert signal.shape == (128, 3)
        low, high = float(signal.min()), float(signal.max())
        span = max(high - low, 0.25)
        if is_tqa:
            ax.axvspan(0.0, 1.28, color=PALETTE["apricot_fill"], linewidth=0, zorder=0)
            ax.axvspan(1.28, 2.56, color=PALETTE["frozen_fill"], linewidth=0, zorder=0)
            ax.axvline(1.28, color=PALETTE["muted"], linestyle=(0, (4, 2.6)), linewidth=0.75, zorder=2)
            ax.set_ylim(low - 0.10 * span, high + 0.92 * span)
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.text(
                0.24,
                0.925,
                "First half",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=7.3,
                fontweight="bold",
                color=PALETTE["apricot_ink"],
            )
            ax.text(
                0.24,
                0.744,
                f"{case['first_half_var_sum']:.5f} g$^2$",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=7.35,
                color=PALETTE["muted"],
            )
            ax.text(
                0.76,
                0.925,
                "Second half",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=7.3,
                fontweight="bold",
                color=COLORS["cross_attention"],
            )
            ax.text(
                0.76,
                0.744,
                f"{case['second_half_var_sum']:.5f} g$^2$",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=7.35,
                color=PALETTE["muted"],
            )
        else:
            ax.set_ylim(low - 0.10 * span, high + 0.14 * span)

        for idx, (color, label) in enumerate(zip(AXIS_COLORS, ("x-axis", "y-axis", "z-axis"), strict=True)):
            ax.plot(t, signal[:, idx], color=color, linewidth=0.78, label=label, zorder=3)

        ax.set(
            xlabel="Time (s)",
            xticks=[0, 1.28, 2.56] if is_tqa else [0, 1, 2],
            xticklabels=["0", "1.28", "2.56"] if is_tqa else ["0", "1", "2"],
            xlim=(0, 2.56),
        )
        panel_title(ax, title, note)
        grid(ax)

    axes[0].set_ylabel("Acceleration (g)")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.991),
        ncols=3,
        frameon=False,
        handlelength=1.5,
        columnspacing=1.3,
        handletextpad=0.4,
    )
    save(fig, directory, "fig5_case_studies")


def build_report():
    rows, data = load_sources()
    directory = ROOT / "report/figures"
    data_efficiency(rows, directory)
    main_ablation(rows, directory)
    confusion_subjects(data["activity_summary"], directory)
    temporal_arc(rows, data["temporal_qa_summary"], data["arc_easy_summary"], directory)
    cases_figure(data["case_studies"], directory)
