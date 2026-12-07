import csv
import json
from io import BytesIO
from itertools import combinations
from pathlib import Path
from shutil import copyfile

import matplotlib
import numpy as np
import segno
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text

from draw_poster_figures import COLORS, GRID, INK, MUTED, POSTER_GOLD, architecture, motivation, tint
from har.data import ACTIVITY_NAMES, load_test_data, load_training_data


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "runs/poster-course-template/assets"
SOURCES = ROOT / "poster/assets"
DPI = 400
SIZES = [4, 8, 12, 17]
FILLS = {mode: tint(color, 0.37) for mode, color in COLORS.items()}
FILLS["binary"] = POSTER_GOLD
LABELS = {"numeric_text": "Numerical text", "plain": "Soft prompt", "qa": "+ Temporal QA", "binary": "+ Binary", "cross_attention": "Cross-attention"}
MARKERS = {"numeric_text": "D", "plain": "o", "qa": "^", "binary": "P", "cross_attention": "s"}
QR_LINKS = {
    "image3.png": "https://jackknifer.github.io/imu-llm-adapters/",
    "image5.png": "https://github.com/Jackknifer/imu-llm-adapters",
}


def select(rows, mode, patch="16", subjects=17):
    selected = sorted(
        [row for row in rows if row["mode"] == mode and row["patch_size"] == patch and int(row["train_subjects"]) == subjects],
        key=lambda row: int(row["seed"]),
    )
    if [int(row["seed"]) for row in selected] != [42, 43]:
        raise ValueError(f"正式结果缺少对应的两个种子：{mode}, p={patch}, n={subjects}")
    return selected


def average(rows, mode, field, patch="16", subjects=17):
    return float(np.mean([float(row[field]) for row in select(rows, mode, patch, subjects)]))


def save_figure(fig, name):
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    renderer = fig.canvas.get_renderer()
    labels = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        bounds = text.get_window_extent(renderer)
        if bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > width or bounds.y1 > height:
            raise ValueError(f"图表文字超出图片边界：{name}, {text.get_text()!r}, {bounds}")
        labels.append((text.get_text(), bounds))
    for (label, first), (other, second) in combinations(labels, 2):
        overlap_x = min(first.x1, second.x1) - max(first.x0, second.x0)
        overlap_y = min(first.y1, second.y1) - max(first.y0, second.y0)
        if overlap_x > 0.25 and overlap_y > 0.25:
            raise ValueError(f"图表文字重叠：{name}, {label!r}, {other!r}")
    fig.savefig(OUTPUT / f"{name}.pdf", facecolor="white")
    figure_width, figure_height = fig.get_size_inches()
    raster_height = round(figure_height * DPI)
    raster_width = round(raster_height * figure_width / figure_height)
    # PNG 使用最接近模板比例的整数像素尺寸。
    fig.set_size_inches(np.nextafter(np.array([raster_width, raster_height]) / DPI, np.inf))
    fig.savefig(OUTPUT / f"{name}.png", dpi=DPI, facecolor="white")
    plt.close(fig)


def make_qr_codes():
    size, border = 1000, 4
    for name, link in QR_LINKS.items():
        symbol = segno.make_qr(link, error="Q", boost_error=False)
        modules, _ = symbol.symbol_size(border=border)
        with BytesIO() as stream:
            symbol.save(stream, kind="png", scale=size // modules, border=border, dark=INK, light="white")
            stream.seek(0)
            with Image.open(stream) as image:
                canvas = Image.new("RGB", (size, size), "white")
                margin = (size - image.width) // 2
                canvas.paste(image.convert("RGB"), (margin, margin))
                canvas.save(OUTPUT / name, dpi=(DPI, DPI))


def make_motivation():
    training = load_training_data()
    walking = ACTIVITY_NAMES.index("WALKING")
    train_subject = training.train_subject_order[0]
    validation_subject = int(np.unique(training.validation.subject_ids)[0])
    assert train_subject != validation_subject
    pair = []
    walking_signals = []
    for split, windows, subject in [("train", training.train, train_subject), ("validation", training.validation, validation_subject)]:
        index = int(np.flatnonzero((windows.labels == walking) & (windows.subject_ids == subject))[0])
        pair.append({"split": split, "subject_id": subject, "window_id": str(windows.window_ids[index])})
        walking_signals.append(windows.signals[index])
    assert [(record["window_id"], record["subject_id"]) for record in pair] == [("train:7067", 30), ("train:79", 1)]

    signals = training.train.signals.astype(np.float64)
    variances = signals.reshape(len(signals), 2, 64, 3).var(axis=2).sum(axis=2)
    contrast = np.abs(variances[:, 0] - variances[:, 1])
    window = int(np.argmax(contrast))
    assert contrast[window] > 0
    original = signals[window]
    reversed_signal = original[::-1]
    reversed_variances = reversed_signal.reshape(2, 64, 3).var(axis=1).sum(axis=1)
    np.testing.assert_array_equal(np.sort(original, axis=0), np.sort(reversed_signal, axis=0))
    np.testing.assert_allclose(variances[window][::-1], reversed_variances, rtol=1e-12)
    original_label = "A" if variances[window, 0] > variances[window, 1] else "B"
    reversed_label = "A" if reversed_variances[0] > reversed_variances[1] else "B"
    assert (original_label, reversed_label) == ("B", "A")
    assert (original_label == "A") == (training.train.more_variable_half[window] == 0)
    assert [f"{value:.5f}" for value in variances[window]] == ["0.19174", "0.35502"]

    temporal_window = {
        "window_id": str(training.train.window_ids[window]),
        "subject_id": int(training.train.subject_ids[window]),
        "activity": ACTIVITY_NAMES[int(training.train.labels[window])],
        "split": "train",
        "selection": "Training window with the largest absolute half-variance difference, used as an illustrative example.",
        "half_variances": variances[window].tolist(),
        "reversed_half_variances": reversed_variances.tolist(),
        "original_label": original_label,
        "reversed_label": reversed_label,
    }
    assert (temporal_window["window_id"], temporal_window["subject_id"], temporal_window["activity"]) == (
        "train:951", 5, "WALKING_DOWNSTAIRS",
    )
    fig = motivation(walking_signals, pair, original, reversed_signal, (variances[window], reversed_variances),
                     (original_label, reversed_label), temporal_window)
    save_figure(fig, "motivation")
    return {
        "across_subjects": pair,
        "selection": "First walking window for the first training subject in the fixed order and first validation subject by ID.",
        "temporal_window": temporal_window,
    }


def make_activity(rows):
    fig = plt.figure(figsize=(6854917 / 914400, 2255590 / 914400))
    ax = fig.add_axes((0.068, 0.288, 0.456, 0.531))
    patches_ax = fig.add_axes((0.625, 0.288, 0.360, 0.531))
    for mode in ("numeric_text", "plain", "qa", "binary", "cross_attention"):
        patch = "" if mode == "numeric_text" else "16"
        sizes = [4, 17] if mode == "binary" else SIZES
        pairs = np.asarray([[float(row["test_macro_f1"]) for row in select(rows, mode, patch, count)] for count in sizes])
        lows, highs = pairs.min(axis=1), pairs.max(axis=1)
        if mode != "binary":
            ax.fill_between(sizes, lows, highs, color=COLORS[mode], alpha=0.11, lw=0)
        else:
            ax.vlines(sizes, lows, highs, color=COLORS[mode], lw=0.95, alpha=0.55)
        ax.plot(sizes, pairs.mean(axis=1), marker=MARKERS[mode], markersize=4.9, color=COLORS[mode],
                markeredgewidth=0.48, markeredgecolor="white", linewidth=1.55,
                linestyle="none" if mode == "binary" else "-", label=LABELS[mode], zorder=3)
    ax.set_title("(a) Data efficiency", loc="left", fontsize=12.0, weight="bold", pad=5)
    ax.text(1, 1.05, "$p=16$ for adapters", transform=ax.transAxes, ha="right", color=MUTED, fontsize=9.3)
    ax.set(xlim=(3.35, 17.65), ylim=(0.35, 0.86), xticks=SIZES, yticks=[0.4, 0.6, 0.8],
           xlabel="Training subjects", ylabel="Activity macro-F1")

    for mode, offsets in (("plain", ((6, -10), (9, 9))), ("cross_attention", ((6, 10), (9, -10)))):
        pairs = np.asarray([[float(row["test_macro_f1"]) for row in select(rows, mode, patch)] for patch in ("16", "8")])
        values = pairs.mean(axis=1)
        patches_ax.vlines([0, 1], pairs.min(axis=1), pairs.max(axis=1), color=COLORS[mode], alpha=0.48, lw=1.0)
        patches_ax.plot([0, 1], values, marker=MARKERS[mode], color=COLORS[mode], lw=1.65, ms=5.5,
                        mew=0.55, mec="white", zorder=3)
        for x, (value, offset) in enumerate(zip(values, offsets, strict=True)):
            patches_ax.annotate(f"{value:.4f}", (x, value), xytext=offset, textcoords="offset points",
                                fontsize=9.5, color=COLORS[mode], va="center", weight="bold" if x else "normal")
    patches_ax.set_title("(b) Patch length", loc="left", fontsize=12.0, weight="bold", pad=5)
    patches_ax.text(1, 1.05, "17 training subjects", transform=patches_ax.transAxes, ha="right", color=MUTED, fontsize=9.3)
    patches_ax.set(xlim=(-0.29, 1.43), ylim=(0.54, 0.88), xticks=[0, 1], xticklabels=["16", "8"],
                   yticks=[0.6, 0.7, 0.8], xlabel="Patch length (samples)")
    for axis in (ax, patches_ax):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=GRID, ls=(0, (4, 3)), lw=0.68)
        axis.tick_params(labelsize=9.5, pad=2)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.515, 0.009),
               ncols=5, frameon=False, fontsize=9.3, borderaxespad=0.15,
               columnspacing=1.18, handlelength=1.6, handletextpad=0.45)
    save_figure(fig, "activity-results")


def make_retention(rows, arc):
    fig = plt.figure(figsize=(7014380 / 914400, 1501572 / 914400))
    accuracy = fig.add_axes((0.172, 0.167, 0.392, 0.685))
    changes = fig.add_axes((0.616, 0.167, 0.368, 0.685), sharey=accuracy)
    rows_to_show = [("text_only", "Text-only LLM", 100 * arc["text_only"]["accuracy"], None)]
    for mode, patch in (("numeric_text", ""), ("plain", "16"), ("qa", "16"), ("binary", "16"),
                        ("cross_attention", "16"), ("plain", "8"), ("cross_attention", "8")):
        name = LABELS[mode] + (f" (p={patch})" if patch else "")
        rows_to_show.append((mode, name, 100 * average(rows, mode, "arc_accuracy", patch),
                             100 * average(rows, mode, "arc_change_rate", patch)))
    accuracy.axvline(rows_to_show[0][2], color=MUTED, ls=(0, (3, 3)), lw=0.7, zorder=1)
    label_box = {"facecolor": "white", "edgecolor": "none", "pad": 0.35}
    for y, (mode, _, score, changed) in enumerate(rows_to_show):
        accuracy.barh(y, score, height=0.55, color=FILLS[mode], edgecolor=COLORS[mode], lw=0.65, zorder=2)
        accuracy.text(score + 1.3, y, f"{score:.2f}", va="center", fontsize=8.8, color=COLORS[mode], bbox=label_box)
        if changed is None:
            changes.text(1.25, y, "—", va="center", fontsize=8.6, color=MUTED)
        else:
            changes.barh(y, changed, height=0.55, color="white", edgecolor=COLORS[mode], lw=0.65, hatch="///", zorder=2)
            changes.text(changed + 1.25, y, f"{changed:.2f}", va="center", fontsize=8.8, color=COLORS[mode], bbox=label_box)
    accuracy.set(xlim=(0, 109), ylim=(7.56, -0.56), xticks=[0, 25, 50, 75, 100])
    accuracy.set_yticks(range(len(rows_to_show)), [name for _, name, _, _ in rows_to_show], fontsize=9)
    changes.set(xlim=(0, 68), xticks=[0, 15, 30, 45, 60])
    changes.tick_params(axis="y", left=False, labelleft=False)
    for axis, title in ((accuracy, "ARC-Easy accuracy (%)"), (changes, "Answers changed vs. text only (%)")):
        axis.set_title(title, fontsize=10.6, loc="left", weight="bold", pad=3.6)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color=GRID, ls=(0, (4, 3)), lw=0.65)
        axis.tick_params(axis="x", labelsize=8.6, pad=1.9, length=2.2)
    save_figure(fig, "text-results")


def make_methodology(rows):
    cases = json.loads((ROOT / "runs/eval/case_studies.json").read_text(encoding="utf-8"))
    window = cases["activity_p8"]["correct_case"]
    assert window["window_id"] == "test:755"
    test = load_test_data()
    index, = np.flatnonzero(test.window_ids == window["window_id"])
    assert test.subject_ids[index] == window["subject_id"]
    assert ACTIVITY_NAMES[test.labels[index]] == window["true_activity"]
    np.testing.assert_allclose(test.signals[index], window["signal_128x3"], rtol=0, atol=3e-7)
    parameters = {}
    for mode, patch in (("numeric_text", ""), ("plain", "16"), ("cross_attention", "16")):
        count, = {int(row["trainable_parameters"]) for row in select(rows, mode, patch)}
        parameters[mode] = count
    assert parameters == {"numeric_text": 9222, "plain": 110086, "cross_attention": 112646}
    save_figure(architecture(window, parameters, ROOT / "report/architecture/sensor_waist_icon.png"), "methodology")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.linewidth": 0.65,
                         "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "mathtext.fontset": "stix", "pdf.fonttype": 42})
    with (ROOT / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 40:
        raise ValueError(f"正式运行数量应为 40，读取到 {len(rows)}")
    arc = json.loads((ROOT / "runs/eval/arc_easy_summary.json").read_text())
    temporal = json.loads((ROOT / "runs/eval/temporal_qa_summary.json").read_text())
    activity = json.loads((ROOT / "runs/eval/activity_summary.json").read_text())
    for row in rows:
        reference = activity["runs"][row["run_id"]]
        arc_reference = arc["numeric_text"] if row["mode"] == "numeric_text" else arc["runs"][row["run_id"]]
        for field, expected in [("test_macro_f1", reference["macro_f1"]), ("arc_accuracy", arc_reference["accuracy"]), ("arc_change_rate", arc_reference["change_rate"])]:
            if not np.isclose(float(row[field]), expected, atol=0.00000051, rtol=0):
                raise ValueError(f"正式结果表与评分记录不一致：{row['run_id']}, {field}")
    metrics = {
        "formal_runs": len(rows),
        "test_windows": temporal["total_test_windows"],
        "arc_questions": arc["count"],
        "text_only_arc": arc["text_only"]["accuracy"],
        "numeric_f1": average(rows, "numeric_text", "test_macro_f1", ""),
        "soft_p16_f1": average(rows, "plain", "test_macro_f1", "16"),
        "soft_p8_f1": average(rows, "plain", "test_macro_f1", "8"),
        "soft_p8_arc": average(rows, "plain", "arc_accuracy", "8"),
        "cross_p8_f1": average(rows, "cross_attention", "test_macro_f1", "8"),
        "cross_p8_arc": average(rows, "cross_attention", "arc_accuracy", "8"),
        "cross_p16_f1": average(rows, "cross_attention", "test_macro_f1"),
        "binary_f1_gain": average(rows, "binary", "test_macro_f1") - average(rows, "plain", "test_macro_f1"),
        "qa_min": min(run["all4_rate"] for run in temporal["runs"].values()),
        "qa_max": max(run["all4_rate"] for run in temporal["runs"].values()),
        "run_ids": [row["run_id"] for row in rows],
        "motivation": make_motivation(),
    }
    make_activity(rows)
    make_retention(rows, arc)
    make_methodology(rows)
    make_qr_codes()
    SOURCES.mkdir(parents=True, exist_ok=True)
    for name in ("motivation.png", "motivation.pdf", "methodology.png", "activity-results.png", "text-results.png", *QR_LINKS):
        copyfile(OUTPUT / name, SOURCES / name)
    copyfile(OUTPUT / "methodology.pdf", SOURCES / "architecture.pdf")
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in metrics.items() if key not in ["run_ids", "motivation"]}, indent=2))


if __name__ == "__main__":
    main()
