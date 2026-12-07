from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from har.data import ACTIVITY_NAMES, DATA_DIR


PROJECT_ROOT = DATA_DIR.parent
EVAL_DIR = PROJECT_ROOT / "runs" / "eval"
RESULTS_CSV_PATH = PROJECT_ROOT / "results.csv"

SHORT_ACTIVITY = ("Walk", "Up", "Down", "Sit", "Stand", "Lay")
WINDOW_COUNTS = {4: 1376, 8: 2762, 12: 4194, 17: 5891}
COLORS = {
    "numeric_text": "#7F7F7F",
    "plain": "#0072B2",
    "qa": "#E69F00",
    "binary": "#CC79A7",
    "cross_attention": "#009E73",
    "text_only": "#333333",
}


def _configure_style(*, report: bool = False) -> None:
    plt.rcParams.update({
        "font.size": 8.5 if report else 10,
        "axes.titlesize": 9 if report else 11,
        "axes.labelsize": 8.5 if report else 10,
        "xtick.labelsize": 8 if report else 9,
        "ytick.labelsize": 8 if report else 9,
        "legend.fontsize": 8 if report else 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    if report:
        plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})


def _check_report_layout(fig: plt.Figure) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        groups = [ax.get_xticklabels(), ax.get_yticklabels(), ax.texts]
        for group in groups:
            labels = [label for label in group if label.get_visible() and label.get_text() and label.get_rotation() == 0]
            for index, left in enumerate(labels):
                left_box = left.get_window_extent(renderer)
                for right in labels[index + 1:]:
                    right_box = right.get_window_extent(renderer)
                    width = min(left_box.x1, right_box.x1) - max(left_box.x0, right_box.x0)
                    height = min(left_box.y1, right_box.y1) - max(left_box.y0, right_box.y0)
                    if width > 1 and height > 1:
                        raise ValueError(f"图表文字重叠：{left.get_text()} / {right.get_text()}")


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, *, report: bool = False) -> None:
    if report:
        _check_report_layout(fig)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not report:
        fig.savefig(out_dir / f"{stem}.png")
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def _load_results_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _by_group(rows: list[dict], mode: str, patch_size: str, subjects: int) -> list[float]:
    vals = []
    for r in rows:
        if r["mode"] == mode and r["patch_size"] == patch_size and int(r["train_subjects"]) == subjects:
            vals.append(float(r["test_macro_f1"]))
    return vals


def plot_data_efficiency(rows: list[dict], out_dir: Path, *, report: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 2.65) if report else (6.8, 4.3), layout="constrained" if report else None)
    sizes = [4, 8, 12, 17]
    series = [
        ("cross_attention", "16", "Cross-Attention (p16)", "o", "-"),
        ("plain", "16", "Soft Prompt — Plain (p16)", "s", "-"),
        ("qa", "16", "Soft Prompt — Temporal QA (p16)", "^", "--"),
        ("numeric_text", "", "Numerical Text Baseline", "D", ":"),
    ]
    all_vals: list[float] = []
    report_labels = {"cross_attention": "Cross-attention", "plain": "Soft prompt", "qa": "Soft prompt + QA", "numeric_text": "Numerical text"}
    for mode, ps, label, marker, ls in series:
        if report:
            label = report_labels[mode]
        means = []
        for n in sizes:
            vals = _by_group(rows, mode, ps, n)
            all_vals.extend(vals)
            means.append(float(np.mean(vals)))
            ax.scatter([n] * len(vals), vals, color=COLORS[mode], alpha=0.45, s=26, zorder=3)
        ax.plot(sizes, means, label=label, color=COLORS[mode], marker=marker, linestyle=ls, linewidth=2.0, markersize=6, zorder=4)

    # Binary control at 4 and 17 subjects
    bin_sizes = [4, 17]
    bin_means = []
    for n in bin_sizes:
        vals = _by_group(rows, "binary", "16", n)
        all_vals.extend(vals)
        bin_means.append(float(np.mean(vals)))
        ax.scatter([n] * len(vals), vals, color=COLORS["binary"], alpha=0.55, s=30, zorder=4)
    ax.plot(bin_sizes, bin_means, label="Soft prompt + binary" if report else "Soft Prompt — Binary Control (p16)", color=COLORS["binary"], marker="P", linestyle="-.", linewidth=1.8, markersize=7, zorder=5)

    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{n} subj.\n({WINDOW_COUNTS[n]:,})" for n in sizes])
    ax.set_xlabel("Training Subjects (Windows)")
    ax.set_ylabel("Test Macro-F1" if report else "Official Test Macro-F1 (9 Subjects, 2,947 Windows)")
    ax.set_title("Activity recognition on unseen subjects" if report else "Cross-Subject Activity Recognition vs. Training Data Scale")
    y_min = max(0.0, min(0.35, min(all_vals) - 0.05))
    y_max = min(1.0, max(0.95, max(all_vals) + 0.14))
    ax.set_ylim(y_min, y_max)
    ax.legend(loc="upper left", ncol=3 if report else 2, fontsize=7.8 if report else 8.0, frameon=True, framealpha=0.92)
    _save_fig(fig, out_dir, "fig1_data_efficiency", report=report)


def plot_main_and_patch_ablation(rows: list[dict], out_dir: Path, *, report: bool = False) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.8) if report else (10.5, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0]}, layout="constrained" if report else None)

    # Left: 17-subject p16 comparison
    items = [
        ("numeric_text", "", "Numeric\nText"),
        ("plain", "16", "Soft Prompt\nPlain"),
        ("qa", "16", "Soft Prompt\nTemp. QA"),
        ("binary", "16", "Soft Prompt\nBinary"),
        ("cross_attention", "16", "Cross-\nAttention"),
    ]
    xs = np.arange(len(items))
    left_vals: list[float] = []
    for i, (mode, ps, _) in enumerate(items):
        vals = _by_group(rows, mode, ps, 17)
        left_vals.extend(vals)
        mean = float(np.mean(vals))
        ax1.bar(i, mean, width=0.58, color=COLORS[mode], alpha=0.85, zorder=2)
        ax1.scatter([i - 0.08, i + 0.08][: len(vals)], vals, color="#111111", s=24, zorder=4)
        label_y = max(mean, max(vals)) + 0.018
        ax1.text(i, label_y, f"{mean:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["Text", "Plain", "QA", "Binary", "Cross"] if report else [lbl for _, _, lbl in items])
    ax1.set_ylabel("Test Macro-F1" if report else "Official Test Macro-F1")
    ax1.set_title("(a) Main comparison, p16" if report else "17-Subject Main Comparison (16-Sample Patches)")

    # Right: Patch size ablation (17 subjects, p16 vs p8)
    methods = [("plain", "Soft Prompt (Plain)"), ("cross_attention", "Cross-Attention")]
    x = np.arange(len(methods))
    w = 0.34
    right_vals: list[float] = []
    for offset, ps, alpha in ((-w / 2, "16", 0.55), (w / 2, "8", 0.95)):
        for idx, (mode, _) in enumerate(methods):
            vals = _by_group(rows, mode, ps, 17)
            right_vals.extend(vals)
            m = float(np.mean(vals))
            ax2.bar(idx + offset, m, width=w, color=COLORS[mode], alpha=alpha, edgecolor="#222222", linewidth=0.6)
            ax2.scatter([idx + offset - 0.04, idx + offset + 0.04][: len(vals)], vals, color="#111111", s=22, zorder=4)
            label_y = max(m, max(vals)) + 0.018
            ax2.text(idx + offset, label_y, f"{m:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Soft\nprompt", "Cross-\nattention"] if report else [lbl for _, lbl in methods])
    ax2.set_title("(b) Patch-length ablation" if report else "Patch-Length Ablation (17 Subjects, Same Params)")
    both_vals = left_vals + right_vals
    shared_ymin = max(0.0, min(0.35, min(both_vals) - 0.05))
    shared_ymax = min(1.04, max(0.92, max(both_vals) + 0.08))
    ax1.set_ylim(shared_ymin, shared_ymax)
    ax2.set_ylim(shared_ymin, shared_ymax)
    patch_handles = [
        Patch(facecolor="#666666", alpha=0.55, edgecolor="#222222", linewidth=0.6, label="p16: 8 tokens" if report else "Patch = 16 (8 tokens)"),
        Patch(facecolor="#666666", alpha=0.95, edgecolor="#222222", linewidth=0.6, label="p8: 16 tokens" if report else "Patch = 8 (16 tokens)"),
    ]
    ax2.legend(handles=patch_handles, loc="lower right", frameon=True, framealpha=0.92)

    if not report:
        fig.tight_layout()
    _save_fig(fig, out_dir, "fig2_main_and_patch_ablation", report=report)


def plot_confusion_and_subjects(activity_summary: dict, out_dir: Path, *, report: bool = False) -> None:
    # Choose best 17-subject run by test macro F1
    runs = activity_summary["runs"]
    runs_17 = {rid: r for rid, r in runs.items() if "-17-" in rid} or runs
    best_id = max(runs_17, key=lambda rid: runs_17[rid]["macro_f1"])
    best = runs_17[best_id]
    cm = np.array(best["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

    fig, (ax1, ax2) = plt.subplots(2 if report else 1, 1 if report else 2, figsize=(5.5, 5.2) if report else (10.8, 4.4), gridspec_kw={"height_ratios": [1.25, 1.0]} if report else {"width_ratios": [1.05, 1.15]}, layout="constrained" if report else None)
    im = ax1.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(6))
    ax1.set_yticks(range(6))
    ax1.set_xticklabels(SHORT_ACTIVITY, rotation=0 if report else 25, ha="center" if report else "right")
    ax1.set_yticklabels(SHORT_ACTIVITY)
    ax1.set_xlabel("Predicted Activity")
    ax1.set_ylabel("True Activity")
    ax1.set_title(f"(a) Confusion matrix\nMacro-F1 = {best['macro_f1']:.4f}" if report else f"Confusion Matrix ({best_id.replace('-bfloat16', '')})\nMacro-F1 = {best['macro_f1']:.4f}")
    ax1.grid(False)
    for r in range(6):
        for c in range(6):
            color = "white" if cm_norm[r, c] > 0.5 else "#111111"
            ax1.text(c, r, f"{cm_norm[r, c]*100:.0f}%\n({int(cm[r, c])})", ha="center", va="center", color=color, fontsize=7.5)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Recall" if report else "Row Recall")

    # Per-subject comparison for 17-subject main models under matched p16 setting (mean of s42/s43)
    subjects = [str(s) for s in activity_summary["test_subjects"]]
    xs = np.arange(len(subjects))
    width = 0.25
    compare = [
        ("numeric-text-17", "Numeric Text (17)", COLORS["numeric_text"], -width),
        ("soft-prompt-plain-17-p16", "Soft Prompt p16 (17)", COLORS["plain"], 0.0),
        ("cross-attention-17-p16", "Cross-Attn p16 (17)", COLORS["cross_attention"], width),
    ]
    for prefix, label, color, offset in compare:
        if report:
            label = {"numeric-text-17": "Text", "soft-prompt-plain-17-p16": "Soft prompt", "cross-attention-17-p16": "Cross"}[prefix]
        f1s = []
        for subj in subjects:
            vals = [runs[f"{prefix}-s{s}-bfloat16"]["per_subject"][subj]["macro_f1"] for s in (42, 43)]
            f1s.append(float(np.mean(vals)))
        ax2.bar(xs + offset, f1s, width=width, label=label, color=color, alpha=0.88)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(subjects if report else [f"S{s}" for s in subjects])
    ax2.set_xlabel("Test subject" if report else "Official Test Subject ID")
    ax2.set_ylabel("Macro-F1 (two-seed mean)" if report else "Per-Subject Macro-F1 (2-Seed Mean)")
    ax2.set_title("(b) Subject generalization, p16" if report else "Generalization Across 9 Unseen Test Subjects (Main p16)")
    ax2.set_ylim(0.0, 1.15)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.legend(loc="upper center", ncol=3, fontsize=7.8, frameon=True, framealpha=0.92)

    if not report:
        fig.tight_layout()
    _save_fig(fig, out_dir, "fig3_confusion_and_subjects", report=report)


def plot_temporal_qa_and_arc(tqa_summary: dict, arc_summary: dict, out_dir: Path, *, report: bool = False) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 3.0) if report else (10.6, 4.2), layout="constrained" if report else None)

    # Left: Temporal QA all-4-correct rate
    sizes = [4, 8, 12, 17]
    tqa_runs = tqa_summary["runs"]
    tqa_vals: list[float] = []
    for mode, label, marker in (("plain", "Soft Prompt — Plain (p16)", "s"), ("qa", "Soft Prompt — Temporal QA (p16)", "^")):
        if report:
            label = "Plain soft prompt" if mode == "plain" else "Soft prompt + QA"
        means = []
        for n in sizes:
            vals = [tqa_runs[f"soft-prompt-{mode}-{n}-p16-s{s}-bfloat16"]["all4_rate"] * 100.0 for s in (42, 43)]
            tqa_vals.extend(vals)
            means.append(float(np.mean(vals)))
            ax1.scatter([n] * len(vals), vals, color=COLORS[mode], alpha=0.5, s=28, zorder=3)
        ax1.plot(sizes, means, label=label, color=COLORS[mode], marker=marker, linewidth=2.0, markersize=6, zorder=4)
    ax1.axhline(6.25, color="#888888", linestyle=":", linewidth=1.3, label="Random: 6.25%" if report else "Random Guess (1/16 = 6.25%)")
    ax1.set_xticks(sizes)
    ax1.set_xticklabels([f"{n} subj." for n in sizes])
    ax1.set_xlabel("Training Subjects")
    ax1.set_ylabel("All-four-correct windows (%)" if report else "All-4-Correct Test Windows (%)")
    ax1.set_title("(a) Temporal QA consistency" if report else "Temporal Variability QA Consistency (Forward + Reversed)")
    tqa_top = 10.0 if max(tqa_vals, default=0.0) < 8.0 else min(105.0, max(tqa_vals) * 1.15)
    ax1.set_ylim(-0.3, tqa_top)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Right: ARC-Easy accuracy & answer-change rate (17-subject p16 + text-only)
    arc_runs = arc_summary["runs"]
    conds = [
        ("Text\nOnly", arc_summary["text_only"]["accuracy"] * 100, 0.0, COLORS["text_only"]),
        ("Numeric\nText", arc_summary["numeric_text"]["accuracy"] * 100, arc_summary["numeric_text"]["change_rate"] * 100, COLORS["numeric_text"]),
        ("SP Plain\n(17, p16)", float(np.mean([arc_runs[f"soft-prompt-plain-17-p16-s{s}-bfloat16"]["accuracy"] for s in (42, 43)])) * 100, float(np.mean([arc_runs[f"soft-prompt-plain-17-p16-s{s}-bfloat16"]["change_rate"] for s in (42, 43)])) * 100, COLORS["plain"]),
        ("SP QA\n(17, p16)", float(np.mean([arc_runs[f"soft-prompt-qa-17-p16-s{s}-bfloat16"]["accuracy"] for s in (42, 43)])) * 100, float(np.mean([arc_runs[f"soft-prompt-qa-17-p16-s{s}-bfloat16"]["change_rate"] for s in (42, 43)])) * 100, COLORS["qa"]),
        ("Cross-Attn\n(17, p16)", float(np.mean([arc_runs[f"cross-attention-17-p16-s{s}-bfloat16"]["accuracy"] for s in (42, 43)])) * 100, float(np.mean([arc_runs[f"cross-attention-17-p16-s{s}-bfloat16"]["change_rate"] for s in (42, 43)])) * 100, COLORS["cross_attention"]),
    ]
    xs = np.arange(len(conds))
    w = 0.36
    for i, (_, acc, chg, color) in enumerate(conds):
        acc_x = float(i) if i == 0 else i - w / 2
        ax2.bar(acc_x, acc, width=w, color=color, alpha=0.88, label="ARC-Easy Accuracy (%)" if i == 0 else None)
        label_offset = 6.0 if report and i == 0 else 1.4
        ax2.text(acc_x, acc + label_offset, f"{acc:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        if i > 0:
            ax2.bar(i + w / 2, chg, width=w, color=color, alpha=0.35, hatch="//", edgecolor=color, label="Answer Change vs. Text (%)" if i == 1 else None)
            ax2.text(i + w / 2, chg + 1.4, f"{chg:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["Text\nonly", "Numeric\ntext", "Plain", "QA", "Cross"] if report else [c[0] for c in conds])
    ax2.set_ylabel("Questions (%)" if report else "Percentage of 570 Questions (%)")
    ax2.set_title("(b) ARC-Easy retention" if report else "ARC-Easy Text Retention with Unrelated Sensor Window")
    ax2.set_ylim(0, 114)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    handles, labels = ax2.get_legend_handles_labels()
    ax2.legend(handles, ["Accuracy", "Changed"] if report else labels, loc="upper center", ncol=2, frameon=True, framealpha=0.92)

    if not report:
        fig.tight_layout()
    _save_fig(fig, out_dir, "fig4_temporal_qa_and_arc", report=report)


def plot_case_studies(cases: dict, out_dir: Path, *, report: bool = False) -> None:
    panels = []
    act_block = cases.get("activity_p8") or cases.get("activity_p16")
    if act_block and act_block.get("correct_case"):
        c = act_block["correct_case"]
        panels.append((
            f"(a) Correct: {c['window_id']} (S{c['subject_id']})\nTrue={c['true_activity']}, Pred={c['pred_activity']}",
            np.array(c["signal_128x3"]),
            False,
        ))
    if act_block and act_block.get("error_case"):
        e = act_block["error_case"]
        panels.append((
            f"(b) Error: {e['window_id']} (S{e['subject_id']})\nTrue={e['true_activity']}, Pred={e['pred_activity']}",
            np.array(e["signal_128x3"]),
            False,
        ))
    if "temporal_qa_poster_case" in cases:
        t = cases["temporal_qa_poster_case"]
        panels.append((
            f"(c) Temporal QA: {t['window_id']} ({t['activity']})\nVar1={t['first_half_var_sum']:.4f} vs Var2={t['second_half_var_sum']:.4f} g²",
            np.array(t["signal_128x3"]),
            True,
        ))
    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(5.5, 1.95) if report else (4.2 * len(panels), 3.4), sharey=False, layout="constrained" if report else None)
    if len(panels) == 1:
        axes = [axes]
    t_axis = np.arange(128) / 50.0
    for ax, (title, sig, mark_half) in zip(axes, panels, strict=True):
        ax.plot(t_axis, sig[:, 0], label="acc_x", linewidth=1.2)
        ax.plot(t_axis, sig[:, 1], label="acc_y", linewidth=1.2)
        ax.plot(t_axis, sig[:, 2], label="acc_z", linewidth=1.2)
        if mark_half:
            ax.axvline(64 / 50.0, color="#D55E00", linestyle="--", linewidth=1.4, label="Half split (1.28s)")
        ax.set_title(title.split("\n")[0].replace("Correct: ", "").replace("Error: ", "").replace("Temporal QA: ", "") if report else title, fontsize=8.5 if report else 9.5)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Acceleration (g)")
        if report:
            ax.set_xticks([0, 1, 2])
        else:
            ax.legend(loc="best", fontsize=7.5, frameon=True, framealpha=0.85)
    if report:
        handles, labels = axes[-1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=4, fontsize=8, frameon=False)
    else:
        fig.tight_layout()
    _save_fig(fig, out_dir, "fig5_case_studies", report=report)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 B12 步骤 9 正式图表（PNG + PDF）")
    parser.add_argument("--eval-dir", default=str(EVAL_DIR))
    parser.add_argument("--results-csv", default=str(RESULTS_CSV_PATH))
    args = parser.parse_args()

    _configure_style()
    eval_dir = Path(args.eval_dir)
    fig_dir = eval_dir / "figures"

    rows = _load_results_rows(Path(args.results_csv))
    act_summary = json.loads((eval_dir / "activity_summary.json").read_text(encoding="utf-8"))
    tqa_summary = json.loads((eval_dir / "temporal_qa_summary.json").read_text(encoding="utf-8"))
    arc_summary = json.loads((eval_dir / "arc_easy_summary.json").read_text(encoding="utf-8"))
    cases = json.loads((eval_dir / "case_studies.json").read_text(encoding="utf-8"))

    plot_data_efficiency(rows, fig_dir)
    plot_main_and_patch_ablation(rows, fig_dir)
    plot_confusion_and_subjects(act_summary, fig_dir)
    plot_temporal_qa_and_arc(tqa_summary, arc_summary, fig_dir)
    plot_case_studies(cases, fig_dir)
    print(f"已生成全部 5 组图表（PNG + PDF）至 {fig_dir}")


if __name__ == "__main__":
    main()
