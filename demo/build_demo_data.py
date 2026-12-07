import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from har.data import ACTIVITY_NAMES, DATA_DIR, HALF_LENGTH, load_test_data, load_training_data


ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "runs" / "eval"
OUTPUT = ROOT / "demo" / "data" / "demo_data.json"
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
SIZES = (4, 8, 12, 17)
SEEDS = (42, 43)
CONFIGS = {
    "numeric_text": ("Numerical text", "numeric_text", None),
    "soft_prompt_p16": ("Soft prompt", "plain", 16),
    "soft_prompt_qa_p16": ("Soft prompt + temporal QA", "qa", 16),
    "soft_prompt_binary_p16": ("Soft prompt + binary", "binary", 16),
    "cross_attention_p16": ("Cross-attention", "cross_attention", 16),
    "soft_prompt_p8": ("Soft prompt", "plain", 8),
    "cross_attention_p8": ("Cross-attention", "cross_attention", 8),
}
SIGNAL_CONFIGS = ("numeric_text", "soft_prompt_p16", "soft_prompt_p8",
                  "cross_attention_p16", "cross_attention_p8")
ARC_MODELS = ("text_only", "soft_prompt_p8", "cross_attention_p8")
CONDITIONS = {"fg": "forward_greater", "fl": "forward_lower",
              "rg": "reversed_greater", "rl": "reversed_lower"}
ARC_CASE_IDS = (
    "ACTAAP_2007_7_19", "CSZ20680", "LEAP_2009_8_10431", "ACTAAP_2012_7_16",
    "AKDE&ED_2012_8_18", "CSZ_2008_5_CSZ50776", "AKDE&ED_2012_8_31",
    "AKDE&ED_2012_8_43", "ACTAAP_2011_5_2", "AIMS_2008_4_17",
    "Mercury_7007665", "MCAS_2000_8_30",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def softmax(scores):
    values = np.asarray(scores, dtype=np.float64)
    exp_scores = np.exp(values - values.max())
    return (exp_scores / exp_scores.sum()).tolist()


def read_runs(activity, arc):
    configs = {(mode, patch): key for key, (_, mode, patch) in CONFIGS.items()}
    with (ROOT / "results.csv").open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    assert len(records) == len(activity["runs"]) == len(arc["runs"]) == 40
    assert {r["run_id"] for r in records} == set(activity["runs"]) == set(arc["runs"])
    runs = []
    for row in records:
        run_id = row["run_id"]
        act = activity["runs"][run_id]
        science = arc["runs"][run_id]
        patch = int(row["patch_size"]) if row["patch_size"] else None
        for name, exact in (("test_macro_f1", act["macro_f1"]), ("test_accuracy", act["accuracy"]),
                            ("arc_accuracy", science["accuracy"]), ("arc_change_rate", science["change_rate"])):
            assert abs(float(row[name]) - exact) <= 0.00000051, (run_id, name)
        runs.append({
            "run_id": run_id, "configuration": configs[row["mode"], patch],
            "method": row["method"], "mode": row["mode"], "patch_size": patch,
            **{k: int(row[k]) for k in ("train_subjects", "train_windows", "test_windows", "seed",
                                        "trainable_parameters", "best_epoch", "arc_total", "arc_correct", "arc_changed")},
            **{k: float(row[k]) for k in ("test_macro_f1", "test_accuracy", "arc_accuracy", "arc_change_rate")},
            "peak_memory_gib": float(row["peak_cuda_gib"]) if row["peak_cuda_gib"] else None,
            "train_throughput": float(row["mean_train_windows_per_sec"]) if row["mean_train_windows_per_sec"] else None,
        })
    return runs


def feature_extraction(test, cache_name):
    tokens, seconds, peak = 0, 0.0, 0
    for split in ("train", "validation", "test"):
        if split == "test":
            path = DATA_DIR / "cache" / cache_name
        else:
            path, = (DATA_DIR / "cache").glob(f"numeric-text-{split}-*.pt")
        cache = torch.load(path, map_location="cpu", weights_only=True)
        counts = cache["token_counts"].tolist()
        tokens += sum(counts)
        seconds += cache["seconds"]
        peak = max(peak, cache["peak_cuda_bytes"])
        if split == "test":
            assert cache["window_ids"] == test.window_ids.tolist()
            test_counts = counts
    return {"tokens_per_second": tokens / seconds, "peak_memory_gib": peak / 1024**3}, test_counts


def configurations(runs, activity, arc):
    result = {}
    for key, (name, mode, patch) in CONFIGS.items():
        group = sorted((r for r in runs if r["configuration"] == key and r["train_subjects"] == 17),
                       key=lambda r: r["seed"])
        assert [r["seed"] for r in group] == list(SEEDS)
        first, second = group
        ids = [r["run_id"] for r in group]
        f1 = [activity["runs"][i]["macro_f1"] for i in ids]
        result[key] = {
            "name": name, "mode": mode, "patch_size": patch, "run_ids": ids,
            "trainable_parameters": first["trainable_parameters"],
            "seed_f1": f1, "test_macro_f1": mean(f1),
            "test_accuracy": mean(activity["runs"][i]["accuracy"] for i in ids),
            "arc_accuracy": mean(arc["runs"][i]["accuracy"] for i in ids),
            "arc_change_rate": mean(arc["runs"][i]["change_rate"] for i in ids),
            "peak_memory_gib": max(first["peak_memory_gib"], second["peak_memory_gib"]) if patch else None,
            "train_throughput": mean(r["train_throughput"] for r in group) if patch else None,
        }
    return result


def window_data(windows, i):
    return {
        "window_id": str(windows.window_ids[i]), "subject_id": int(windows.subject_ids[i]),
        "true_label": ACTIVITY_NAMES[windows.labels[i]],
        "acceleration": np.round(windows.signals[i].astype(np.float64), 3).tolist(),
    }


def signal_samples(test, configs, cases, token_counts):
    p8, p16 = cases["activity_p8"], cases["activity_p16"]
    examples = [
        (p8["correct_case"]["window_id"], "Five correct", "All five configurations identify walking downstairs."),
        (p8["error_case"]["window_id"], "Stair error", "Cross-attention predicts level walking at both patch sizes."),
        (p16["error_case"]["window_id"], "Posture confusion", "Both cross-attention runs predict standing for this seated subject."),
        ("test:2020", "Patch effect", "Cross-attention changes from walking at p=16 to the correct downstairs label at p=8."),
        ("test:2319", "Interface split", "Cross-attention identifies walking. Numerical text and plain soft prompt predict upstairs."),
        (cases["temporal_qa_poster_case"]["window_id"], "Reversal case", "The temporal QA lab uses this seated window. Shorter patches also correct the cross-attention activity prediction."),
        ("test:1222", "Standing", "All five activity classifiers identify the standing posture."),
        ("test:2859", "Lying down", "All five configurations identify the lying posture."),
        (p16["correct_case"]["window_id"], "Climbing stairs", "All five configurations recognize the ascent."),
        ("test:994", "Level walking", "All five configurations agree on level walking for subject 10."),
        ("test:2360", "Both improve", "Both adapters change from walking to the correct downstairs label at p=8."),
        ("test:1645", "Interface split", "Only cross-attention at p=8 identifies the descent among these five runs."),
    ]
    assert len({entry[0] for entry in examples}) == len(examples) == 12
    positions = {wid: i for i, wid in enumerate(test.window_ids)}
    samples = []
    for wid, tag, note in examples:
        i = positions[wid]
        samples.append({**window_data(test, i), "story_tag": tag, "story_note": note,
                        "numeric_token_count": token_counts[i], "probabilities": {}})
    for key in SIGNAL_CONFIGS:
        with np.load(EVAL / "activity_predictions" / (configs[key]["run_ids"][0] + ".npz")) as pred:
            np.testing.assert_array_equal(pred["window_ids"], test.window_ids)
            np.testing.assert_array_equal(pred["true_labels"], test.labels)
            np.testing.assert_array_equal(pred["subject_ids"], test.subject_ids)
            logits = pred["logits"]
            np.testing.assert_array_equal(logits.argmax(axis=1), pred["pred_labels"])
            for sample in samples:
                sample["probabilities"][key] = softmax(logits[positions[sample["window_id"]]])
    assert {s["true_label"] for s in samples} == set(ACTIVITY_NAMES)
    return samples


def arc_cases(configs, training, arc):
    questions = read_json(DATA_DIR / "raw" / "arc-easy-validation.json")
    pairs = read_json(EVAL / "arc_easy_pairing.json")
    predictions = read_json(EVAL / "arc_easy_predictions.json")
    for source in (questions, pairs, predictions, arc):
        assert source["revision"] == ARC_REVISION and source["count"] == 570
    texts = {q["id"]: q for q in questions["questions"]}
    pairing = {p["question_id"]: p for p in pairs["pairs"]}
    run_ids = {key: configs[key]["run_ids"][0] for key in ARC_MODELS if key != "text_only"}
    run_ids["text_only"] = "text_only"
    models = {key: {p["id"]: p for p in predictions["predictions"][run_id]}
              for key, run_id in run_ids.items()}
    assert len(texts) == len(pairing) == len(set(pairing)) == 570
    pool = training.training_subset(4)
    cases = []
    for qid in ARC_CASE_IDS:
        question, pair = texts[qid], pairing[qid]
        window = window_data(pool, pair["pool_index"])
        letters = question["display_labels"]
        assert window["window_id"] == pair["window_id"]
        assert len(letters) == len(question["choice_texts"]) == pair["num_choices"]
        assert question["gold_letter"] == pair["gold_letter"]
        scores = {}
        for key in ARC_MODELS:
            p = models[key][qid]
            assert p["gold_letter"] == pair["gold_letter"] and len(p["valid_scores"]) == len(letters)
            assert p["pred_letter"] == letters[np.argmax(p["valid_scores"])]
            scores[key] = {**{k: p[k] for k in ("pred_letter", "correct", "valid_scores")},
                           "probabilities": softmax(p["valid_scores"])}
        flipped = scores["text_only"]["correct"] and not scores["soft_prompt_p8"]["correct"]
        cases.append({
            "question_id": qid, "question": question["question"], "letters": letters,
            "choices": question["choice_texts"], "gold_letter": pair["gold_letter"],
            "paired_window": window, "models": scores, "soft_flipped_wrong": flipped,
        })
    assert len(cases) == 12 and sum(case["soft_flipped_wrong"] for case in cases) == 8
    baseline = {"configuration": "text_only", "accuracy": arc["text_only"]["accuracy"], "change_rate": 0.0}
    summary = [baseline] + [{"configuration": key, "accuracy": rec["arc_accuracy"], "change_rate": rec["arc_change_rate"]}
                            for key, rec in configs.items()]
    return {
        "summary": summary, "cases": cases, "case_run_ids": run_ids, "pairing_seed": pairs["pairing_seed"],
        "dataset": "allenai/ai2_arc", "config": "ARC-Easy", "split": "validation", "revision": ARC_REVISION,
        "text_source": "data/raw/arc-easy-validation.json",
        "upstream_file": f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{ARC_REVISION}/ARC-Easy/validation-00000-of-00001.parquet",
    }


def scaling(runs, activity):
    curves = {}
    for key, (_, _, patch) in CONFIGS.items():
        if patch == 8:
            continue
        points = []
        for size in SIZES:
            group = sorted((r for r in runs if r["configuration"] == key and r["train_subjects"] == size),
                           key=lambda r: r["seed"])
            if not group:
                assert key == "soft_prompt_binary_p16" and size in (8, 12)
                continue
            assert [r["seed"] for r in group] == list(SEEDS)
            f1 = [activity["runs"][r["run_id"]]["macro_f1"] for r in group]
            points.append({"train_subjects": size, "seed_f1": f1, "mean": mean(f1)})
        curves[key] = points
    matrices = {}
    for r in runs:
        if r["mode"] not in ("plain", "cross_attention"):
            continue
        record = activity["runs"][r["run_id"]]
        counts = record["confusion_matrix"]
        assert np.asarray(counts).shape == (6, 6) and np.sum(counts) == activity["test_windows"]
        matrices[r["run_id"]] = {
            "counts": counts, "per_subject": record["per_subject"], "macro_f1": record["macro_f1"],
        }
    assert len(matrices) == 20
    return {"subject_sizes": SIZES, "seeds": SEEDS, "curves": curves, "confusions": matrices}


def temporal_lab(test, training, poster_case, configs):
    summary = read_json(EVAL / "temporal_qa_summary.json")
    best_id = max(summary["runs"], key=lambda key: summary["runs"][key]["all4_rate"])
    assert best_id == poster_case["qa_run_id"]
    cases = []
    for windows, wid in ((test, poster_case["window_id"]), (training.train, "train:951")):
        i, = np.flatnonzero(windows.window_ids == wid)
        case = window_data(windows, i)
        # 毫 g 整数保留每一半方差的精确分子。
        halves = np.rint(windows.signals[i] * 1000).astype(np.int64).reshape(2, HALF_LENGTH, 3)
        numerators = (HALF_LENGTH * (halves**2).sum(axis=1) - halves.sum(axis=1)**2).sum(axis=1)
        first, second = (numerators / (HALF_LENGTH**2 * 1000**2)).tolist()
        winner = int(second > first)
        assert winner == windows.more_variable_half[i] and first != second
        case["half_variances_g2"] = [first, second]
        case["gold"] = dict(zip(CONDITIONS.values(), ["AB"[j] for j in (winner, 1-winner, 1-winner, winner)], strict=True))
        case["models"] = {}
        cases.append(case)
    test_case = cases[0]
    tie_rates = {}
    for key, run_id in (("qa", best_id), ("plain", poster_case["plain_run_id"])):
        model = {}
        with np.load(EVAL / "temporal_qa_predictions" / (run_id + ".npz")) as pred:
            window_ids = pred["window_ids"]
            assert len(window_ids) == summary["eligible_windows"] and not np.any(window_ids == "train:951")
            i, = np.flatnonzero(window_ids == test_case["window_id"])
            for abbr, name in CONDITIONS.items():
                logits = pred[f"logits_{abbr}"]
                gold = "AB"[pred[f"gold_{abbr}"][i]]
                answer = "AB"[pred[f"pred_{abbr}"][i]]
                result = {"pred": answer, "gold": gold, "logits": logits[i].tolist()}
                assert result == poster_case[f"{key}_predictions"][name] and gold == test_case["gold"][name]
                model[name] = result
                if key == "qa":
                    tied = int(np.count_nonzero(logits[:, 0] == logits[:, 1]))
                    tie_rates[name] = {"tied": tied, "total": len(logits), "rate": tied / len(logits)}
            assert int(pred["all4_correct"].sum()) == summary["runs"][run_id]["all4_correct_windows"]
        test_case["models"][key] = {"run_id": run_id, "answers": model}
    rates = [r["all4_rate"] for r in summary["runs"].values()]
    return {
        "cases": cases, "tie_rates": tie_rates, "tie_run_id": best_id,
        "eligible_windows": summary["eligible_windows"], "scored_runs": len(rates),
        "all4_rate_range": [min(rates), max(rates)], "best_all4_count": summary["runs"][best_id]["all4_correct_windows"],
        "binary_f1_gain": configs["soft_prompt_binary_p16"]["test_macro_f1"] - configs["soft_prompt_p16"]["test_macro_f1"],
        "qa_arc_accuracy": configs["soft_prompt_qa_p16"]["arc_accuracy"],
    }


def main():
    test, training = load_test_data(), load_training_data()
    activity = read_json(EVAL / "activity_summary.json")
    arc = read_json(EVAL / "arc_easy_summary.json")
    cases = read_json(EVAL / "case_studies.json")
    runs = read_runs(activity, arc)
    configs = configurations(runs, activity, arc)
    extraction, token_counts = feature_extraction(test, activity["test_feature_cache"])
    data = {
        "overview": {
            "configurations": configs, "text_only": arc["text_only"], "numeric_feature_extraction": extraction,
            "activity_names": ACTIVITY_NAMES, "test_subjects": activity["test_subjects"],
            "test_windows": len(test), "train_windows": len(training.train), "validation_windows": len(training.validation),
            "train_subjects": len(training.train_subject_order), "validation_subjects": len(set(training.validation.subject_ids)),
            "seeds": SEEDS, "sample_rate_hz": 50, "samples_per_window": 128,
            "signal_probability_seed": 42, "signal_run_ids": {key: configs[key]["run_ids"][0] for key in SIGNAL_CONFIGS},
        },
        "runs_40": runs, "signal_samples": signal_samples(test, configs, cases, token_counts),
        "arc_retention": arc_cases(configs, training, arc),
        "scaling_and_diagnostics": {
            **scaling(runs, activity), "temporal_qa": temporal_lab(test, training, cases["temporal_qa_poster_case"], configs),
        },
    }
    content = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    OUTPUT.parent.mkdir(exist_ok=True)
    pending = OUTPUT.with_suffix(".json.pending")
    pending.write_text(content, encoding="utf-8")
    pending.replace(OUTPUT)
    print(f"{OUTPUT.relative_to(ROOT)} · {OUTPUT.stat().st_size:,} bytes · {len(runs)} runs · 12 signal windows · 12 ARC cases")


if __name__ == "__main__":
    main()
