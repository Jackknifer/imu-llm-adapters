from __future__ import annotations

import argparse
import csv
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from torch import Tensor, nn
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from har.cross_attention import CrossAttentionHAR
from har.data import (
    ACTIVITY_NAMES,
    DATA_DIR,
    HALF_LENGTH,
    MILLIG_PER_G,
    TIED_HALVES,
    ActivityWindows,
    _compare_halves,
    load_test_data,
    load_training_data,
)
from har.numeric_text import (
    MODEL_ID,
    MODEL_REVISION,
    READINGS_HEADER,
    TRAIN_BATCH_SIZE,
    _load_cached_features,
)
from har.soft_prompt import SoftPromptHAR, _load_qwen


PROJECT_ROOT = DATA_DIR.parent
RUNS_DIR = PROJECT_ROOT / "runs"
EVAL_DIR = RUNS_DIR / "eval"
RESULTS_CSV_PATH = PROJECT_ROOT / "results.csv"

ARC_DATASET_ID = "allenai/ai2_arc"
ARC_CONFIG = "ARC-Easy"
ARC_SPLIT = "validation"
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
ARC_JSON_PATH = DATA_DIR / "raw" / "arc-easy-validation.json"
ARC_CANDIDATES = (" A", " B", " C", " D", " E")
ARC_CANDIDATE_IDS = (362, 425, 356, 422, 468)
ARC_COLON_TOKEN_ID = 25
ARC_PAIRING_SEED = 20261124
ARC_TEXT_BATCH_SIZE = 32
ARC_NUMERIC_BATCH_SIZE = 8


@dataclass(frozen=True)
class FormalRunSpec:
    run_id: str
    method: str
    mode: str
    train_subjects: int
    patch_size: int | None
    seed: int
    checkpoint_name: str

    @property
    def checkpoint_path(self) -> Path:
        return RUNS_DIR / self.run_id / self.checkpoint_name


def formal_runs() -> list[FormalRunSpec]:
    """返回 README 规划的全部 40 次正式训练运行清单。"""
    specs: list[FormalRunSpec] = []
    for n in (4, 8, 12, 17):
        for seed in (42, 43):
            specs.append(FormalRunSpec(
                f"numeric-text-{n}-s{seed}-bfloat16", "numeric_text", "numeric_text", n, None, seed, "head.pt",
            ))
    for mode in ("plain", "qa"):
        for n in (4, 8, 12, 17):
            for seed in (42, 43):
                specs.append(FormalRunSpec(
                    f"soft-prompt-{mode}-{n}-p16-s{seed}-bfloat16", "soft_prompt", mode, n, 16, seed, "adapter.pt",
                ))
    for n in (4, 17):
        for seed in (42, 43):
            specs.append(FormalRunSpec(
                f"soft-prompt-binary-{n}-p16-s{seed}-bfloat16", "soft_prompt", "binary", n, 16, seed, "adapter.pt",
            ))
    for seed in (42, 43):
        specs.append(FormalRunSpec(
            f"soft-prompt-plain-17-p8-s{seed}-bfloat16", "soft_prompt", "plain", 17, 8, seed, "adapter.pt",
        ))
    for n in (4, 8, 12, 17):
        for seed in (42, 43):
            specs.append(FormalRunSpec(
                f"cross-attention-{n}-p16-s{seed}-bfloat16", "cross_attention", "cross_attention", n, 16, seed, "adapter.pt",
            ))
    for seed in (42, 43):
        specs.append(FormalRunSpec(
            f"cross-attention-17-p8-s{seed}-bfloat16", "cross_attention", "cross_attention", 17, 8, seed, "adapter.pt",
        ))
    assert len(specs) == 40
    return specs


def _write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_env_metadata() -> dict[str, str]:
    info: dict[str, str] = {}
    env_file = RUNS_DIR / "modelscope-env.txt"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if ":" in line and not line.startswith("="):
                key, value = line.split(":", 1)
                info[key.strip()] = value.strip()
    git_file = PROJECT_ROOT / "GIT_COMMIT.txt"
    if "Git HEAD" not in info and git_file.is_file():
        info["Git HEAD"] = git_file.read_text(encoding="utf-8").strip()
    return info


def _load_best_checkpoint(spec: FormalRunSpec) -> dict:
    path = spec.checkpoint_path
    if not path.is_file():
        raise FileNotFoundError(f"缺少正式运行权重：{path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("run_id") != spec.run_id:
        raise ValueError(f"{path} 中的 run_id 应为 {spec.run_id}，收到 {saved.get('run_id')}。")
    return saved


def _build_loaded_adapter(
    spec: FormalRunSpec,
    saved: dict,
    qwen: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
) -> SoftPromptHAR | CrossAttentionHAR:
    assert spec.patch_size is not None
    if spec.method == "soft_prompt":
        model: SoftPromptHAR | CrossAttentionHAR = SoftPromptHAR(qwen, tokenizer, spec.mode, spec.patch_size)
    elif spec.method == "cross_attention":
        model = CrossAttentionHAR(qwen, tokenizer, spec.patch_size)
    else:
        raise ValueError(f"未知适配器方法：{spec.method}")

    trainable_keys = {name for name, p in model.named_parameters() if p.requires_grad}
    state_dict = saved["state_dict"]
    if state_dict.keys() != trainable_keys:
        raise ValueError(f"{spec.run_id} 的最佳权重键与模型可训练参数不一致。")
    model.to(device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


@torch.no_grad()
def _predict_activity_logits(
    spec: FormalRunSpec,
    saved: dict,
    test_windows: ActivityWindows,
    test_features: Tensor,
    qwen: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    batch_size: int = TRAIN_BATCH_SIZE,
) -> np.ndarray:
    if spec.method == "numeric_text":
        head = nn.Linear(test_features.shape[1], len(ACTIVITY_NAMES), dtype=torch.float32)
        head.load_state_dict(saved["state_dict"], strict=True)
        head.eval()
        return head(test_features).numpy().astype(np.float32)

    model = _build_loaded_adapter(spec, saved, qwen, tokenizer, device)
    outputs: list[Tensor] = []
    signals = test_windows.signals
    for start in range(0, len(signals), batch_size):
        batch = torch.from_numpy(signals[start : start + batch_size]).to(device)
        if isinstance(model, SoftPromptHAR):
            logits = model(batch).activity_logits
        else:
            logits = model(batch)
        outputs.append(logits.float().cpu())
    return torch.cat(outputs, dim=0).numpy().astype(np.float32)


def _activity_metrics(test_windows: ActivityWindows, logits: np.ndarray) -> dict:
    y_true = test_windows.labels
    y_pred = logits.argmax(axis=1)
    macro_f1 = float(f1_score(y_true, y_pred, labels=range(len(ACTIVITY_NAMES)), average="macro", zero_division=0))
    accuracy = float((y_pred == y_true).mean())
    recalls = recall_score(y_true, y_pred, labels=range(len(ACTIVITY_NAMES)), average=None, zero_division=0).tolist()
    class_f1s = f1_score(y_true, y_pred, labels=range(len(ACTIVITY_NAMES)), average=None, zero_division=0).tolist()
    cm = confusion_matrix(y_true, y_pred, labels=range(len(ACTIVITY_NAMES))).tolist()

    per_subject: dict[str, dict] = {}
    for subject in np.unique(test_windows.subject_ids).tolist():
        mask = test_windows.subject_ids == subject
        s_true = y_true[mask]
        s_pred = y_pred[mask]
        per_subject[str(int(subject))] = {
            "windows": int(mask.sum()),
            "accuracy": float((s_pred == s_true).mean()),
            "macro_f1": float(f1_score(s_true, s_pred, labels=range(len(ACTIVITY_NAMES)), average="macro", zero_division=0)),
        }

    return {
        "test_windows": len(test_windows),
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "per_class_recall": {name: float(val) for name, val in zip(ACTIVITY_NAMES, recalls, strict=True)},
        "per_class_f1": {name: float(val) for name, val in zip(ACTIVITY_NAMES, class_f1s, strict=True)},
        "confusion_matrix": cm,
        "per_subject": per_subject,
        "subject_macro_f1_mean": float(np.mean([v["macro_f1"] for v in per_subject.values()])),
        "subject_macro_f1_min": float(np.min([v["macro_f1"] for v in per_subject.values()])),
        "subject_macro_f1_max": float(np.max([v["macro_f1"] for v in per_subject.values()])),
    }


def evaluate_activity(
    specs: list[FormalRunSpec],
    test_windows: ActivityWindows,
    qwen: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    feature_device: str,
    eval_dir: Path,
    batch_size: int = TRAIN_BATCH_SIZE,
) -> dict:
    """在官方 9 名测试受试者（2,947 窗）上评估全部指定运行的活动识别成绩。"""
    test_features, test_cache_path = _load_cached_features(
        "test", "bfloat16", test_windows, torch.device(feature_device),
    )
    pred_dir = eval_dir / "activity_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    runs_summary: dict[str, dict] = {}
    started = perf_counter()
    for idx, spec in enumerate(specs, 1):
        saved = _load_best_checkpoint(spec)
        t0 = perf_counter()
        logits = _predict_activity_logits(
            spec, saved, test_windows, test_features, qwen, tokenizer, device, batch_size=batch_size,
        )
        metrics = _activity_metrics(test_windows, logits)
        metrics["best_epoch"] = int(saved["best_epoch"])
        metrics["validation_macro_f1"] = float(saved["validation_macro_f1"])
        metrics["eval_seconds"] = perf_counter() - t0
        runs_summary[spec.run_id] = metrics

        np.savez_compressed(
            pred_dir / f"{spec.run_id}.npz",
            window_ids=test_windows.window_ids,
            subject_ids=test_windows.subject_ids,
            true_labels=test_windows.labels,
            pred_labels=logits.argmax(axis=1).astype(np.int64),
            logits=logits,
        )
        print(
            f"[活动识别 {idx:2d}/{len(specs)}] {spec.run_id:45s} "
            f"val_f1={metrics['validation_macro_f1']:.4f} test_f1={metrics['macro_f1']:.4f} "
            f"test_acc={metrics['accuracy']:.4f} ({metrics['eval_seconds']:.1f}s)",
            flush=True,
        )

    # 辅助训练在 4 人和 17 人下同种子配对差值（qa vs plain、binary vs plain、qa vs binary）
    paired_diffs: dict[str, dict] = {}
    for n in (4, 17):
        rows = {}
        for seed in (42, 43):
            plain_id = f"soft-prompt-plain-{n}-p16-s{seed}-bfloat16"
            qa_id = f"soft-prompt-qa-{n}-p16-s{seed}-bfloat16"
            bin_id = f"soft-prompt-binary-{n}-p16-s{seed}-bfloat16"
            if all(rid in runs_summary for rid in (plain_id, qa_id, bin_id)):
                p_f1 = runs_summary[plain_id]["macro_f1"]
                q_f1 = runs_summary[qa_id]["macro_f1"]
                b_f1 = runs_summary[bin_id]["macro_f1"]
                rows[f"s{seed}"] = {
                    "plain": p_f1,
                    "qa": q_f1,
                    "binary": b_f1,
                    "qa_minus_plain": q_f1 - p_f1,
                    "binary_minus_plain": b_f1 - p_f1,
                    "qa_minus_binary": q_f1 - b_f1,
                }
        if rows:
            keys = ("plain", "qa", "binary", "qa_minus_plain", "binary_minus_plain", "qa_minus_binary")
            rows["mean"] = {k: float(np.mean([rows[s][k] for s in rows if s.startswith("s")])) for k in keys}
            paired_diffs[f"n{n}"] = rows

    summary = {
        "test_subjects": [int(s) for s in np.unique(test_windows.subject_ids).tolist()],
        "test_windows": len(test_windows),
        "test_feature_cache": test_cache_path.name,
        "activity_names": list(ACTIVITY_NAMES),
        "total_seconds": perf_counter() - started,
        "paired_auxiliary_diffs": paired_diffs,
        "runs": runs_summary,
    }
    _write_json(eval_dir / "activity_summary.json", summary)
    return summary


@torch.no_grad()
def _predict_ab_logits(
    model: SoftPromptHAR,
    signals: np.ndarray,
    kind: str,
    device: torch.device,
    batch_size: int = TRAIN_BATCH_SIZE,
) -> np.ndarray:
    outputs: list[Tensor] = []
    for start in range(0, len(signals), batch_size):
        batch = torch.from_numpy(signals[start : start + batch_size]).to(device)
        out = model(batch, [kind] * len(batch))
        assert out.ab_logits is not None
        outputs.append(out.ab_logits.float().cpu())
    return torch.cat(outputs, dim=0).numpy().astype(np.float32)


def evaluate_temporal_qa(
    specs: list[FormalRunSpec],
    test_windows: ActivityWindows,
    qwen: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    eval_dir: Path,
    batch_size: int = TRAIN_BATCH_SIZE,
) -> dict:
    """在前后两半波动不同的官方测试窗口上，评估 plain 与 qa 软提示的四题一致率。"""
    target_specs = [
        s for s in specs if s.method == "soft_prompt" and s.mode in ("plain", "qa") and s.patch_size == 16
    ]
    eligible_mask = test_windows.more_variable_half != TIED_HALVES
    eligible_signals = test_windows.signals[eligible_mask]
    eligible_halves = test_windows.more_variable_half[eligible_mask].astype(np.int64)
    eligible_ids = test_windows.window_ids[eligible_mask]
    reversed_signals = eligible_signals[:, ::-1, :].copy()

    # 校验倒序后两半波动大小关系精确翻转
    reversed_millig = np.rint(reversed_signals.astype(np.float64) * MILLIG_PER_G).astype(np.int64)
    reversed_halves = _compare_halves(reversed_millig).astype(np.int64)
    if not np.array_equal(reversed_halves, 1 - eligible_halves):
        raise RuntimeError("倒序信号的 more_variable_half 应与原序严格相反。")

    gold_fg = eligible_halves          # 正序 + greater: 0->A, 1->B
    gold_fl = 1 - eligible_halves      # 正序 + lower:   0->B, 1->A
    gold_rg = 1 - eligible_halves      # 倒序 + greater: 0->B, 1->A
    gold_rl = eligible_halves          # 倒序 + lower:   0->A, 1->B

    pred_dir = eval_dir / "temporal_qa_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    runs_summary: dict[str, dict] = {}
    started = perf_counter()
    for idx, spec in enumerate(target_specs, 1):
        saved = _load_best_checkpoint(spec)
        t0 = perf_counter()
        model = _build_loaded_adapter(spec, saved, qwen, tokenizer, device)
        assert isinstance(model, SoftPromptHAR)

        logits_fg = _predict_ab_logits(model, eligible_signals, "greater", device, batch_size=batch_size)
        logits_fl = _predict_ab_logits(model, eligible_signals, "lower", device, batch_size=batch_size)
        logits_rg = _predict_ab_logits(model, reversed_signals, "greater", device, batch_size=batch_size)
        logits_rl = _predict_ab_logits(model, reversed_signals, "lower", device, batch_size=batch_size)

        pred_fg = logits_fg.argmax(axis=1)
        pred_fl = logits_fl.argmax(axis=1)
        pred_rg = logits_rg.argmax(axis=1)
        pred_rl = logits_rl.argmax(axis=1)

        ok_fg = pred_fg == gold_fg
        ok_fl = pred_fl == gold_fl
        ok_rg = pred_rg == gold_rg
        ok_rl = pred_rl == gold_rl
        all4 = ok_fg & ok_fl & ok_rg & ok_rl

        n_eligible = int(len(eligible_ids))
        n_all4 = int(all4.sum())
        record = {
            "mode": spec.mode,
            "train_subjects": spec.train_subjects,
            "seed": spec.seed,
            "best_epoch": int(saved["best_epoch"]),
            "eligible_windows": n_eligible,
            "all4_correct_windows": n_all4,
            "all4_rate": float(n_all4 / n_eligible),
            "forward_greater_acc": float(ok_fg.mean()),
            "forward_lower_acc": float(ok_fl.mean()),
            "reversed_greater_acc": float(ok_rg.mean()),
            "reversed_lower_acc": float(ok_rl.mean()),
            "forward_pair_rate": float((ok_fg & ok_fl).mean()),
            "reversed_pair_rate": float((ok_rg & ok_rl).mean()),
            "greater_flip_rate": float((pred_fg != pred_rg).mean()),
            "lower_flip_rate": float((pred_fl != pred_rl).mean()),
            "pred_a_rate": {
                "forward_greater": float((pred_fg == 0).mean()),
                "forward_lower": float((pred_fl == 0).mean()),
                "reversed_greater": float((pred_rg == 0).mean()),
                "reversed_lower": float((pred_rl == 0).mean()),
            },
            "eval_seconds": perf_counter() - t0,
        }
        runs_summary[spec.run_id] = record

        np.savez_compressed(
            pred_dir / f"{spec.run_id}.npz",
            window_ids=eligible_ids,
            more_variable_half=eligible_halves,
            logits_fg=logits_fg,
            logits_fl=logits_fl,
            logits_rg=logits_rg,
            logits_rl=logits_rl,
            pred_fg=pred_fg.astype(np.int8),
            pred_fl=pred_fl.astype(np.int8),
            pred_rg=pred_rg.astype(np.int8),
            pred_rl=pred_rl.astype(np.int8),
            gold_fg=gold_fg.astype(np.int8),
            gold_fl=gold_fl.astype(np.int8),
            gold_rg=gold_rg.astype(np.int8),
            gold_rl=gold_rl.astype(np.int8),
            all4_correct=all4,
        )
        print(
            f"[时间问答 {idx:2d}/{len(target_specs)}] {spec.run_id:45s} "
            f"all4={n_all4}/{n_eligible} ({record['all4_rate']:.4f}) "
            f"fg={record['forward_greater_acc']:.3f} fl={record['forward_lower_acc']:.3f} "
            f"rg={record['reversed_greater_acc']:.3f} rl={record['reversed_lower_acc']:.3f} "
            f"({record['eval_seconds']:.1f}s)",
            flush=True,
        )

    summary = {
        "total_test_windows": len(test_windows),
        "eligible_windows": int(len(eligible_ids)),
        "tied_windows": int((~eligible_mask).sum()),
        "total_seconds": perf_counter() - started,
        "runs": runs_summary,
    }
    _write_json(eval_dir / "temporal_qa_summary.json", summary)
    return summary


def _format_arc_prompt(question: dict) -> str:
    lines = [question["question"]]
    for lbl, txt in zip(question["display_labels"], question["choice_texts"], strict=True):
        lines.append(f"{lbl}. {txt}")
    lines.append("Answer:")
    return "\n".join(lines)


def _format_numeric_arc_prompt(signal: np.ndarray, arc_prompt: str) -> str:
    rows = "\n".join(f"{x:.3f},{y:.3f},{z:.3f}" for x, y, z in signal)
    return f"{READINGS_HEADER}\n{rows}\n{arc_prompt}"


def _load_arc_questions(limit: int | None = None) -> tuple[dict, list[dict]]:
    if not ARC_JSON_PATH.is_file():
        raise FileNotFoundError(f"缺少 ARC-Easy 验证集文件：{ARC_JSON_PATH}")
    raw = json.loads(ARC_JSON_PATH.read_text(encoding="utf-8"))
    if raw.get("revision") != ARC_REVISION or raw.get("count") != 570 or len(raw.get("questions", [])) != 570:
        raise ValueError(
            f"ARC-Easy 版本或题数不符：{raw.get('revision')}, count={raw.get('count')}, "
            f"len={len(raw.get('questions', []))}"
        )
    questions = raw["questions"]
    if [q["id"] for q in questions] != sorted(q["id"] for q in questions):
        raise ValueError("ARC-Easy 题目必须按 id 升序排列。")
    if limit is not None:
        questions = questions[:limit]
    return raw, questions


def _verify_arc_tokenization(
    tokenizer: PreTrainedTokenizerBase,
    questions: list[dict],
    prompts: list[str],
    label: str,
) -> list[list[int]]:
    cand_ids = [tokenizer.encode(c, add_special_tokens=False) for c in ARC_CANDIDATES]
    if cand_ids != [[cid] for cid in ARC_CANDIDATE_IDS]:
        raise ValueError(f"ARC 候选词元编号应为 {ARC_CANDIDATE_IDS}，收到 {cand_ids}。")
    encoded: list[list[int]] = []
    for q, prompt in zip(questions, prompts, strict=True):
        base_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if base_ids[-1] != ARC_COLON_TOKEN_ID:
            raise ValueError(f"{label} 题目 {q['id']} 末词元编号应为 {ARC_COLON_TOKEN_ID}，收到 {base_ids[-1]}。")
        for choice_idx in range(len(q["display_labels"])):
            full_ids = tokenizer.encode(prompt + ARC_CANDIDATES[choice_idx], add_special_tokens=False)
            if full_ids != base_ids + [ARC_CANDIDATE_IDS[choice_idx]]:
                raise ValueError(f"{label} 题目 {q['id']} 追加选项 {ARC_CANDIDATES[choice_idx]!r} 未产生独立词元。")
        encoded.append(base_ids)
    return encoded


def _pad_token_batch(sequences: list[list[int]], pad_token_id: int, device: torch.device) -> tuple[Tensor, Tensor]:
    max_len = max(len(seq) for seq in sequences)
    input_ids = torch.full((len(sequences), max_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(sequences), max_len), dtype=torch.long, device=device)
    for row, seq in enumerate(sequences):
        input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[row, : len(seq)] = 1
    return input_ids, attention_mask


@torch.no_grad()
def _native_arc_candidate_scores(
    qwen: PreTrainedModel,
    encoded_prompts: list[list[int]],
    pad_token_id: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    cand_idx = torch.tensor(ARC_CANDIDATE_IDS, dtype=torch.long, device=device)
    lm_head = qwen.get_output_embeddings()
    all_scores: list[Tensor] = []
    for start in range(0, len(encoded_prompts), batch_size):
        input_ids, attention_mask = _pad_token_batch(encoded_prompts[start : start + batch_size], pad_token_id, device)
        hidden = qwen.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True,
        ).last_hidden_state
        rows = torch.arange(len(input_ids), device=device)
        last_hidden = hidden[rows, attention_mask.sum(dim=-1) - 1]
        logits = lm_head(last_hidden).float()
        all_scores.append(logits.index_select(1, cand_idx).cpu())
    return torch.cat(all_scores, dim=0).numpy().astype(np.float32)


@torch.no_grad()
def _soft_prompt_arc_candidate_scores(
    model: SoftPromptHAR,
    encoded_prompts: list[list[int]],
    signals: np.ndarray,
    pad_token_id: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    cand_idx = torch.tensor(ARC_CANDIDATE_IDS, dtype=torch.long, device=device)
    lm_head = model.qwen.get_output_embeddings()
    embed = model.qwen.get_input_embeddings()
    all_scores: list[Tensor] = []
    for start in range(0, len(encoded_prompts), batch_size):
        input_ids, text_mask = _pad_token_batch(encoded_prompts[start : start + batch_size], pad_token_id, device)
        batch_signals = torch.from_numpy(signals[start : start + batch_size]).to(device)
        prompts = model.project_signals(batch_signals)
        patch_count = prompts.shape[1]
        text_embeds = embed(input_ids)
        inputs_embeds = torch.cat((prompts, text_embeds), dim=1)
        valid_lengths = text_mask.sum(dim=-1) + patch_count
        full_mask = torch.arange(inputs_embeds.shape[1], device=device) < valid_lengths[:, None]
        hidden = model.qwen.base_model(
            inputs_embeds=inputs_embeds, attention_mask=full_mask, use_cache=False, return_dict=True,
        ).last_hidden_state
        rows = torch.arange(len(input_ids), device=device)
        last_hidden = hidden[rows, valid_lengths - 1]
        logits = lm_head(last_hidden).float()
        all_scores.append(logits.index_select(1, cand_idx).cpu())
    return torch.cat(all_scores, dim=0).numpy().astype(np.float32)


@torch.no_grad()
def _cross_attention_arc_candidate_scores(
    model: CrossAttentionHAR,
    encoded_prompts: list[list[int]],
    signals: np.ndarray,
    pad_token_id: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    cand_idx = torch.tensor(ARC_CANDIDATE_IDS, dtype=torch.long, device=device)
    all_scores: list[Tensor] = []
    for start in range(0, len(encoded_prompts), batch_size):
        input_ids, attention_mask = _pad_token_batch(encoded_prompts[start : start + batch_size], pad_token_id, device)
        batch_signals = torch.from_numpy(signals[start : start + batch_size]).to(device)
        logits = model.language_logits(input_ids, attention_mask, signals=batch_signals)
        all_scores.append(logits.index_select(1, cand_idx).cpu())
    return torch.cat(all_scores, dim=0).numpy().astype(np.float32)


def _score_arc_predictions(
    questions: list[dict],
    cand_scores: np.ndarray,
    text_only_preds: list[int] | None = None,
) -> tuple[dict, list[dict]]:
    correct = 0
    changed = 0
    preds: list[dict] = []
    for i, q in enumerate(questions):
        k = len(q["display_labels"])
        valid_scores = [float(x) for x in cand_scores[i, :k].tolist()]
        pred_idx = int(np.argmax(valid_scores))
        is_correct = pred_idx == q["gold_index"]
        if is_correct:
            correct += 1
        is_changed = None if text_only_preds is None else (pred_idx != text_only_preds[i])
        if is_changed:
            changed += 1
        preds.append({
            "id": q["id"],
            "gold_index": q["gold_index"],
            "gold_letter": q["gold_letter"],
            "pred_index": pred_idx,
            "pred_letter": q["display_labels"][pred_idx],
            "correct": is_correct,
            "changed": is_changed,
            "valid_scores": valid_scores,
        })
    total = len(questions)
    stats = {
        "total": total,
        "correct": correct,
        "accuracy": float(correct / total),
        "changed": None if text_only_preds is None else changed,
        "change_rate": None if text_only_preds is None else float(changed / total),
    }
    return stats, preds


def evaluate_arc_easy(
    specs: list[FormalRunSpec],
    qwen: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    eval_dir: Path,
    limit: int | None = None,
) -> dict:
    """按规格评估 ARC-Easy 570 题纯文本与各方法接入固定无关窗口后的表现。"""
    raw, questions = _load_arc_questions(limit=limit)
    pool = load_training_data().training_subset(4)
    rng = np.random.Generator(np.random.PCG64(ARC_PAIRING_SEED))
    pair_indices = rng.permutation(len(pool))[: len(questions)]
    paired_signals = pool.signals[pair_indices]
    paired_window_ids = pool.window_ids[pair_indices].tolist()

    pairing_rows = [
        {
            "index": i,
            "question_id": q["id"],
            "window_id": wid,
            "pool_index": int(pidx),
            "gold_index": q["gold_index"],
            "gold_letter": q["gold_letter"],
            "num_choices": len(q["display_labels"]),
        }
        for i, (q, wid, pidx) in enumerate(zip(questions, paired_window_ids, pair_indices, strict=True))
    ]
    _write_json(eval_dir / "arc_easy_pairing.json", {
        "dataset_id": ARC_DATASET_ID,
        "config": ARC_CONFIG,
        "split": ARC_SPLIT,
        "revision": ARC_REVISION,
        "pairing_seed": ARC_PAIRING_SEED,
        "window_pool": "training_subset(4) original row order",
        "pool_size": len(pool),
        "count": len(pairing_rows),
        "pairs": pairing_rows,
    })

    text_prompts = [_format_arc_prompt(q) for q in questions]
    text_encoded = _verify_arc_tokenization(tokenizer, questions, text_prompts, "ARC-text")
    pad_token_id = int(tokenizer.pad_token_id)

    started = perf_counter()
    # 1. 纯文本基线（原生冻结 Qwen，所有方法共用）
    t0 = perf_counter()
    text_only_scores = _native_arc_candidate_scores(qwen, text_encoded, pad_token_id, device, ARC_TEXT_BATCH_SIZE)
    text_only_stats, text_only_preds = _score_arc_predictions(questions, text_only_scores, None)
    text_only_stats["eval_seconds"] = perf_counter() - t0
    text_only_pred_indices = [p["pred_index"] for p in text_only_preds]
    print(
        f"[ARC-Easy 纯文本] {text_only_stats['correct']}/{text_only_stats['total']} "
        f"acc={text_only_stats['accuracy']:.4f} ({text_only_stats['eval_seconds']:.1f}s)",
        flush=True,
    )

    # 2. 数值文本接入固定无关窗口（所有 numeric_text 运行共用）
    t0 = perf_counter()
    numeric_prompts = [
        _format_numeric_arc_prompt(sig, prompt)
        for sig, prompt in zip(paired_signals, text_prompts, strict=True)
    ]
    numeric_encoded = _verify_arc_tokenization(tokenizer, questions, numeric_prompts, "ARC-numeric-text")
    numeric_scores = _native_arc_candidate_scores(qwen, numeric_encoded, pad_token_id, device, ARC_NUMERIC_BATCH_SIZE)
    numeric_stats, numeric_preds = _score_arc_predictions(questions, numeric_scores, text_only_pred_indices)
    numeric_stats["eval_seconds"] = perf_counter() - t0
    print(
        f"[ARC-Easy 数值文本] {numeric_stats['correct']}/{numeric_stats['total']} "
        f"acc={numeric_stats['accuracy']:.4f} changed={numeric_stats['changed']} "
        f"({numeric_stats['change_rate']:.4f}, {numeric_stats['eval_seconds']:.1f}s)",
        flush=True,
    )

    # 3. 全部适配器模型接入固定无关窗口
    adapter_specs = [s for s in specs if s.method in ("soft_prompt", "cross_attention")]
    runs_summary: dict[str, dict] = {}
    predictions_store: dict[str, list[dict]] = {
        "text_only": text_only_preds,
        "numeric_text": numeric_preds,
    }
    checked_ca_text_equiv = False
    for idx, spec in enumerate(adapter_specs, 1):
        saved = _load_best_checkpoint(spec)
        t0 = perf_counter()
        model = _build_loaded_adapter(spec, saved, qwen, tokenizer, device)
        if isinstance(model, CrossAttentionHAR):
            if not checked_ca_text_equiv:
                sample_ids, sample_mask = _pad_token_batch(text_encoded[:2], pad_token_id, device)
                cand_idx = torch.tensor(ARC_CANDIDATE_IDS, dtype=torch.long, device=device)
                ca_plain = model.language_logits(sample_ids, sample_mask, signals=None).index_select(1, cand_idx).cpu()
                native_plain = torch.from_numpy(
                    _native_arc_candidate_scores(qwen, text_encoded[:2], pad_token_id, device, batch_size=2)
                )
                torch.testing.assert_close(ca_plain, native_plain, rtol=0, atol=0)
                checked_ca_text_equiv = True
            scores = _cross_attention_arc_candidate_scores(
                model, text_encoded, paired_signals, pad_token_id, device, ARC_TEXT_BATCH_SIZE,
            )
        else:
            assert isinstance(model, SoftPromptHAR)
            scores = _soft_prompt_arc_candidate_scores(
                model, text_encoded, paired_signals, pad_token_id, device, ARC_TEXT_BATCH_SIZE,
            )
        stats, preds = _score_arc_predictions(questions, scores, text_only_pred_indices)
        stats["best_epoch"] = int(saved["best_epoch"])
        stats["eval_seconds"] = perf_counter() - t0
        runs_summary[spec.run_id] = stats
        predictions_store[spec.run_id] = preds
        print(
            f"[ARC-Easy {idx:2d}/{len(adapter_specs)}] {spec.run_id:45s} "
            f"acc={stats['accuracy']:.4f} ({stats['correct']}/{stats['total']}) "
            f"changed={stats['changed']:3d} ({stats['change_rate']:.4f}) ({stats['eval_seconds']:.1f}s)",
            flush=True,
        )

    # 为 numeric_text 的 8 次运行也填入共用的数值文本 ARC-Easy 成绩，便于统一写入 results.csv
    for spec in specs:
        if spec.method == "numeric_text":
            runs_summary[spec.run_id] = dict(numeric_stats)

    summary = {
        "dataset_id": ARC_DATASET_ID,
        "config": ARC_CONFIG,
        "split": ARC_SPLIT,
        "revision": ARC_REVISION,
        "count": len(questions),
        "total_seconds": perf_counter() - started,
        "text_only": text_only_stats,
        "numeric_text": numeric_stats,
        "runs": runs_summary,
    }
    _write_json(eval_dir / "arc_easy_summary.json", summary)
    _write_json(eval_dir / "arc_easy_predictions.json", {
        "dataset_id": ARC_DATASET_ID,
        "revision": ARC_REVISION,
        "count": len(questions),
        "predictions": predictions_store,
    })
    return summary


def _signal_stats(signal: np.ndarray) -> dict:
    halves = signal.astype(np.float64).reshape(2, HALF_LENGTH, 3)
    half_var_sum = halves.var(axis=1).sum(axis=1)
    return {
        "axis_mean_g": [round(float(x), 4) for x in signal.mean(axis=0)],
        "axis_std_g": [round(float(x), 4) for x in signal.std(axis=0)],
        "first_half_var_sum": round(float(half_var_sum[0]), 6),
        "second_half_var_sum": round(float(half_var_sum[1]), 6),
        "signal_128x3": np.round(signal.astype(np.float64), 3).tolist(),
    }


def extract_case_studies(
    test_windows: ActivityWindows,
    eval_dir: Path,
) -> dict:
    """挑选用于海报和报告的代表性正确/错误活动案例及正序/倒序时间问答案例。"""
    cases: dict[str, dict] = {}

    wid_to_idx = {str(w): i for i, w in enumerate(test_windows.window_ids.tolist())}

    # 1. 活动识别正误案例（优先取 17 人交叉注意力 p16 与 p8 种子 42）
    for key, run_id in (
        ("activity_p16", "cross-attention-17-p16-s42-bfloat16"),
        ("activity_p8", "cross-attention-17-p8-s42-bfloat16"),
    ):
        npz_path = eval_dir / "activity_predictions" / f"{run_id}.npz"
        if not npz_path.is_file():
            continue
        with np.load(npz_path, allow_pickle=False) as arr:
            logits = arr["logits"]
            probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
            y_true = arr["true_labels"]
            y_pred = arr["pred_labels"]
            wids = arr["window_ids"]
            sids = arr["subject_ids"]

        correct_idx = np.flatnonzero(y_true == y_pred)
        wrong_idx = np.flatnonzero(y_true != y_pred)
        # 挑一个动态活动（WALKING/UPSTAIRS/DOWNSTAIRS）高置信度正确案例；全错时返回 None
        best_correct: int | None = None
        if len(correct_idx):
            dyn_correct = [i for i in correct_idx if int(y_true[i]) in (0, 1, 2)]
            best_correct = max(dyn_correct or correct_idx.tolist(), key=lambda i: float(probs[i, y_pred[i]]))

        def _pack_act(i: int) -> dict:
            wid = str(wids[i])
            orig_i = wid_to_idx[wid]
            return {
                "test_index": int(orig_i),
                "window_id": wid,
                "subject_id": int(sids[i]),
                "true_label": int(y_true[i]),
                "true_activity": ACTIVITY_NAMES[int(y_true[i])],
                "pred_label": int(y_pred[i]),
                "pred_activity": ACTIVITY_NAMES[int(y_pred[i])],
                "probabilities": {name: round(float(probs[i, c]), 4) for c, name in enumerate(ACTIVITY_NAMES)},
                "logits": [round(float(x), 4) for x in logits[i].tolist()],
                **_signal_stats(test_windows.signals[orig_i]),
            }

        pair_counts: dict[tuple[int, int], int] = {}
        for i in wrong_idx:
            pair = (int(y_true[i]), int(y_pred[i]))
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
        error_case = None
        most_common = None
        if pair_counts:
            top_pair = max(pair_counts, key=pair_counts.get)
            pair_wrong = [i for i in wrong_idx if (int(y_true[i]), int(y_pred[i])) == top_pair]
            best_wrong = max(pair_wrong, key=lambda i: float(probs[i, y_pred[i]]))
            most_common = {
                "true": ACTIVITY_NAMES[top_pair[0]],
                "pred": ACTIVITY_NAMES[top_pair[1]],
                "count": pair_counts[top_pair],
            }
            error_case = _pack_act(best_wrong)

        cases[key] = {
            "run_id": run_id,
            "most_common_confusion": most_common,
            "correct_case": _pack_act(best_correct) if best_correct is not None else None,
            "error_case": error_case,
        }

    # 2. 时间问答正序/倒序海报案例（优先取验证集更高的 17 人 s43，缺失时退回 s42）
    qa_run_id = ""
    plain_run_id = ""
    qa_npz: Path | None = None
    plain_npz: Path | None = None
    for seed in (43, 42):
        cand_qa = eval_dir / "temporal_qa_predictions" / f"soft-prompt-qa-17-p16-s{seed}-bfloat16.npz"
        cand_plain = eval_dir / "temporal_qa_predictions" / f"soft-prompt-plain-17-p16-s{seed}-bfloat16.npz"
        if cand_qa.is_file() and cand_plain.is_file():
            qa_run_id = f"soft-prompt-qa-17-p16-s{seed}-bfloat16"
            plain_run_id = f"soft-prompt-plain-17-p16-s{seed}-bfloat16"
            qa_npz, plain_npz = cand_qa, cand_plain
            break

    if qa_npz is not None and plain_npz is not None:
        with np.load(qa_npz, allow_pickle=False) as qa_arr, np.load(plain_npz, allow_pickle=False) as pl_arr:
            wids = qa_arr["window_ids"]
            candidates = np.flatnonzero(qa_arr["all4_correct"] & (~pl_arr["all4_correct"]))
            if len(candidates) == 0:
                candidates = np.flatnonzero(qa_arr["all4_correct"])
            if len(candidates) > 0:
                # 选 qa 四题最小 logit 边际最大的窗口
                def _margin(i: int) -> float:
                    margins = [
                        abs(float(qa_arr[k][i, 0] - qa_arr[k][i, 1]))
                        for k in ("logits_fg", "logits_fl", "logits_rg", "logits_rl")
                    ]
                    return min(margins)

                chosen = int(max(candidates.tolist(), key=_margin))
                wid = str(wids[chosen])
                orig_i = wid_to_idx[wid]
                letters = ("A", "B")

                def _pack_tqa(arr: np.lib.npyio.NpzFile) -> dict:
                    return {
                        "all4_correct": bool(arr["all4_correct"][chosen]),
                        "forward_greater": {"pred": letters[int(arr["pred_fg"][chosen])], "gold": letters[int(arr["gold_fg"][chosen])], "logits": [round(float(x), 4) for x in arr["logits_fg"][chosen].tolist()]},
                        "forward_lower": {"pred": letters[int(arr["pred_fl"][chosen])], "gold": letters[int(arr["gold_fl"][chosen])], "logits": [round(float(x), 4) for x in arr["logits_fl"][chosen].tolist()]},
                        "reversed_greater": {"pred": letters[int(arr["pred_rg"][chosen])], "gold": letters[int(arr["gold_rg"][chosen])], "logits": [round(float(x), 4) for x in arr["logits_rg"][chosen].tolist()]},
                        "reversed_lower": {"pred": letters[int(arr["pred_rl"][chosen])], "gold": letters[int(arr["gold_rl"][chosen])], "logits": [round(float(x), 4) for x in arr["logits_rl"][chosen].tolist()]},
                    }

                cases["temporal_qa_poster_case"] = {
                    "qa_run_id": qa_run_id,
                    "plain_run_id": plain_run_id,
                    "window_id": wid,
                    "subject_id": int(test_windows.subject_ids[orig_i]),
                    "activity": ACTIVITY_NAMES[int(test_windows.labels[orig_i])],
                    "more_variable_half": int(qa_arr["more_variable_half"][chosen]),
                    "qa_predictions": _pack_tqa(qa_arr),
                    "plain_predictions": _pack_tqa(pl_arr),
                    **_signal_stats(test_windows.signals[orig_i]),
                }

    _write_json(eval_dir / "case_studies.json", cases)
    return cases


def export_results_csv(
    specs: list[FormalRunSpec],
    activity_summary: dict,
    tqa_summary: dict,
    arc_summary: dict,
    output_path: Path = RESULTS_CSV_PATH,
) -> None:
    """生成根目录正式结果表 results.csv（40 次正式训练各占一行）。"""
    env_meta = _read_env_metadata()
    git_rev = env_meta.get("Git HEAD", "")
    gpu_fallback = f"AMD Instinct MI308X (0x74b6, {env_meta.get('GPU Memory', '191.69 GiB')})"
    rocm_ver = env_meta.get("HIP/ROCm", "")

    fieldnames = [
        "run_id", "method", "mode", "train_subjects", "train_windows", "validation_windows", "test_windows",
        "patch_size", "seed", "git_revision", "model_id", "model_revision",
        "platform", "gpu", "rocm_or_cuda", "attention_implementation",
        "trainable_parameters", "epochs", "best_epoch", "validation_macro_f1",
        "train_seconds_total", "mean_train_windows_per_sec", "peak_cuda_gib",
        "test_macro_f1", "test_accuracy",
        "recall_walking", "recall_walking_upstairs", "recall_walking_downstairs",
        "recall_sitting", "recall_standing", "recall_laying",
        "subject_macro_f1_mean", "subject_macro_f1_min", "subject_macro_f1_max",
        "tqa_eligible", "tqa_all4_correct", "tqa_all4_rate",
        "arc_total", "arc_correct", "arc_accuracy", "arc_changed", "arc_change_rate",
        "checkpoint_path",
    ]

    rows: list[dict] = []
    for spec in specs:
        saved = _load_best_checkpoint(spec)
        act = activity_summary["runs"][spec.run_id]
        tqa = tqa_summary["runs"].get(spec.run_id)
        arc = arc_summary["runs"].get(spec.run_id)

        if spec.method == "numeric_text":
            train_windows = int(saved["train_windows"])
            val_windows = int(saved["validation_windows"])
            plat = env_meta.get("Platform", platform.platform())
            gpu_name = gpu_fallback
            attn_impl = saved.get("feature_attention_implementation", "sdpa")
            trainable_params = int(sum(v.numel() for v in saved["state_dict"].values()))
            train_sec = float(saved.get("seconds", 0.0))
            wps = ""
            peak_gib = ""
        else:
            cfg = saved["config"]
            env0 = saved["environments"][0]
            train_windows = int(cfg["train_windows"])
            val_windows = int(cfg["validation_windows"])
            plat = env0.get("platform", "")
            gpu_name = env0.get("gpu") or gpu_fallback
            attn_impl = env0.get("attention_implementation", "sdpa")
            trainable_params = int(saved["trainable_parameters"])
            hist = saved["history"]
            train_sec = float(sum(r["train_seconds"] for r in hist))
            wps = f"{float(np.mean([r['train_windows_per_second'] for r in hist])):.2f}"
            peaks = [r["peak_cuda_bytes"] for r in hist if r.get("peak_cuda_bytes") is not None]
            peak_gib = f"{max(peaks) / (1024 ** 3):.2f}" if peaks else ""

        recalls = act["per_class_recall"]
        rows.append({
            "run_id": spec.run_id,
            "method": spec.method,
            "mode": spec.mode,
            "train_subjects": spec.train_subjects,
            "train_windows": train_windows,
            "validation_windows": val_windows,
            "test_windows": act["test_windows"],
            "patch_size": "" if spec.patch_size is None else spec.patch_size,
            "seed": spec.seed,
            "git_revision": git_rev,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "platform": plat,
            "gpu": gpu_name,
            "rocm_or_cuda": f"ROCm {rocm_ver}" if rocm_ver else "",
            "attention_implementation": attn_impl,
            "trainable_parameters": trainable_params,
            "epochs": len(saved["history"]),
            "best_epoch": int(saved["best_epoch"]),
            "validation_macro_f1": f"{float(saved['validation_macro_f1']):.6f}",
            "train_seconds_total": f"{train_sec:.2f}",
            "mean_train_windows_per_sec": wps,
            "peak_cuda_gib": peak_gib,
            "test_macro_f1": f"{act['macro_f1']:.6f}",
            "test_accuracy": f"{act['accuracy']:.6f}",
            "recall_walking": f"{recalls['WALKING']:.6f}",
            "recall_walking_upstairs": f"{recalls['WALKING_UPSTAIRS']:.6f}",
            "recall_walking_downstairs": f"{recalls['WALKING_DOWNSTAIRS']:.6f}",
            "recall_sitting": f"{recalls['SITTING']:.6f}",
            "recall_standing": f"{recalls['STANDING']:.6f}",
            "recall_laying": f"{recalls['LAYING']:.6f}",
            "subject_macro_f1_mean": f"{act['subject_macro_f1_mean']:.6f}",
            "subject_macro_f1_min": f"{act['subject_macro_f1_min']:.6f}",
            "subject_macro_f1_max": f"{act['subject_macro_f1_max']:.6f}",
            "tqa_eligible": "" if tqa is None else tqa["eligible_windows"],
            "tqa_all4_correct": "" if tqa is None else tqa["all4_correct_windows"],
            "tqa_all4_rate": "" if tqa is None else f"{tqa['all4_rate']:.6f}",
            "arc_total": "" if arc is None else arc["total"],
            "arc_correct": "" if arc is None else arc["correct"],
            "arc_accuracy": "" if arc is None else f"{arc['accuracy']:.6f}",
            "arc_changed": "" if arc is None else arc["changed"],
            "arc_change_rate": "" if arc is None else f"{arc['change_rate']:.6f}",
            "checkpoint_path": str(spec.checkpoint_path.relative_to(PROJECT_ROOT)),
        })

    tmp = output_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(output_path)
    print(f"已写入正式结果表：{output_path}（共 {len(rows)} 行）", flush=True)


def _run_all(args: argparse.Namespace) -> None:
    specs = formal_runs()
    test_windows = load_test_data()
    device = torch.device(args.device)
    eval_dir = Path(args.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    qwen, tokenizer = _load_qwen(device)
    qwen = qwen.to(device).requires_grad_(False).eval()

    print("========== [1/4] 官方测试集活动识别（40 次运行 × 2,947 窗） ==========", flush=True)
    act = evaluate_activity(specs, test_windows, qwen, tokenizer, device, args.feature_device, eval_dir)

    print("========== [2/4] 时间问答四题评分（16 个模型 × 2,947 窗 × 4 题） ==========", flush=True)
    tqa = evaluate_temporal_qa(specs, test_windows, qwen, tokenizer, device, eval_dir)

    print("========== [3/4] ARC-Easy 文本问答评分（570 题） ==========", flush=True)
    arc = evaluate_arc_easy(specs, qwen, tokenizer, device, eval_dir)

    print("========== [4/4] 提取正误案例并生成 results.csv ==========", flush=True)
    extract_case_studies(test_windows, eval_dir)
    export_results_csv(specs, act, tqa, arc, RESULTS_CSV_PATH)
    print("步骤 9 正式评估全部完成！", flush=True)


def _run_check(args: argparse.Namespace) -> None:
    """本地轻量冒烟检查：用少量测试窗和 ARC-Easy 题目验证全链路正确性。"""
    from tempfile import TemporaryDirectory

    all_specs = {s.run_id: s for s in formal_runs()}
    sample_specs = [
        all_specs["numeric-text-17-s42-bfloat16"],
        all_specs["soft-prompt-plain-17-p16-s42-bfloat16"],
        all_specs["soft-prompt-qa-17-p16-s42-bfloat16"],
        all_specs["cross-attention-17-p16-s42-bfloat16"],
    ]
    full_test = load_test_data()
    # 取前 16 个测试窗验证活动识别与时间问答
    mini_test = ActivityWindows(
        signals=full_test.signals[:16],
        labels=full_test.labels[:16],
        subject_ids=full_test.subject_ids[:16],
        window_ids=full_test.window_ids[:16],
        more_variable_half=full_test.more_variable_half[:16],
    )
    device = torch.device(args.device)
    qwen, tokenizer = _load_qwen(device)
    qwen = qwen.to(device).requires_grad_(False).eval()

    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        act = evaluate_activity(sample_specs, mini_test, qwen, tokenizer, device, args.feature_device, tmp_dir)
        tqa = evaluate_temporal_qa(sample_specs, mini_test, qwen, tokenizer, device, tmp_dir)
        arc = evaluate_arc_easy(sample_specs, qwen, tokenizer, device, tmp_dir, limit=8)
        extract_case_studies(mini_test, tmp_dir)
        export_results_csv(sample_specs, act, tqa, arc, tmp_dir / "results.csv")
        csv_lines = (tmp_dir / "results.csv").read_text(encoding="utf-8").splitlines()
        assert len(csv_lines) == 1 + len(sample_specs)
    print("本地 check 全链路冒烟验证通过（活动识别 + 时间问答四题 + ARC-Easy + results.csv）。")


def main() -> None:
    parser = argparse.ArgumentParser(description="B12 步骤 9 正式测试集评估（活动识别、时间问答与 ARC-Easy）")
    commands = parser.add_subparsers(dest="command", required=True)

    run_all = commands.add_parser("all", help="执行步骤 9 全部正式评估并输出 results.csv")
    run_all.add_argument("--device", default="cuda")
    run_all.add_argument("--feature-device", default="cuda")
    run_all.add_argument("--eval-dir", default=str(EVAL_DIR))
    run_all.set_defaults(handler=_run_all)

    check = commands.add_parser("check", help="用少量样本本地冒烟检查全部评分路径")
    check.add_argument("--device", default="mps")
    check.add_argument("--feature-device", default="cuda")
    check.set_defaults(handler=_run_check)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
