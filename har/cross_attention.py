from __future__ import annotations

import argparse
import math
import platform
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from time import perf_counter
from typing import Self

import numpy as np
import torch
import transformers
from sklearn.metrics import f1_score
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase
from transformers.masking_utils import create_causal_mask

from har.data import ACTIVITY_NAMES, DATA_DIR, load_training_data
from har.numeric_text import (
    ACTIVITY_QUESTION,
    HEAD_LEARNING_RATE,
    HEAD_WEIGHT_DECAY,
    MODEL_ID,
    MODEL_REVISION,
    TRAIN_BATCH_SIZE,
    TRAIN_EPOCHS,
    TRAIN_SEEDS,
    _save_tensor_file,
)
from har.soft_prompt import (
    CHECK_EPOCHS,
    FEATURE_DIM,
    QUESTION_SUFFIXES,
    SIGNAL_LEARNING_RATE,
    WINDOW_LENGTH,
    SignalEncoder,
    _check_subset,
    _load_qwen,
)


# 适配器接在 qwen.model.layers[23] 的输出与 layers[24] 的输入之间，下标从 0 开始。
INJECTION_LAYER = 23
CROSS_ATTENTION_HEADS = 4
CROSS_ATTENTION_HEAD_DIM = 8
CROSS_ATTENTION_DIM = CROSS_ATTENTION_HEADS * CROSS_ATTENTION_HEAD_DIM
OUTPUT_INIT_STD = 0.0025
LAYER_NORM_EPS = 1e-5
ADAMW_BETAS = (0.9, 0.999)
ADAMW_EPS = 1e-8
QWEN_CONFIG = {
    "num_hidden_layers": 28,
    "hidden_size": 1536,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
}
EXPECTED_PARAMETERS = {
    "signal_encoder.conv": 1_024,
    "cross_attention.q_proj": 49_152,
    "cross_attention.k_proj": 2_048,
    "cross_attention.v_proj": 2_048,
    "cross_attention.o_proj": 49_152,
    "activity_head": 9_222,
}
EXPECTED_FROZEN_PARAMETERS = 1_543_714_304
INSPECT_WINDOWS = ("train:348", "train:435")


def _check_qwen_config(config: PretrainedConfig) -> None:
    for key, expected in QWEN_CONFIG.items():
        if getattr(config, key) != expected:
            raise ValueError(f"Qwen 配置 {key} 应为 {expected}，收到 {getattr(config, key)}。")
    layer_types = getattr(config, "layer_types", None) or ["full_attention"] * config.num_hidden_layers
    if set(layer_types) != {"full_attention"}:
        raise ValueError(f"Qwen 各层应使用 full_attention，收到 {sorted(set(layer_types))}。")


def _valid_lengths(input_ids: Tensor, attention_mask: Tensor) -> Tensor:
    if input_ids.ndim != 2 or input_ids.shape[0] == 0 or attention_mask.shape != input_ids.shape:
        raise ValueError("input_ids 与 attention_mask 应为同形状的非空二维张量。")
    if not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
        raise ValueError("attention_mask 只应包含 0 和 1。")
    mask = attention_mask.bool()
    lengths = mask.sum(dim=-1)
    expected = torch.arange(mask.shape[1], device=mask.device) < lengths[:, None]
    if not bool((lengths > 0).all()) or not torch.equal(mask, expected):
        raise ValueError("attention_mask 必须为右侧填充，且每行至少有一个有效词元。")
    return lengths


class SignalCrossAttention(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.text_norm = nn.LayerNorm(hidden_size, eps=LAYER_NORM_EPS, elementwise_affine=False)
        self.signal_norm = nn.LayerNorm(FEATURE_DIM, eps=LAYER_NORM_EPS, elementwise_affine=False)
        # 先依次创建四个投影，再按规格重新初始化，保证同一种子得到相同的初值。
        self.q_proj = nn.Linear(hidden_size, CROSS_ATTENTION_DIM, bias=False, dtype=torch.float32)
        self.k_proj = nn.Linear(FEATURE_DIM, CROSS_ATTENTION_DIM, bias=False, dtype=torch.float32)
        self.v_proj = nn.Linear(FEATURE_DIM, CROSS_ATTENTION_DIM, bias=False, dtype=torch.float32)
        self.o_proj = nn.Linear(CROSS_ATTENTION_DIM, hidden_size, bias=False, dtype=torch.float32)
        for projection in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.xavier_uniform_(projection.weight, gain=1.0)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=OUTPUT_INIT_STD)

    @staticmethod
    def _split_heads(values: Tensor) -> Tensor:
        batch_size, length, _ = values.shape
        return values.view(batch_size, length, CROSS_ATTENTION_HEADS, CROSS_ATTENTION_HEAD_DIM).transpose(1, 2)

    def attend(self, hidden_states: Tensor, signal_features: Tensor) -> tuple[Tensor, Tensor]:
        """返回未加残差的 FP32 增量 [B,T,1536] 和注意力权重 [B,4,T,P]。"""
        batch_size, text_length, _ = hidden_states.shape
        query = self._split_heads(self.q_proj(self.text_norm(hidden_states.float())))
        signals = self.signal_norm(signal_features.float())
        key = self._split_heads(self.k_proj(signals))
        value = self._split_heads(self.v_proj(signals))
        # 每个片段都有效，权重沿片段维度归一化，不使用因果掩码。
        weights = torch.softmax(query @ key.transpose(-2, -1) / math.sqrt(CROSS_ATTENTION_HEAD_DIM), dim=-1)
        mixed = (weights @ value).transpose(1, 2).reshape(batch_size, text_length, CROSS_ATTENTION_DIM)
        return self.o_proj(mixed), weights

    def forward(self, hidden_states: Tensor, signal_features: Tensor, attention_mask: Tensor) -> Tensor:
        delta, _ = self.attend(hidden_states, signal_features)
        # 文本填充位置不加信号，残差保持原值。
        delta = delta.masked_fill(~attention_mask.bool()[..., None], 0.0)
        return (hidden_states.float() + delta).to(hidden_states.dtype)


class CrossAttentionHAR(nn.Module):
    def __init__(self, qwen: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, patch_size: int = 16) -> None:
        super().__init__()
        _check_qwen_config(qwen.config)
        self.qwen = qwen.requires_grad_(False).eval()
        hidden_size = self.qwen.config.hidden_size
        # 创建顺序决定随机初值：编码器、四个投影、活动分类层。
        self.signal_encoder = SignalEncoder(patch_size)
        self.cross_attention = SignalCrossAttention(hidden_size)
        self.activity_head = nn.Linear(hidden_size, len(ACTIVITY_NAMES), dtype=torch.float32)
        self.activity_ids: list[int] = tokenizer(ACTIVITY_QUESTION, add_special_tokens=False)["input_ids"]
        counts = self.parameter_counts()
        if counts != EXPECTED_PARAMETERS:
            raise ValueError(f"可训练参数应为 {EXPECTED_PARAMETERS}，收到 {counts}。")

    def parameter_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for name, parameter in self.named_parameters():
            if parameter.requires_grad:
                module = name.rsplit(".", 1)[0]
                counts[module] = counts.get(module, 0) + parameter.numel()
        return counts

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        self.qwen.eval()
        return self

    def encode_text(self, input_ids: Tensor, attention_mask: Tensor, signals: Tensor | None = None) -> Tensor:
        """返回最终归一化后的 BF16 隐藏状态 [B,T,1536]。"""
        _valid_lengths(input_ids, attention_mask)
        base = self.qwen.model
        if signals is None:
            return base(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True,
            ).last_hidden_state
        if len(signals) != len(input_ids):
            raise ValueError("信号与文本的批量大小应相同。")

        signal_features = self.signal_encoder(signals)
        inputs_embeds = base.embed_tokens(input_ids)
        cache_position = torch.arange(input_ids.shape[1], device=input_ids.device)
        position_ids = cache_position.unsqueeze(0)
        causal_mask = create_causal_mask(
            config=base.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=position_ids,
        )
        position_embeddings = base.rotary_emb(inputs_embeds, position_ids)
        hidden_states = inputs_embeds
        for index, layer in enumerate(base.layers[: base.config.num_hidden_layers]):
            hidden_states = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=None,
                use_cache=False,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
            if index == INJECTION_LAYER:
                hidden_states = self.cross_attention(hidden_states, signal_features, attention_mask)
        return base.norm(hidden_states)

    def _last_hidden(self, input_ids: Tensor, attention_mask: Tensor, signals: Tensor | None) -> Tensor:
        hidden = self.encode_text(input_ids, attention_mask, signals)
        rows = torch.arange(len(input_ids), device=input_ids.device)
        return hidden[rows, attention_mask.bool().sum(dim=-1) - 1]

    def forward(self, signals: Tensor) -> Tensor:
        """输入 FP32 信号 [B,128,3]，返回 FP32 活动分数 [B,6]。"""
        input_ids = torch.tensor(self.activity_ids, device=signals.device).repeat(len(signals), 1)
        attention_mask = torch.ones_like(input_ids)
        return self.activity_head(self._last_hidden(input_ids, attention_mask, signals).float())

    def language_logits(self, input_ids: Tensor, attention_mask: Tensor, signals: Tensor | None = None) -> Tensor:
        """逐行读取最后一个有效词元，返回原生 lm_head 的 FP32 分数 [B,151936]。"""
        last_hidden = self._last_hidden(input_ids, attention_mask, signals)
        return self.qwen.get_output_embeddings()(last_hidden).float()


def _optimizer(model: CrossAttentionHAR) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        [
            {
                "params": [*model.signal_encoder.parameters(), *model.cross_attention.parameters()],
                "lr": SIGNAL_LEARNING_RATE,
            },
            {"params": list(model.activity_head.parameters()), "lr": HEAD_LEARNING_RATE},
        ],
        weight_decay=HEAD_WEIGHT_DECAY,
        betas=ADAMW_BETAS,
        eps=ADAMW_EPS,
        amsgrad=False,
    )


def _expected_batch_sizes(window_count: int) -> list[int]:
    full, remainder = divmod(window_count, TRAIN_BATCH_SIZE)
    return [TRAIN_BATCH_SIZE] * full + ([remainder] if remainder else [])


@torch.no_grad()
def _validation_f1(model: CrossAttentionHAR, batches: DataLoader, device: torch.device) -> float:
    model.eval()
    labels = []
    predictions = []
    for signals, activities in batches:
        predictions.append(model(signals.to(device)).argmax(dim=1).cpu())
        labels.append(activities)
    return float(f1_score(
        torch.cat(labels).numpy(), torch.cat(predictions).numpy(),
        labels=range(len(ACTIVITY_NAMES)), average="macro", zero_division=0,
    ))


def _verify_check_run(
    model: CrossAttentionHAR, path: Path, validation_batches: DataLoader, device: torch.device,
) -> None:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected_sizes = _expected_batch_sizes(saved["config"]["train_windows"])
    for record in saved["history"]:
        if record["batch_sizes"] != expected_sizes:
            raise RuntimeError(f"第 {record['epoch']} 轮的批量应为 {expected_sizes}，收到 {record['batch_sizes']}。")
    scores = [record["validation_macro_f1"] for record in saved["history"]]
    first_best = scores.index(max(scores)) + 1
    if saved["best_epoch"] != first_best or saved["validation_macro_f1"] != max(scores):
        raise RuntimeError(f"best_epoch 应为最高分首次出现的第 {first_best} 轮，收到 {saved['best_epoch']}。")
    model.load_state_dict(saved["state_dict"], strict=False)
    recomputed = _validation_f1(model, validation_batches, device)
    if recomputed != saved["validation_macro_f1"]:
        raise RuntimeError(f"最佳权重复算的验证分数 {recomputed} 与记录 {saved['validation_macro_f1']} 不一致。")
    print(
        f"核对通过：每轮批量 {expected_sizes}，各轮验证分数 {[round(score, 6) for score in scores]}，"
        f"best_epoch 为 {first_best}，用最佳权重复算的验证集宏平均 F1 为 {recomputed:.6f}。"
    )


def _fit(
    args: argparse.Namespace, run_id: str, path: Path, model: CrossAttentionHAR, config: dict,
    train_batches: DataLoader, validation_batches: DataLoader, device: torch.device,
) -> None:
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    optimizer = _optimizer(model)
    history = []
    environments = []
    best_f1 = -1.0
    best_epoch = 0
    best_weights = {}
    if args.resume:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (
            saved["config"] != config
            or saved["latest_state_dict"].keys() != trainable.keys()
            or saved["state_dict"].keys() != trainable.keys()
        ):
            raise ValueError(f"{run_id} 的保存状态与当前配置不一致。")
        model.load_state_dict(saved["latest_state_dict"], strict=False)
        optimizer.load_state_dict(saved["optimizer"])
        train_batches.generator.set_state(saved["shuffle_state"])
        history = saved["history"]
        environments = saved["environments"]
        best_f1 = saved["validation_macro_f1"]
        best_epoch = saved["best_epoch"]
        best_weights = saved["state_dict"]

    environments.append({
        "first_epoch": len(history) + 1,
        "platform": platform.platform(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "attention_implementation": model.qwen.config._attn_implementation,
    })
    counts = model.parameter_counts()
    total = sum(counts.values())
    frozen = sum(parameter.numel() for parameter in model.qwen.parameters())
    print(f"{run_id} 使用 {device}，共有 {total:,} 个可训练参数，冻结 Qwen 的 {frozen:,} 个参数。", flush=True)

    for epoch in range(len(history) + 1, config["epochs"] + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        total_loss = 0.0
        batch_sizes = []
        for signals, labels in train_batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(signals.to(device))
            loss = F.cross_entropy(logits, labels.to(device), reduction="mean")
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"{run_id} 第 {epoch} 轮的训练损失出现非有限值。")
            loss.backward()
            optimizer.step()
            total_loss += loss_value * len(labels)
            batch_sizes.append(len(labels))

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
        train_seconds = perf_counter() - started
        score = _validation_f1(model, validation_batches, device)
        train_windows = config["train_windows"]
        record = {
            "epoch": epoch,
            "updates": len(batch_sizes),
            "batch_sizes": batch_sizes,
            "train_loss": total_loss / train_windows,
            "validation_macro_f1": score,
            "train_seconds": train_seconds,
            "train_windows_per_second": train_windows / train_seconds,
            "seconds": perf_counter() - started,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        }
        history.append(record)
        weights = {name: parameter.detach().cpu().clone() for name, parameter in trainable.items()}
        # 只在分数严格提高时替换，并列时保留较早的轮次。
        if score > best_f1:
            best_f1, best_epoch, best_weights = score, epoch, weights
        _save_tensor_file({
            "run_id": run_id,
            "config": config,
            "environments": environments,
            "parameter_counts": counts,
            "trainable_parameters": total,
            "frozen_parameters": frozen,
            "history": history,
            "best_epoch": best_epoch,
            "validation_macro_f1": best_f1,
            "state_dict": best_weights,
            "latest_state_dict": weights,
            "optimizer": optimizer.state_dict(),
            "shuffle_state": train_batches.generator.get_state(),
        }, path)
        peak = ""
        if record["peak_cuda_bytes"] is not None:
            peak = f"，CUDA 峰值显存 {record['peak_cuda_bytes'] / (1024 ** 3):.2f} GiB"
        print(
            f"第 {epoch} 轮更新 {record['updates']} 次，批量为 {batch_sizes[0]}～{batch_sizes[-1]}，"
            f"训练损失 {record['train_loss']:.4f}，验证集宏平均 F1 为 {score:.4f}，"
            f"每秒训练 {record['train_windows_per_second']:.2f} 个窗口{peak}。",
            flush=True,
        )

    print(f"{run_id} 选用第 {best_epoch} 轮，验证集宏平均 F1 为 {best_f1:.4f}。权重与记录保存在 {path}。")
    if config["check"]:
        _verify_check_run(model, path, validation_batches, device)


def _train(args: argparse.Namespace) -> None:
    data = load_training_data()
    training = data.training_subset(args.train_subjects)
    validation = data.validation
    training_set = TensorDataset(torch.from_numpy(training.signals), torch.from_numpy(training.labels))
    validation_set = TensorDataset(torch.from_numpy(validation.signals), torch.from_numpy(validation.labels))
    if args.check:
        training_set = _check_subset(training_set)
        validation_set = _check_subset(validation_set)

    train_batches = DataLoader(
        training_set, batch_size=TRAIN_BATCH_SIZE, shuffle=True, drop_last=False,
        generator=torch.Generator().manual_seed(args.seed),
    )
    validation_batches = DataLoader(validation_set, batch_size=TRAIN_BATCH_SIZE)
    config = {
        "method": "cross_attention",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "injection_after_layer": INJECTION_LAYER,
        "cross_attention_heads": CROSS_ATTENTION_HEADS,
        "cross_attention_head_dim": CROSS_ATTENTION_HEAD_DIM,
        "activity_names": list(ACTIVITY_NAMES),
        "train_subjects": list(data.train_subject_order[: args.train_subjects]),
        "validation_subjects": np.unique(validation.subject_ids).tolist(),
        "train_windows": len(training_set),
        "validation_windows": len(validation_set),
        "patch_size": args.patch_size,
        "patch_count": WINDOW_LENGTH // args.patch_size,
        "seed": args.seed,
        "epochs": CHECK_EPOCHS if args.check else TRAIN_EPOCHS,
        "batch_size": TRAIN_BATCH_SIZE,
        "model_precision": "bfloat16",
        "adapter_precision": "float32",
        "signal_learning_rate": SIGNAL_LEARNING_RATE,
        "head_learning_rate": HEAD_LEARNING_RATE,
        "weight_decay": HEAD_WEIGHT_DECAY,
        "check": args.check,
    }
    run_id = f"cross-attention-{args.train_subjects}-p{args.patch_size}-s{args.seed}-bfloat16"
    if args.check:
        run_id = f"check-{run_id}"
    path = DATA_DIR.parent / "runs" / run_id / "adapter.pt"
    device = torch.device(args.device)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / ".lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if args.resume and not path.is_file():
            raise FileNotFoundError(f"缺少续训权重 {path}。")
        if not args.resume and path.exists():
            raise FileExistsError(f"{run_id} 已保存权重。续训请使用 --resume。")
        qwen, tokenizer = _load_qwen(device)
        # 在加载 Qwen 后设定种子，在 CPU 创建适配器后再移到训练设备。
        torch.manual_seed(args.seed)
        model = CrossAttentionHAR(qwen, tokenizer, args.patch_size).to(device)
        _fit(args, run_id, path, model, config, train_batches, validation_batches, device)


@torch.no_grad()
def _check_layer_position(
    model: CrossAttentionHAR, input_ids: Tensor, attention_mask: Tensor, signals: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """用临时钩子在原生解码层后接入适配器，与 encode_text 逐项比较。"""
    model.eval()
    signal_features = model.signal_encoder(signals)
    captured = {}

    def add_signal(layer: nn.Module, inputs: tuple, hidden_states: Tensor) -> Tensor:
        captured["before"] = hidden_states
        captured["after"] = model.cross_attention(hidden_states, signal_features, attention_mask)
        return captured["after"]

    base = model.qwen.model
    with base.layers[INJECTION_LAYER].register_forward_hook(add_signal):
        reference = base(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True,
        ).last_hidden_state
    observed = model.encode_text(input_ids, attention_mask, signals)
    torch.testing.assert_close(observed, reference, rtol=0, atol=0)
    return captured["before"], captured["after"], signal_features


@torch.no_grad()
def _native_language_logits(qwen: PreTrainedModel, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
    hidden = qwen.model(
        input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True,
    ).last_hidden_state
    rows = torch.arange(len(input_ids), device=input_ids.device)
    return qwen.get_output_embeddings()(hidden[rows, attention_mask.sum(dim=-1) - 1]).float()


def _inspect(args: argparse.Namespace) -> None:
    training = load_training_data().train
    positions = {window_id: index for index, window_id in enumerate(training.window_ids.tolist())}
    indices = [positions[window_id] for window_id in INSPECT_WINDOWS]
    device = torch.device(args.device)
    signals = torch.from_numpy(training.signals[indices]).to(device)
    labels = torch.from_numpy(training.labels[indices]).to(device)
    qwen, tokenizer = _load_qwen(device)
    torch.manual_seed(42)
    model = CrossAttentionHAR(qwen, tokenizer, args.patch_size).to(device)
    patch_count = WINDOW_LENGTH // args.patch_size

    # 1. 形状、读取位置和参数表。
    activity_ids = model.activity_ids
    if len(activity_ids) != 8 or activity_ids[-1] != 30 or tokenizer.decode(activity_ids[:1]) != "Which":
        raise RuntimeError(f"活动问题应有 8 个词元并以 ? 结束，收到 {activity_ids}。")
    question_ids = torch.tensor([activity_ids], device=device)
    question_mask = torch.ones_like(question_ids)
    single = signals[:1]
    before, _, features = _check_layer_position(model, question_ids, question_mask, single)
    if list(features.shape) != [1, patch_count, FEATURE_DIM]:
        raise RuntimeError(f"片段形状应为 [1,{patch_count},{FEATURE_DIM}]，收到 {list(features.shape)}。")
    with torch.no_grad():
        _, weights = model.cross_attention.attend(before, features)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)))
    counts = model.parameter_counts()
    frozen = sum(parameter.numel() for parameter in model.qwen.parameters())
    if frozen != EXPECTED_FROZEN_PARAMETERS:
        raise RuntimeError(f"冻结参数应为 {EXPECTED_FROZEN_PARAMETERS:,}，收到 {frozen:,}。")

    # 2. 层位、填充位置和信号交换。
    texts = [ACTIVITY_QUESTION, ACTIVITY_QUESTION + QUESTION_SUFFIXES["greater"]]
    batch = tokenizer(texts, add_special_tokens=False, padding=True, truncation=False, return_tensors="pt")
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    lengths = attention_mask.sum(dim=-1).tolist()
    if lengths != [8, 27]:
        raise RuntimeError(f"两段文本应有 8 和 27 个有效词元，收到 {lengths}。")
    hidden_before, hidden_after, _ = _check_layer_position(model, input_ids, attention_mask, signals)
    valid = attention_mask.bool()
    if not torch.equal(hidden_after[~valid], hidden_before[~valid]):
        raise RuntimeError("填充位置的残差应保持原值。")
    changed_values = int((hidden_after != hidden_before)[valid].sum())
    with torch.no_grad():
        original = model.encode_text(input_ids, attention_mask, signals)
        swapped = model.encode_text(input_ids, attention_mask, signals.flip(0))
    swap_differences = []
    for row in range(len(texts)):
        difference = (original[row, valid[row]].float() - swapped[row, valid[row]].float()).abs().max().item()
        if difference == 0:
            raise RuntimeError(f"第 {row + 1} 行交换信号后有效隐藏向量应发生变化。")
        swap_differences.append(difference)

    # 3. 纯文本输出与原生 Qwen 一致，接入信号后随信号变化。
    reference = _native_language_logits(model.qwen, input_ids, attention_mask)
    with torch.no_grad():
        text_first = model.language_logits(input_ids, attention_mask)
        with_signal = model.language_logits(input_ids, attention_mask, signals)
        text_second = model.language_logits(input_ids, attention_mask)
    for scores in (text_first, text_second):
        torch.testing.assert_close(scores, reference, rtol=0, atol=0)
    if with_signal.shape != reference.shape or not with_signal.isfinite().all():
        raise RuntimeError("接入信号后的语言分数应与纯文本形状相同且有限。")
    signal_shift = (with_signal - reference).abs().max().item()
    if signal_shift == 0:
        raise RuntimeError("接入真实信号后的语言分数应发生变化。")

    # 4. 活动损失的梯度、冻结状态和一次参数更新。
    model.train()
    optimizer = _optimizer(model)
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    optimized = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if len(optimized) != len({id(parameter) for parameter in optimized}) or {
        id(parameter) for parameter in optimized
    } != {id(parameter) for parameter in trainable.values()}:
        raise RuntimeError("优化器中的参数应与全部可训练参数一一对应。")
    activity_logits = model(single)
    if list(activity_logits.shape) != [1, len(ACTIVITY_NAMES)] or not activity_logits.isfinite().all():
        raise RuntimeError("活动分数应为有限的 [1,6]。")
    loss = F.cross_entropy(activity_logits, labels[:1])
    loss.backward()
    gradient_norms = {}
    for name, parameter in trainable.items():
        if parameter.grad is None or not parameter.grad.isfinite().all():
            raise RuntimeError(f"{name} 应收到有限梯度。")
        gradient_norms[name] = parameter.grad.norm().item()
        if gradient_norms[name] == 0:
            raise RuntimeError(f"{name} 的梯度范数应大于零。")
    if any(module.training for module in model.qwen.modules()):
        raise RuntimeError("model.train() 后 Qwen 的所有模块应保持评估模式。")
    if any(parameter.requires_grad or parameter.grad is not None for parameter in model.qwen.parameters()):
        raise RuntimeError("Qwen 参数应满足 requires_grad=False 且 grad 为空。")
    adapter_before = {name: parameter.detach().clone() for name, parameter in trainable.items()}
    qwen_versions = [parameter._version for parameter in model.qwen.parameters()]
    optimizer.step()
    unchanged = [name for name, parameter in trainable.items() if torch.equal(parameter, adapter_before[name])]
    if unchanged:
        raise RuntimeError(f"一次 AdamW 更新后这些适配器权重未变化：{unchanged}。")
    if [parameter._version for parameter in model.qwen.parameters()] != qwen_versions:
        raise RuntimeError("AdamW 更新不应修改 Qwen 参数。")
    with torch.no_grad():
        model.eval()
        text_after_update = model.language_logits(input_ids, attention_mask)
    torch.testing.assert_close(text_after_update, reference, rtol=0, atol=0)

    activity = int(training.labels[indices[0]])
    sample_points = ["(" + ", ".join(f"{value:.3f}" for value in point) + ")" for point in training.signals[indices[0]][[0, 15, 127]]]
    print(
        f"{INSPECT_WINDOWS[0]} 属于受试者 {training.subject_ids[indices[0]]}，"
        f"活动标签为 {activity}（{ACTIVITY_NAMES[activity]}）。Qwen 使用 {device}、bfloat16 和 "
        f"{model.qwen.config._attn_implementation}。"
    )
    print(f"第 1、16 和 128 个采样点分别为 {'、'.join(sample_points)} g。")
    print(
        f"片段长度 {args.patch_size}，片段形状 {list(features.shape)}，"
        f"活动问题 {len(activity_ids)} 个词元，末词元编号 {activity_ids[-1]}，交叉注意力权重形状 {list(weights.shape)}。"
    )
    table = "，".join(f"{name} {count:,}" for name, count in counts.items())
    print(f"可训练参数：{table}，合计 {sum(counts.values()):,}。冻结 Qwen 参数 {frozen:,}。")
    print(
        f"接在 layers[{INJECTION_LAYER}] 之后：单窗和两行批量的原生钩子对照最大绝对差均为 0。"
        f"8 和 27 词元的批量中，填充位置残差为零，有效位置有 {changed_values:,} 个数值发生变化。"
    )
    print(
        "交换 train:348 与 train:435 后，两行有效隐藏向量的最大绝对差分别为 "
        f"{swap_differences[0]:.6g} 和 {swap_differences[1]:.6g}。"
    )
    print(
        f"纯文本两次前向及一次更新后的全词表分数均与原生 Qwen 逐项相等，形状 {list(reference.shape)}。"
        f"接入信号后分数最大绝对变化为 {signal_shift:.6g}。"
    )
    scores = ", ".join(f"{value:.4f}" for value in activity_logits.detach().cpu()[0].tolist())
    print(f"读取下标 {int(question_mask.sum()) - 1} 的 ?，首次更新前的活动分数为 [{scores}]，交叉熵为 {loss.item():.6f}。")
    projection_norms = "、".join(
        f"{gradient_norms[f'cross_attention.{name}.weight']:.5f}" for name in ("q_proj", "k_proj", "v_proj", "o_proj")
    )
    print(
        f"四个投影的梯度范数依次为 {projection_norms}；卷积 {gradient_norms['signal_encoder.conv.weight']:.5f}，"
        f"分类层 {gradient_norms['activity_head.weight']:.5f}。"
        "Qwen 保持评估模式且梯度为空，一次 AdamW 更新只改变适配器权重。"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="B12 交叉注意力活动识别适配器")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="训练交叉注意力适配器与活动分类层")
    train.add_argument("--train-subjects", type=int, required=True)
    train.add_argument("--seed", type=int, choices=TRAIN_SEEDS, required=True)
    train.add_argument("--patch-size", type=int, choices=(8, 16), default=16)
    train.add_argument("--device", default="cuda")
    train.add_argument("--check", action="store_true", help="用少量真实窗口检查训练、选模及权重保存")
    train.add_argument("--resume", action="store_true", help="从同一运行编号最近保存的轮次继续")
    train.set_defaults(handler=_train)

    inspect = commands.add_parser("inspect", help="验证接入层位、梯度和纯文本输出")
    inspect.add_argument("--patch-size", type=int, choices=(8, 16), default=16)
    inspect.add_argument("--device", default="mps")
    inspect.set_defaults(handler=_inspect)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
