from __future__ import annotations

import argparse
import math
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from time import perf_counter
from typing import Literal, Self

import numpy as np
import torch
import transformers
from sklearn.metrics import f1_score
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from har.data import (
    ACTIVITY_NAMES,
    CHANNELS,
    DATA_DIR,
    HALF_LENGTH,
    TIED_HALVES,
    load_training_data,
)
from har.numeric_text import (
    ACTIVITY_QUESTION,
    HEAD_LEARNING_RATE,
    HEAD_WEIGHT_DECAY,
    MODEL_ID,
    MODEL_REVISION,
    TRAIN_BATCH_SIZE,
    TRAIN_EPOCHS,
    TRAIN_SEEDS,
    _attention_implementation,
    _save_tensor_file,
)


WINDOW_LENGTH = 2 * HALF_LENGTH
FEATURE_DIM = 64
MODES = ("plain", "qa", "binary")
QuestionKind = Literal["greater", "lower"]
QUESTION_KINDS: tuple[QuestionKind, ...] = ("greater", "lower")
QUESTION_SUFFIXES = {
    kind: f"\nWhich half has {kind} acceleration variability?\nA. First half\nB. Second half\nAnswer:"
    for kind in QUESTION_KINDS
}
ANSWERS = (" A", " B")
SIGNAL_LEARNING_RATE = 0.0003
AUXILIARY_WEIGHT = 0.5
CHECK_WINDOWS = TRAIN_BATCH_SIZE + 1
CHECK_EPOCHS = 2


class SignalEncoder(nn.Module):
    def __init__(self, patch_size: int = 16) -> None:
        super().__init__()
        if patch_size <= 0 or WINDOW_LENGTH % patch_size:
            raise ValueError(f"片段长度必须是 {WINDOW_LENGTH} 的正整数因数。")
        self.patch_count = WINDOW_LENGTH // patch_size
        self.conv = nn.Conv1d(
            len(CHANNELS), FEATURE_DIM, kernel_size=5, stride=1, padding=2,
            padding_mode="replicate", dtype=torch.float32,
        )
        self.pool = nn.AvgPool1d(kernel_size=patch_size, stride=patch_size)

        centers = torch.arange(self.patch_count, dtype=torch.float32) * patch_size
        centers = centers + (patch_size - 1) / 2
        scales = 10_000 ** (torch.arange(0, FEATURE_DIM, 2, dtype=torch.float32) / FEATURE_DIM)
        angles = centers[:, None] / scales
        positions = torch.empty(self.patch_count, FEATURE_DIM, dtype=torch.float32)
        positions[:, 0::2] = angles.sin()
        positions[:, 1::2] = angles.cos()
        self.register_buffer("position_encoding", positions, persistent=False)

    def forward(self, signals: Tensor) -> Tensor:
        if signals.ndim != 3 or signals.shape[1:] != (WINDOW_LENGTH, len(CHANNELS)):
            raise ValueError(f"信号形状应为 [N,{WINDOW_LENGTH},{len(CHANNELS)}]。")
        features = F.gelu(self.conv(signals.transpose(1, 2)))
        return self.pool(features).transpose(1, 2) + self.position_encoding


@dataclass(frozen=True)
class SoftPromptOutput:
    activity_logits: Tensor
    qa_rows: Tensor | None = None
    ab_logits: Tensor | None = None
    binary_logits: Tensor | None = None


class SoftPromptHAR(nn.Module):
    def __init__(
        self,
        qwen: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        mode: str,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"训练配置应为 {MODES}，收到 {mode!r}。")
        self.mode = mode
        self.qwen = qwen.requires_grad_(False).eval()
        self.signal_encoder = SignalEncoder(patch_size)
        hidden_size = self.qwen.config.hidden_size
        self.projection = nn.Linear(FEATURE_DIM, hidden_size, dtype=torch.float32)
        nn.init.normal_(self.projection.weight, mean=0, std=0.0025)
        nn.init.zeros_(self.projection.bias)
        self.activity_head = nn.Linear(hidden_size, len(ACTIVITY_NAMES), dtype=torch.float32)
        self.binary_head = None
        if mode == "binary":
            self.binary_head = nn.Linear(hidden_size, 1, dtype=torch.float32)

        # 分别分词，让追加后缀前后的活动问题保持相同的词元。
        activity, greater, lower, answer_a, answer_b = tokenizer(
            [ACTIVITY_QUESTION, *QUESTION_SUFFIXES.values(), *ANSWERS],
            add_special_tokens=False,
        )["input_ids"]
        (answer_a_id,), (answer_b_id,) = answer_a, answer_b
        self.text_ids = {None: activity, "greater": activity + greater, "lower": activity + lower}
        self.pad_token_id = tokenizer.pad_token_id
        self.max_text_length = max(map(len, self.text_ids.values()))
        self.activity_position = self.signal_encoder.patch_count + len(activity) - 1
        self.register_buffer(
            "answer_token_ids", torch.tensor([answer_a_id, answer_b_id]), persistent=False,
        )

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        self.qwen.eval()
        return self

    def project_signals(self, signals: Tensor) -> Tensor:
        encoded = self.signal_encoder(signals)
        dtype = self.qwen.get_input_embeddings().weight.dtype
        return self.projection(encoded).to(dtype=dtype)

    def forward(
        self, signals: Tensor, question_kind: Sequence[QuestionKind | None] | None = None,
    ) -> SoftPromptOutput:
        prompts = self.project_signals(signals)
        batch_size, patch_count, _ = prompts.shape
        if question_kind is None:
            question_kind = (None,) * batch_size
        if len(question_kind) != batch_size:
            raise ValueError("每个窗口需要对应一个问法或 None。")

        device = prompts.device
        sequences = [self.text_ids[kind] for kind in question_kind]
        text_lengths = [len(ids) for ids in sequences]
        # MPS 使用固定宽度的右侧填充，使同一活动前缀使用相同形状的 BF16 运算。
        padded_length = self.max_text_length if device.type == "mps" else max(text_lengths)
        input_ids = torch.tensor(
            [ids + [self.pad_token_id] * (padded_length - len(ids)) for ids in sequences],
            device=device,
        )
        valid_lengths = torch.tensor(text_lengths, device=device) + patch_count
        text_embeds = self.qwen.get_input_embeddings()(input_ids)
        inputs_embeds = torch.cat((prompts, text_embeds), dim=1)
        attention_mask = torch.arange(inputs_embeds.shape[1], device=device) < valid_lengths[:, None]
        hidden = self.qwen.base_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state

        activity_hidden = hidden[:, self.activity_position].float()
        activity_logits = self.activity_head(activity_hidden)
        binary_logits = None
        if self.binary_head is not None:
            binary_logits = self.binary_head(activity_hidden).squeeze(-1)

        question_rows = [row for row, kind in enumerate(question_kind) if kind is not None]
        if not question_rows:
            return SoftPromptOutput(activity_logits, binary_logits=binary_logits)

        qa_rows = torch.tensor(question_rows, device=device)
        answer_hidden = hidden[qa_rows, valid_lengths[qa_rows] - 1]
        answer_weights = self.qwen.get_output_embeddings().weight.index_select(0, self.answer_token_ids)
        ab_logits = F.linear(answer_hidden, answer_weights)
        return SoftPromptOutput(activity_logits, qa_rows, ab_logits, binary_logits)


def _load_qwen(device: torch.device) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, padding_side="right")
    qwen = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16,
        attn_implementation=_attention_implementation(device, "bfloat16"),
        use_safetensors=True,
    )
    return qwen, tokenizer


def _qa_supervision(
    more_variable_half: Tensor, window_rows: Tensor, epoch: int,
) -> tuple[list[QuestionKind | None], Tensor]:
    questions = []
    targets = []
    for half, row in zip(more_variable_half.tolist(), window_rows.tolist(), strict=True):
        if half == TIED_HALVES:
            questions.append(None)
            continue
        lower = (row + epoch - 1) % 2
        questions.append(QUESTION_KINDS[lower])
        targets.append(1 - half if lower else half)
    return questions, torch.tensor(targets, dtype=torch.long)


def _qa_loss(output: SoftPromptOutput, targets: Tensor) -> Tensor | None:
    if output.ab_logits is None:
        return None
    return F.cross_entropy(output.ab_logits.float(), targets.to(output.ab_logits.device))


def _training_loss(
    model: SoftPromptHAR, signals: Tensor, labels: Tensor, halves: Tensor, rows: Tensor, epoch: int,
) -> Tensor:
    auxiliary = None
    if model.mode == "qa":
        questions, targets = _qa_supervision(halves, rows, epoch)
        output = model(signals, questions)
        auxiliary = _qa_loss(output, targets)
    else:
        output = model(signals)
        if output.binary_logits is not None:
            eligible = (halves != TIED_HALVES).nonzero(as_tuple=True)[0]
            if len(eligible):
                scores = output.binary_logits[eligible.to(signals.device)].float()
                targets = (halves[eligible] == 0).to(device=signals.device, dtype=torch.float32)
                auxiliary = F.binary_cross_entropy_with_logits(scores, targets)

    activity = F.cross_entropy(output.activity_logits.float(), labels.to(signals.device))
    return activity if auxiliary is None else activity + AUXILIARY_WEIGHT * auxiliary


@torch.no_grad()
def _validation_f1(model: SoftPromptHAR, batches: DataLoader, device: torch.device) -> float:
    model.eval()
    labels = []
    predictions = []
    for signals, activities in batches:
        predictions.append(model(signals.to(device)).activity_logits.argmax(dim=1).cpu())
        labels.append(activities)
    return float(f1_score(
        torch.cat(labels).numpy(), torch.cat(predictions).numpy(),
        labels=range(len(ACTIVITY_NAMES)), average="macro", zero_division=0,
    ))


def _check_subset(dataset: TensorDataset) -> Subset:
    indices = np.linspace(0, len(dataset) - 1, num=CHECK_WINDOWS, dtype=np.int64).tolist()
    return Subset(dataset, indices)


def _fit(
    args: argparse.Namespace, run_id: str, path: Path, model: SoftPromptHAR, config: dict,
    train_batches: DataLoader, validation_batches: DataLoader, device: torch.device,
) -> None:
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    heads = list(model.activity_head.parameters())
    if model.binary_head is not None:
        heads.extend(model.binary_head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [*model.signal_encoder.parameters(), *model.projection.parameters()],
                "lr": SIGNAL_LEARNING_RATE,
            },
            {"params": heads, "lr": HEAD_LEARNING_RATE},
        ],
        weight_decay=HEAD_WEIGHT_DECAY,
    )

    history = []
    environments = []
    best_f1 = -1.0
    best_epoch = 0
    best_weights = {}
    if args.resume:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["config"] != config or saved["latest_state_dict"].keys() != trainable.keys():
            raise ValueError(f"{run_id} 的保存状态与当前配置不一致。")
        model.load_state_dict(saved["latest_state_dict"], strict=False)
        optimizer.load_state_dict(saved["optimizer"])
        train_batches.generator.set_state(saved["shuffle_state"])
        history = saved["history"]
        environments = saved["environments"]
        best_f1 = saved["validation_macro_f1"]
        best_epoch = saved["best_epoch"]
        best_weights = saved["state_dict"]

    environment = {
        "first_epoch": len(history) + 1,
        "platform": platform.platform(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "attention_implementation": model.qwen.config._attn_implementation,
    }
    environments.append(environment)
    count = sum(parameter.numel() for parameter in trainable.values())
    print(f"{run_id} 使用 {device}，共有 {count:,} 个可训练参数。", flush=True)

    for epoch in range(len(history) + 1, config["epochs"] + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        total_loss = 0.0
        for signals, labels, halves, rows in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = _training_loss(model, signals.to(device), labels, halves, rows, epoch)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"{run_id} 第 {epoch} 轮的训练损失出现非有限值。")
            loss.backward()
            optimizer.step()
            total_loss += loss_value * len(labels)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
        train_seconds = perf_counter() - started
        score = _validation_f1(model, validation_batches, device)
        train_windows = config["train_windows"]
        record = {
            "epoch": epoch,
            "updates": len(train_batches),
            "train_loss": total_loss / train_windows,
            "validation_macro_f1": score,
            "train_seconds": train_seconds,
            "train_windows_per_second": train_windows / train_seconds,
            "seconds": perf_counter() - started,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        }
        history.append(record)
        weights = {name: parameter.detach().cpu().clone() for name, parameter in trainable.items()}
        if score > best_f1:
            best_f1, best_epoch, best_weights = score, epoch, weights
        _save_tensor_file({
            "run_id": run_id,
            "config": config,
            "environments": environments,
            "trainable_parameters": count,
            "history": history,
            "best_epoch": best_epoch,
            "validation_macro_f1": best_f1,
            "state_dict": best_weights,
            "latest_state_dict": weights,
            "optimizer": optimizer.state_dict(),
            "shuffle_state": train_batches.generator.get_state(),
        }, path)
        print(
            f"第 {epoch} 轮更新 {record['updates']} 次，训练损失 {record['train_loss']:.4f}，"
            f"验证集宏平均 F1 为 {score:.4f}，每秒训练 {record['train_windows_per_second']:.2f} 个窗口。",
            flush=True,
        )

    print(
        f"{run_id} 选用第 {best_epoch} 轮，验证集宏平均 F1 为 {best_f1:.4f}。"
        f"权重与记录保存在 {path}。"
    )


def _train(args: argparse.Namespace) -> None:
    data = load_training_data()
    training = data.training_subset(args.train_subjects)
    validation = data.validation
    training_set = TensorDataset(
        torch.from_numpy(training.signals),
        torch.from_numpy(training.labels),
        torch.from_numpy(training.more_variable_half),
        torch.tensor([int(window_id.rsplit(":", 1)[1]) for window_id in training.window_ids]),
    )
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
        "mode": args.mode,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "activity_names": list(ACTIVITY_NAMES),
        "train_subjects": list(data.train_subject_order[:args.train_subjects]),
        "validation_subjects": np.unique(validation.subject_ids).tolist(),
        "train_windows": len(training_set),
        "validation_windows": len(validation_set),
        "patch_size": args.patch_size,
        "seed": args.seed,
        "epochs": CHECK_EPOCHS if args.check else TRAIN_EPOCHS,
        "batch_size": TRAIN_BATCH_SIZE,
        "model_precision": "bfloat16",
        "adapter_precision": "float32",
        "signal_learning_rate": SIGNAL_LEARNING_RATE,
        "head_learning_rate": HEAD_LEARNING_RATE,
        "weight_decay": HEAD_WEIGHT_DECAY,
        "auxiliary_weight": 0.0 if args.mode == "plain" else AUXILIARY_WEIGHT,
        "check": args.check,
    }
    run_id = f"soft-prompt-{args.mode}-{args.train_subjects}-p{args.patch_size}-s{args.seed}-bfloat16"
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
        # 在加载 Qwen 后设定种子，三种配置共用相同的初始参数和打乱顺序。
        torch.manual_seed(args.seed)
        model = SoftPromptHAR(qwen, tokenizer, args.mode, args.patch_size).to(device)
        _fit(args, run_id, path, model, config, train_batches, validation_batches, device)


def _inspect(args: argparse.Namespace) -> None:
    training = load_training_data().train
    index = int(np.flatnonzero(training.window_ids == "train:348")[0])
    window = training.signals[index]
    device = torch.device(args.device)
    signals = torch.from_numpy(window[None]).to(device)
    halves = torch.from_numpy(training.more_variable_half[index:index + 1])
    rows = torch.tensor([int(training.window_ids[index].rsplit(":", 1)[1])])
    qwen, tokenizer = _load_qwen(device)
    torch.manual_seed(42)
    model = SoftPromptHAR(qwen, tokenizer, args.mode, args.patch_size).to(device).train()
    questions, targets = _qa_supervision(halves, rows, 1)
    next_questions, next_targets = _qa_supervision(halves, rows, 2)

    activity_ids = model.text_ids[None]
    answer_ids = model.answer_token_ids.tolist()
    for kind, suffix in QUESTION_SUFFIXES.items():
        suffix_ids = model.text_ids[kind][len(activity_ids):]
        for answer, answer_id in zip(ANSWERS, answer_ids, strict=True):
            if tokenizer.encode(suffix + answer, add_special_tokens=False) != suffix_ids + [answer_id]:
                raise ValueError("问答答案应对应一个独立词元。")

    with torch.no_grad():
        prompt_shape = list(model.project_signals(signals).shape)
        activity_only = model(signals).activity_logits.cpu()
        activity_with_lower = model(signals, next_questions).activity_logits.cpu()
    output = model(signals, questions)
    activity_with_question = output.activity_logits.detach().cpu()
    differences = []
    for scores in (activity_with_question, activity_with_lower):
        torch.testing.assert_close(activity_only, scores, atol=0.02, rtol=0.02)
        differences.append((activity_only - scores).abs().max().item())
    if output.ab_logits is None or output.qa_rows is None or output.qa_rows.tolist() != [0]:
        raise RuntimeError("问答输出应对应当前窗口。")
    auxiliary = _qa_loss(output, targets)
    auxiliary.backward()

    norms = {}
    checked_weights = {"conv": model.signal_encoder.conv.weight, "projection": model.projection.weight}
    for name, parameter in checked_weights.items():
        if parameter.grad is None or not parameter.grad.isfinite().all():
            raise RuntimeError(f"{name} 权重应收到有限梯度。")
        norms[name] = parameter.grad.norm().item()
        if norms[name] == 0:
            raise RuntimeError(f"{name} 权重的梯度应为非零。")
    if model.qwen.training or any(parameter.grad is not None for parameter in model.qwen.parameters()):
        raise RuntimeError("Qwen 应保持评估模式，且参数的梯度应为空。")

    activity = int(training.labels[index])
    variances = window.astype(np.float64).reshape(2, HALF_LENGTH, len(CHANNELS)).var(axis=1).sum(axis=1)
    count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    greater_position = prompt_shape[1] + len(model.text_ids["greater"]) - 1
    lower_position = prompt_shape[1] + len(model.text_ids["lower"]) - 1
    print(
        f"{training.window_ids[index]} 属于受试者 {training.subject_ids[index]}，"
        f"活动标签为 {activity}（{ACTIVITY_NAMES[activity]}）。"
    )
    sample_points = [
        "(" + ", ".join(f"{value:.3f}" for value in point) + ")" for point in window[[0, 15, 127]]
    ]
    print(f"第 1、16 和 128 个采样点分别为 {'、'.join(sample_points)} g。")
    print(
        f"原始信号形状 {list(window.shape)}，软提示形状 {prompt_shape}，"
        f"{args.mode} 有 {count:,} 个可训练参数。"
    )
    print(
        f"活动读取下标 {model.activity_position}，词元编号 {activity_ids[-1]}，"
        f"输出形状 {list(output.activity_logits.shape)}。"
    )
    print(
        f"问答读取下标 {greater_position}（greater）和 {lower_position}（lower），"
        f"词元编号 {model.text_ids['greater'][-1]}，A/B 词元编号 {answer_ids}，输出形状 {list(output.ab_logits.shape)}。"
    )
    print(f"前后半段方差之和分别为 {variances[0]:.8f} g² 和 {variances[1]:.8f} g²。")
    print(
        f"第 1 轮 {questions[0]} 的目标为 {ANSWERS[targets.item()].strip()}，"
        f"第 2 轮 {next_questions[0]} 的目标为 {ANSWERS[next_targets.item()].strip()}。"
    )
    if output.binary_logits is not None:
        print(
            f"普通二分类读取下标 {model.activity_position}，"
            f"输出形状 {list(output.binary_logits.shape)}，目标为 {int(halves.item() == 0)}。"
        )
    print(f"追加两种后缀前后的活动分数最大绝对差为 {max(differences):.6g}。")
    print(
        f"仅用问答损失 {auxiliary.item():.6f} 反向传播，卷积和投影权重的梯度范数分别为 "
        f"{norms['conv']:.6g} 和 {norms['projection']:.6g}，Qwen 参数的梯度为空。"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="B12 软提示活动识别与辅助训练")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="训练软提示适配器与对应的分类层")
    train.add_argument("--mode", choices=MODES, required=True)
    train.add_argument("--train-subjects", type=int, required=True)
    train.add_argument("--seed", type=int, choices=TRAIN_SEEDS, required=True)
    train.add_argument("--patch-size", type=int, choices=(8, 16), default=16)
    train.add_argument("--device", default="cuda")
    train.add_argument("--check", action="store_true", help="用少量真实窗口检查训练、验证及权重保存")
    train.add_argument("--resume", action="store_true", help="从同一运行编号最近保存的轮次继续")
    train.set_defaults(handler=_train)

    inspect = commands.add_parser("inspect", help="验证 train:348 的读取位置及问答梯度")
    inspect.add_argument("--mode", choices=MODES, default="qa")
    inspect.add_argument("--patch-size", type=int, choices=(8, 16), default=16)
    inspect.add_argument("--device", default="mps")
    inspect.set_defaults(handler=_inspect)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
