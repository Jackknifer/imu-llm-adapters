from __future__ import annotations

import argparse
import json
from hashlib import blake2s
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.metrics import f1_score
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer, BatchEncoding, PreTrainedTokenizerBase

from har.data import (
    ACTIVITY_NAMES,
    ARCHIVE_PATH,
    DATA_DIR,
    ActivityWindows,
    load_test_data,
    load_training_data,
)


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
READINGS_HEADER = "Accelerometer readings in g (x,y,z), one row per sample:"
ACTIVITY_QUESTION = "Which activity does this accelerometer window show?"
PROMPT_FORMAT = "xyz-3-decimals-v1"
PRECISIONS = {"bfloat16": torch.bfloat16, "float32": torch.float32}
TRAIN_BATCH_SIZE = 32
TRAIN_EPOCHS = 8
TRAIN_SEEDS = (42, 43)
HEAD_LEARNING_RATE = 0.001
HEAD_WEIGHT_DECAY = 0.01


def window_prompt(signal: NDArray[np.float32]) -> str:
    rows = "\n".join(f"{x:.3f},{y:.3f},{z:.3f}" for x, y, z in signal)
    return f"{READINGS_HEADER}\n{rows}\n{ACTIVITY_QUESTION}"


def _attention_implementation(device: torch.device, precision: str) -> str:
    return "eager" if device.type == "mps" and precision == "bfloat16" else "sdpa"


def _load_encoder(
    device: torch.device,
    precision: str,
) -> tuple[PreTrainedTokenizerBase, nn.Module]:
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        padding_side="right",
    )
    encoder = AutoModel.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=PRECISIONS[precision],
        attn_implementation=_attention_implementation(device, precision),
        use_safetensors=True,
    )
    encoder.requires_grad_(False).eval()
    return tokenizer, encoder.to(device)


def _tokenize(tokenizer: PreTrainedTokenizerBase, prompts: list[str]) -> BatchEncoding:
    return tokenizer(
        prompts,
        add_special_tokens=False,
        padding=True,
        truncation=False,
        return_tensors="pt",
    )


@torch.no_grad()
def _question_features(encoder: nn.Module, inputs: BatchEncoding, device: torch.device) -> Tensor:
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    # 数值文本按右侧填充，最后一个有效词元是活动问题的末尾。
    last_positions = attention_mask.sum(dim=1) - 1
    hidden = encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    ).last_hidden_state
    batch_indices = torch.arange(len(input_ids), device=device)
    return hidden[batch_indices, last_positions].to(device="cpu", dtype=torch.float32)


def _feature_path(split: str, precision: str, device: torch.device) -> Path:
    with ZipFile(ARCHIVE_PATH) as archive:
        archive_version = [
            (member.filename, member.file_size, member.CRC) for member in archive.infolist()
        ]
    sources = {
        "archive": archive_version,
        "subject_split": json.loads((DATA_DIR / "subjects.json").read_text(encoding="utf-8")),
        "split": split,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "header": READINGS_HEADER,
        "question": ACTIVITY_QUESTION,
        "format": PROMPT_FORMAT,
        "precision": precision,
        "device_type": device.type,
        "attention_implementation": _attention_implementation(device, precision),
    }
    # 仅用版本和格式元数据命名缓存。
    cache_key = blake2s(json.dumps(sources, sort_keys=True).encode(), digest_size=12).hexdigest()
    return DATA_DIR / "cache" / f"numeric-text-{split}-{cache_key}.pt"


def _save_tensor_file(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging_dir:
        pending = Path(staging_dir) / path.name
        torch.save(payload, pending)
        pending.replace(path)


def _extract_split(
    windows: ActivityWindows,
    tokenizer: PreTrainedTokenizerBase,
    encoder: nn.Module,
    device: torch.device,
    batch_size: int,
    precision: str,
) -> dict:
    features = []
    token_counts = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    for start in range(0, len(windows), batch_size):
        prompt_batch = [window_prompt(signal) for signal in windows.signals[start : start + batch_size]]
        inputs = _tokenize(tokenizer, prompt_batch)
        token_counts.append(inputs["attention_mask"].sum(dim=1))
        features.append(_question_features(encoder, inputs, device))

    return {
        "window_ids": windows.window_ids.tolist(),
        "features": torch.cat(features),
        "token_counts": torch.cat(token_counts),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "prompt_format": PROMPT_FORMAT,
        "precision": precision,
        "device": str(device),
        "attention_implementation": _attention_implementation(device, precision),
        "batch_size": batch_size,
        "seconds": perf_counter() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }


def _extract(args: argparse.Namespace) -> None:
    if args.batch_size < 1:
        raise ValueError("特征提取的批量大小必须大于零。")
    if args.split == "test":
        splits = (("test", load_test_data()),)
    else:
        data = load_training_data()
        splits = (("train", data.train), ("validation", data.validation))

    device = torch.device(args.device)
    encoder = None
    for split, windows in splits:
        path = _feature_path(split, args.precision, device)
        if path.is_file():
            print(f"{split} 复用已有特征 {path}", flush=True)
            continue
        if encoder is None:
            tokenizer, encoder = _load_encoder(device, args.precision)
        print(f"{split} 开始提取 {len(windows):,} 个窗口。", flush=True)
        payload = _extract_split(windows, tokenizer, encoder, device, args.batch_size, args.precision)
        _save_tensor_file(payload, path)
        counts = payload["token_counts"]
        print(
            f"{split} 共 {int(counts.sum()):,} 个有效词元，"
            f"每窗 {int(counts.min()):,}～{int(counts.max()):,} 个，"
            f"耗时 {payload['seconds']:.2f} 秒。保存至 {path}",
            flush=True,
        )
        if payload["peak_cuda_bytes"] is not None:
            print(f"{split} CUDA 峰值显存为 {payload['peak_cuda_bytes'] / (1024 ** 3):.2f} GiB。", flush=True)


def _load_cached_features(
    split: str,
    precision: str,
    windows: ActivityWindows,
    device: torch.device,
) -> tuple[Tensor, Path]:
    path = _feature_path(split, precision, device)
    if not path.is_file():
        raise FileNotFoundError(
            f"缺少 {split} 的数值文本特征。"
            f"请先运行 extract --device {device.type} --precision {precision}。预期文件为 {path}"
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    positions = {window_id: index for index, window_id in enumerate(payload["window_ids"])}
    indices = [positions[window_id] for window_id in windows.window_ids.tolist()]
    return payload["features"][indices], path


def _fit_head(
    train_features: Tensor,
    train_labels: Tensor,
    validation_features: Tensor,
    validation_labels: NDArray[np.int64],
    seed: int,
) -> dict:
    torch.manual_seed(seed)
    head = nn.Linear(train_features.shape[1], len(ACTIVITY_NAMES))
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=HEAD_LEARNING_RATE,
        weight_decay=HEAD_WEIGHT_DECAY,
    )
    loss_function = nn.CrossEntropyLoss()
    batches = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        generator=torch.Generator().manual_seed(seed),
    )

    history = []
    best_f1 = -1.0
    best_epoch = 0
    best_weights = {}
    for epoch in range(1, TRAIN_EPOCHS + 1):
        head.train()
        total_loss = 0.0
        for features, labels in batches:
            optimizer.zero_grad()
            loss = loss_function(head(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)

        head.eval()
        with torch.no_grad():
            predictions = head(validation_features).argmax(dim=1).numpy()
        validation_f1 = float(
            f1_score(
                validation_labels,
                predictions,
                labels=range(len(ACTIVITY_NAMES)),
                average="macro",
                zero_division=0,
            )
        )
        mean_loss = total_loss / len(train_labels)
        history.append({"epoch": epoch, "train_loss": mean_loss, "validation_macro_f1": validation_f1})
        print(f"第 {epoch} 轮训练损失 {mean_loss:.4f}，验证集宏平均 F1 为 {validation_f1:.4f}。", flush=True)
        if validation_f1 > best_f1:
            best_f1 = validation_f1
            best_epoch = epoch
            best_weights = {name: weight.clone() for name, weight in head.state_dict().items()}

    return {
        "history": history,
        "best_epoch": best_epoch,
        "validation_macro_f1": best_f1,
        "state_dict": best_weights,
    }


def _train(args: argparse.Namespace) -> None:
    data = load_training_data()
    training = data.training_subset(args.train_subjects)
    feature_device = torch.device(args.feature_device)
    train_features, train_cache = _load_cached_features("train", args.precision, training, feature_device)
    validation_features, validation_cache = _load_cached_features(
        "validation", args.precision, data.validation, feature_device
    )
    run_id = f"numeric-text-{args.train_subjects}-s{args.seed}-{args.precision}"
    if feature_device.type != "cuda":
        run_id += f"-{feature_device.type}"
    started = perf_counter()
    payload = _fit_head(
        train_features,
        torch.from_numpy(training.labels),
        validation_features,
        data.validation.labels,
        args.seed,
    )
    payload.update(
        {
            "run_id": run_id,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "prompt_format": PROMPT_FORMAT,
            "activity_names": list(ACTIVITY_NAMES),
            "train_subjects": list(data.train_subject_order[: args.train_subjects]),
            "train_windows": len(training),
            "validation_windows": len(data.validation),
            "seed": args.seed,
            "feature_caches": [train_cache.name, validation_cache.name],
            "feature_precision": args.precision,
            "feature_device": feature_device.type,
            "feature_attention_implementation": _attention_implementation(feature_device, args.precision),
            "batch_size": TRAIN_BATCH_SIZE,
            "learning_rate": HEAD_LEARNING_RATE,
            "weight_decay": HEAD_WEIGHT_DECAY,
            "seconds": perf_counter() - started,
        }
    )
    path = DATA_DIR.parent / "runs" / run_id / "head.pt"
    _save_tensor_file(payload, path)
    print(f"{run_id} 选用第 {payload['best_epoch']} 轮，权重与训练记录保存在 {path}。")


def _inspect(args: argparse.Namespace) -> None:
    training = load_training_data().train
    device = torch.device(args.device)
    tokenizer, encoder = _load_encoder(device, args.precision)
    prompt = window_prompt(training.signals[0])
    inputs = _tokenize(tokenizer, [prompt])
    count = int(inputs["attention_mask"][0].sum())
    last_token_id = int(inputs["input_ids"][0, count - 1])
    vector = _question_features(encoder, inputs, device)

    lines = prompt.splitlines()
    print(f"训练窗口 {training.window_ids[0]}，活动为 {ACTIVITY_NAMES[training.labels[0]]}。")
    print(f"Qwen 使用 {device}、{args.precision} 和 {_attention_implementation(device, args.precision)}。")
    print(lines[0])
    print("\n".join(lines[1:4]))
    print("⋯⋯")
    print("\n".join(lines[-2:]))
    last_token = tokenizer.decode([last_token_id])
    print(
        f"共 {count:,} 个有效词元，分类层读取第 {count:,} 个词元 "
        f"{last_token!r} 的 {vector.shape[1]:,} 维向量。"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="B12 数值文本活动识别基线")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser("inspect", help="展示一个真实训练窗口及分类读取位置")
    inspect.add_argument("--device", default="mps")
    inspect.add_argument("--precision", choices=PRECISIONS, default="bfloat16")
    inspect.set_defaults(handler=_inspect)

    extract = commands.add_parser("extract", help="提取并缓存冻结 Qwen 的窗口特征")
    extract.add_argument("--device", default="cuda")
    extract.add_argument("--precision", choices=PRECISIONS, default="bfloat16")
    extract.add_argument("--batch-size", type=int, default=8)
    extract.add_argument("--split", choices=("development", "test"), default="development")
    extract.set_defaults(handler=_extract)

    train = commands.add_parser("train", help="读取特征并训练六分类线性层")
    train.add_argument("--train-subjects", type=int, required=True)
    train.add_argument("--seed", type=int, choices=TRAIN_SEEDS, required=True)
    train.add_argument("--precision", choices=PRECISIONS, default="bfloat16")
    train.add_argument("--feature-device", default="cuda", help="生成特征缓存时所用的设备")
    train.set_defaults(handler=_train)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
