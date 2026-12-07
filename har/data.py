from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.typing import DTypeLike, NDArray


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ARCHIVE_PATH = DATA_DIR / "raw" / "UCI HAR Dataset.zip"
CHANNELS = ("total_acc_x", "total_acc_y", "total_acc_z")
ACTIVITY_NAMES = (
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
)
HALF_LENGTH = 64
MILLIG_PER_G = 1_000
TIED_HALVES = -1


@dataclass(frozen=True)
class ActivityWindows:
    signals: NDArray[np.float32]
    labels: NDArray[np.int64]
    subject_ids: NDArray[np.int64]
    window_ids: NDArray[np.str_]
    # 0 表示前半段，1 表示后半段，-1 表示两半波动相等。
    more_variable_half: NDArray[np.int8]

    def __len__(self) -> int:
        return len(self.labels)

    def select_subjects(self, subject_ids: Sequence[int]) -> ActivityWindows:
        selected = np.isin(self.subject_ids, subject_ids)
        return ActivityWindows(
            signals=self.signals[selected],
            labels=self.labels[selected],
            subject_ids=self.subject_ids[selected],
            window_ids=self.window_ids[selected],
            more_variable_half=self.more_variable_half[selected],
        )


@dataclass(frozen=True)
class TrainingData:
    train: ActivityWindows
    validation: ActivityWindows
    train_subject_order: tuple[int, ...]
    train_subset_sizes: tuple[int, ...]

    def training_subset(self, subject_count: int) -> ActivityWindows:
        if subject_count not in self.train_subset_sizes:
            raise ValueError(f"训练人数应为 {self.train_subset_sizes}，收到 {subject_count}")
        if subject_count == len(self.train_subject_order):
            return self.train
        return self.train.select_subjects(self.train_subject_order[:subject_count])


def _read_subjects() -> dict:
    return json.loads((DATA_DIR / "subjects.json").read_text(encoding="utf-8"))


def _read_table(archive: ZipFile, path: str, dtype: DTypeLike, *, ndmin: int = 1) -> NDArray:
    with archive.open(path) as member:
        return np.loadtxt(member, dtype=dtype, ndmin=ndmin)


def _compare_halves(signals_millig: NDArray[np.int64]) -> NDArray[np.int8]:
    halves = signals_millig.reshape(len(signals_millig), 2, HALF_LENGTH, len(CHANNELS))
    sums = halves.sum(axis=2)
    squared_sums = np.square(halves).sum(axis=2)
    # 两半的方差分母相同，比较整数分子即可准确识别相等的情况。
    variance_numerators = (HALF_LENGTH * squared_sums - np.square(sums)).sum(axis=2)
    more_variable_half = np.argmax(variance_numerators, axis=1).astype(np.int8)
    more_variable_half[variance_numerators[:, 0] == variance_numerators[:, 1]] = TIED_HALVES
    return more_variable_half


def _load_official_split(archive_path: Path | str, source_split: str) -> ActivityWindows:
    split_path = f"UCI HAR Dataset/{source_split}"
    with ZipFile(archive_path) as archive:
        channels = [
            _read_table(
                archive,
                f"{split_path}/Inertial Signals/{channel}_{source_split}.txt",
                np.float64,
                ndmin=2,
            )
            for channel in CHANNELS
        ]
        labels = _read_table(archive, f"{split_path}/y_{source_split}.txt", np.int64) - 1
        subject_ids = _read_table(archive, f"{split_path}/subject_{source_split}.txt", np.int64)

    signals_millig = np.rint(np.stack(channels, axis=-1) * MILLIG_PER_G).astype(np.int64)
    window_ids = np.array(
        [f"{source_split}:{row}" for row in range(1, len(labels) + 1)],
        dtype=np.str_,
    )
    return ActivityWindows(
        signals=signals_millig.astype(np.float32) / MILLIG_PER_G,
        labels=labels,
        subject_ids=subject_ids,
        window_ids=window_ids,
        more_variable_half=_compare_halves(signals_millig),
    )


def load_training_data(archive_path: Path | str = ARCHIVE_PATH) -> TrainingData:
    subjects = _read_subjects()
    official_train = _load_official_split(archive_path, "train")
    train_subject_order = tuple(subjects["train_subject_order"])
    return TrainingData(
        train=official_train.select_subjects(train_subject_order),
        validation=official_train.select_subjects(subjects["validation_subjects"]),
        train_subject_order=train_subject_order,
        train_subset_sizes=tuple(subjects["train_subset_sizes"]),
    )


def load_test_data(archive_path: Path | str = ARCHIVE_PATH) -> ActivityWindows:
    subjects = _read_subjects()
    official_test = _load_official_split(archive_path, "test")
    return official_test.select_subjects(subjects["test_subjects"])


def main() -> None:
    training = load_training_data()
    for name, windows in (
        ("训练集", training.train),
        ("验证集", training.validation),
        ("测试集", load_test_data()),
    ):
        subject_count = len(np.unique(windows.subject_ids))
        print(f"{name}有 {subject_count} 名受试者、{len(windows):,} 个窗口，信号形状为 {windows.signals.shape}。")

    for subject_count in training.train_subset_sizes:
        subset = training.training_subset(subject_count)
        print(f"{subject_count} 人训练子集有 {len(subset):,} 个窗口。")


if __name__ == "__main__":
    main()
