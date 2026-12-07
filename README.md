# Teaching a Frozen LLM to Read Accelerometers

**CSC5051 Track B12 · CUHK-SZ** — Comparing serialized numerical text, prepended soft prompts, and late-layer residual cross-attention on frozen `Qwen2.5-1.5B-Instruct` over UCI HAR and ARC-Easy.

| Deliverable | Link |
| --- | --- |
| **Interactive Web Demo** (mobile & desktop, EN / 中文) | [jackknifer.github.io/imu-llm-adapters](https://jackknifer.github.io/imu-llm-adapters/) |
| **Final Report** (NeurIPS 2024, 6-page main body) | [report/main.pdf](report/main.pdf) |
| **Course Poster** (A2) | [poster/csc5051-b12-poster.pdf](poster/csc5051-b12-poster.pdf) |
| **Reproduction Guide** | [docs/reproduction.md](docs/reproduction.md) |

## Research Questions & Summary

Can a frozen language model recognize a new person's activity from a 2.56-second smartphone accelerometer window (128 three-axis samples at 50 Hz, six unequal classes) without losing its English question-answering accuracy? Over frozen `Qwen2.5-1.5B-Instruct` with strict subject-disjoint UCI HAR splits (17 train, 4 validation, 9 official test subjects; 2,947 test windows), our co-primary metrics are unseen-subject **activity macro-F1** and **ARC-Easy text retention**, weighed alongside sequence length and GPU cost.

- **Numerical text is a strong but token-heavy baseline.** Serializing 128 CSV rows consumes **2,327–2,455 tokens** per window and **662 s** of GPU feature extraction. It reaches **0.7141** macro-F1 at 12 subjects (above `p=16` cross-attention), but becomes seed-sensitive at 17 subjects (**0.5945 / 0.7234**, mean **0.6589**) and lowers ARC-Easy to **86.32%**.
- **Late-layer cross-attention gives the best activity–retention balance.** One 4-head, 8-dim FP32 residual block inserted between 0-indexed layers 23 and 24 (112,646 trainable parameters) reaches **0.7246** F1 at `p=16` (8 patches) and **0.7935** F1 at `p=8` (16 patches), while keeping **90.00%–90.53%** ARC-Easy accuracy across all 10 runs (**0.44%** answers changed at `p=8`) at **3.12 GiB** peak VRAM and **812 windows/s**.
- **Halving patch stride (`p=16 → 8`) helps without added parameters.** Supported by validation F1 (`0.6982 → 0.8466` for soft prompts; `0.8039 → 0.8665` for cross-attention), `p=8` lifts plain soft prompts to **0.7997** test F1—the highest activity score—while dropping ARC-Easy to **41.84%** (**58.60%** answers changed).
- **Auxiliary variability supervision dissociates F1 and text retention.** On 17-subject `p=16` soft prompts, an FP32 binary head trained on exact half-window variance labels adds **+0.1219** F1 (**0.6087 → 0.7306**). English temporal QA lowers F1 to **0.5088** while raising ARC-Easy from **45.26%** to **80.53%**.
- **Four-question forward/reversed consistency stays below 1%.** Across 16 evaluated soft-prompt runs, all-four-correct rates fall in **0.00%–0.98%** (below the 6.25% independent-random baseline), with **47.2%–49.1%** exact BF16 `lm_head` logit ties in the highest-scoring QA run.

## Main Results (17 Training Subjects, 9 Test Subjects / 2,947 Windows)

Two-seed means (`s42` / `s43`). Activity metrics cover the official 9-subject UCI HAR test split; ARC-Easy covers all 570 validation items paired with fixed unrelated training windows. All models share the same frozen `Qwen2.5-1.5B-Instruct` backbone.

| Method | Input / Patch | Trainable Params | Test Macro-F1 (`s42 / s43 → mean`) | HAR Acc. | ARC-Easy Acc. | Answers Changed | Peak GiB / Speed |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| Pure text (frozen Qwen) | None | 0 | — | — | 90.70% | 0.00% | — |
| Numerical text | 2,327–2,455 tok | 9,222 | 0.5945 / 0.7234 → 0.6589 | 67.8% | 86.32% | 8.07% | 4.21\* / 25.9K\* |
| Soft prompt: plain | 8 patches (`p=16`) | 110,086 | 0.6134 / 0.6040 → 0.6087 | 64.1% | 45.26% | 55.00% | 4.05 / 537 |
| Soft prompt: temporal QA | 8 patches (`p=16`) | 110,086 | 0.4107 / 0.6070 → 0.5088 | 55.4% | 80.53% | 17.28% | 5.32 / 372 |
| Soft prompt: binary | 8 patches (`p=16`) | 111,623 | 0.7602 / 0.7010 → 0.7306 | 74.1% | 70.53% | 29.56% | 4.05 / 531 |
| **Cross-attention** | **8 patches (`p=16`)** | **112,646** | 0.7036 / 0.7456 → **0.7246** | 74.5% | 90.09% | **0.96%** | **3.12 / 817** |
| Soft prompt: plain | 16 patches (`p=8`) | 110,086 | 0.7867 / 0.8127 → **0.7997** | **80.3%** | 41.84% | 58.60% | 4.62 / 486 |
| **Cross-attention** | **16 patches (`p=8`)** | **112,646** | 0.7894 / 0.7975 → **0.7935** | 79.8% | **90.44%** | **0.44%** | **3.12 / 812** |

\*Numerical-text memory is for frozen feature extraction (662 s for train + validation); speed is tokens/s. All other speeds are training windows/s. All 40 runs are recorded in [results.csv](results.csv).

## Repository Structure

```text
har/                    Core Python package: data loader, numerical text, soft prompt,
                        cross-attention, unified evaluator, and plotting
demo/                   Bilingual interactive web demo (HTML/CSS/JS + archived JSON)
report/                 NeurIPS 2024 report source, compiled PDF, and vector figures
poster/                 A2 course poster (PDF/PPTX), figure assets, and build tools
docs/                   Full reproduction guide
data/subjects.json      Frozen subject split: PCG64(20261124)
results.csv             Summary table of all 40 formal runs
```

## Quick Start

### 1. Environment

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### 2. Dataset

```bash
mkdir -p data/raw
curl --fail --location --remove-on-error \
  --output 'data/raw/UCI HAR Dataset.zip' \
  'https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip'
.venv/bin/python -B -m har.data
```

### 3. Train and Evaluate

The complete 40-run command grid is in [docs/reproduction.md](docs/reproduction.md). Representative commands:

```bash
# Numerical-text features and six-class head
.venv/bin/python -B -m har.numeric_text extract --device cuda --batch-size 8
.venv/bin/python -B -m har.numeric_text train --train-subjects 17 --seed 42

# Soft prompt (plain / qa / binary)
.venv/bin/python -B -m har.soft_prompt train --mode plain --train-subjects 17 --patch-size 16 --seed 42 --device cuda

# Late-layer cross-attention
.venv/bin/python -B -m har.cross_attention train --train-subjects 17 --patch-size 8 --seed 42 --device cuda

# Formal evaluation and figures
HF_HUB_OFFLINE=1 python3 -B -m har.evaluate all --device cuda --feature-device cuda --eval-dir runs/eval
.venv/bin/python -B -m har.plot_results
```

### 4. Web Demo Locally

```bash
.venv/bin/python -B demo/build_demo_data.py
python3 -m http.server 8000 --directory demo
```

Open `http://localhost:8000`. The `demo/` directory deploys directly to GitHub Pages.

## Reproducibility

Pinned versions, the frozen subject split, the residual cross-attention architecture (between 0-indexed layers 23 and 24; 112,646 trainable parameters), and all training, report, poster, and demo commands are documented in [docs/reproduction.md](docs/reproduction.md).

- `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- ARC-Easy (`allenai/ai2_arc`) @ `210d026faf9955653af8916fad021475a3f00453` (570 questions)
- Hardware: AMD Instinct MI308X VF (`0x74b6`, 191.69 GiB), ROCm `7.2.53211`, PyTorch `2.12.0`, Transformers `4.57.6`

## Author

**XUE Yantong / 薛焱桐** — CUHK-SZ, CSC5051 Track B12.
