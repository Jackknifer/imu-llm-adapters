# Teaching a Frozen LLM to Read Accelerometers

A controlled empirical study of how continuous smartphone accelerometer windows enter a frozen large language model (`Qwen2.5-1.5B-Instruct`) without updating any backbone weights. Across 40 eight-epoch runs on strict subject-disjoint UCI HAR splits (two seeds; 17 train, 4 validation, 9 official test subjects; 2,947 test windows), we compare **serialized numerical text**, **prepended soft prompts**, and **late-layer residual cross-attention** on two co-primary metrics: unseen-subject **activity macro-F1** and **ARC-Easy text retention** (570 validation items paired with unrelated windows), weighed alongside sequence length and GPU cost.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)
![Qwen2.5-1.5B](https://img.shields.io/badge/Qwen2.5--1.5B--Instruct-Frozen%20BF16-2B6CB0)
![UCI HAR](https://img.shields.io/badge/UCI%20HAR-50%20Hz%20IMU-1E9B82)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-EN%20%2F%20%E4%B8%AD%E6%96%87-5E2B7A)](https://jackknifer.github.io/imu-llm-adapters/)
[![Report](https://img.shields.io/badge/Report-6--Page%20NeurIPS%202024-B31B1B)](report/main.pdf)
[![Poster](https://img.shields.io/badge/Poster-A2%20Print%20PDF-C94B6B)](poster/csc5051-b12-poster.pdf)

Three interfaces sit over the same frozen 28-layer backbone: CSV **numerical text** (2,327–2,455 tokens/window; 9,222 trainable parameters), a **soft-prompt** adapter prepending 8 or 16 pooled patches across all layers (110,086 parameters), and a single-site FP32 **residual cross-attention** block inserted between 0-indexed layers 23 and 24 (112,646 parameters; bit-exact text output when no signal is attached). On `p=16` soft prompts, we also test same-window half-variability supervision via **English temporal QA** versus a matched FP32 **binary** head.

![Sensor-to-LLM Interfaces and Cross-Attention Architecture](assets/architecture.png)

## Key Experimental Results

All numbers below come verbatim from [`results.csv`](results.csv) across 40 formal runs on an AMD Instinct MI308X VF GPU (ROCm `7.2.53211`, BF16 frozen backbone, FP32 trainable parameters and losses, checkpoints selected by validation macro-F1). Results cover one frozen 1.5B backbone trained for 8 epochs on 50%-overlapping UCI HAR windows.

### 17-subject interface comparison and patch-length ablation

| Method | Signal Input | Trainable Params | Test Macro-F1 (`s42 / s43 → mean`) | HAR Acc. | ARC-Easy Acc. | Answers Changed | Peak GiB / Speed |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| Pure text (frozen Qwen) | None | 0 | — | — | 90.70% | 0.00% | — |
| Numerical text | 2,327–2,455 tok | 9,222 | 0.5945 / 0.7234 → 0.6589 | 67.8% | 86.32% | 8.07% | 4.21\* / 25.9K\* |
| Soft prompt: plain | 8 patches (`p=16`) | 110,086 | 0.6134 / 0.6040 → 0.6087 | 64.1% | 45.26% | 55.00% | 4.05 / 537 |
| Soft prompt: temporal QA | 8 patches (`p=16`) | 110,086 | 0.4107 / 0.6070 → 0.5088 | 55.4% | 80.53% | 17.28% | 5.32 / 372 |
| Soft prompt: binary | 8 patches (`p=16`) | 111,623 | 0.7602 / 0.7010 → 0.7306 | 74.1% | 70.53% | 29.56% | 4.05 / 531 |
| **Cross-attention** | **8 patches (`p=16`)** | **112,646** | 0.7036 / 0.7456 → **0.7246** | 74.5% | 90.09% | **0.96%** | **3.12 / 817** |
| Soft prompt: plain | 16 patches (`p=8`) | 110,086 | 0.7867 / 0.8127 → **0.7997** | **80.3%** | 41.84% | 58.60% | 4.62 / 486 |
| **Cross-attention** | **16 patches (`p=8`)** | **112,646** | 0.7894 / 0.7975 → **0.7935** | 79.8% | **90.44%** | **0.44%** | **3.12 / 812** |

\*Numerical-text memory is for frozen feature extraction (662 s for train + validation); speed is tokens/s. All other speeds are training windows/s.

- **Numerical text is a strong, token-heavy baseline.** Serializing 128 CSV rows reaches **0.7141** macro-F1 at 12 subjects (above `p=16` cross-attention), but requires **2,327–2,455 tokens** per window (~150×–300× adapter patch counts), spends 662 s extracting features, drops to **0.6589** mean F1 at 17 subjects (`0.5945 / 0.7234`), and lowers ARC-Easy to **86.32%**.
- **Late-layer cross-attention gives the best F1–retention balance.** At `p=16` (8 patches), it reaches **0.7246** macro-F1 ahead of numerical text (`0.6589`) and plain soft prompts (`0.6087`). Across all 10 runs (4–17 subjects, `p ∈ {16, 8}`), ARC-Easy stays in **90.00%–90.53%** (≤ 1.05% answers changed) because layers 0–23 process text alone.
- **Halving pooling stride (`p=16 → 8`) helps with zero added parameters.** Supported on validation (`0.6982 → 0.8466` soft prompt; `0.8039 → 0.8665` cross-attention), `p=8` lifts plain soft prompts to **0.7997** test F1 (peak **0.8127**) while dropping ARC-Easy to **41.84%**; cross-attention reaches **0.7935** F1 with **90.44%** ARC-Easy at **3.12 GiB** VRAM and **812 win/s**.

![Main Activity Comparison and Patch-Length Ablation](assets/main_and_patch_ablation.png)

### Unseen-subject scaling and per-subject generalization

Two-seed mean test macro-F1 across nested subsets of 4, 8, 12, and 17 training subjects (`p=16` for adapters):

| Interface | 4 subj. (1,376 win) | 8 subj. (2,762 win) | 12 subj. (4,194 win) | 17 subj. (5,891 win) |
| --- | ---: | ---: | ---: | ---: |
| Numerical text | 0.5450 | 0.6646 | **0.7141** | 0.6589 |
| Soft prompt: plain (`p=16`) | 0.4076 | 0.4327 | 0.6020 | 0.6087 |
| Soft prompt: temporal QA (`p=16`) | 0.4071 | 0.4267 | 0.6299 | 0.5088 |
| Soft prompt: binary (`p=16`) | 0.4294 | — | — | **0.7306** |
| **Cross-attention (`p=16`)** | **0.5740** | **0.6601** | 0.6829 | 0.7246 |

Cross-attention climbs monotonically with narrow seed spread (≤ 0.042) and beats matched-`p=16` plain soft prompts on **8 of 9** held-out test subjects (mean **0.6914** vs. **0.5876**; at `p=8`, mean **0.7694**, peak **0.9506** on S24). Remaining activity errors cluster in stairs vs. level walking (`Upstairs → Walking`) and waist-mounted static postures (`Sitting ↔ Standing`).

![Cross-Subject Data Efficiency](assets/data_efficiency.png)

![Confusion Matrix and Per-Subject Generalization](assets/confusion_and_subjects.png)

### Text retention and auxiliary supervision diagnostics

- **Auxiliary dissociation (`p=16`, 17 subjects).** Training an FP32 binary head on exact half-window variance labels adds **+0.1219** macro-F1 to plain soft prompts (**0.6087 → 0.7306**; `Walking` recall `18.5% → 75.4%`). English temporal QA using the exact same labels lowers activity F1 to **0.5088**, but raises ARC-Easy accuracy from **45.26%** to **80.53%** (answer changes `55.00% → 17.28%`).
- **Four-question reversal check and BF16 logit ties.** Across all 16 evaluated soft-prompt runs, four-question forward/reversed consistency stays in **0.00%–0.98%** (below the 6.25% independent-random baseline). In the highest-scoring QA run (`29 / 2,947 = 0.98%`), frozen `lm_head` logits sit near 20.1–20.9 (1 BF16 ULP = 0.125), yielding **47.2%–49.1%** exact ties (`ℓ_A = ℓ_B`) that default to `A`.

![Temporal QA Reversal Consistency and ARC-Easy Text Retention](assets/temporal_qa_and_arc.png)

### Qualitative test-window examples

Representative 2.56 s official test windows: `(a)` clean `Downstairs` success (`test:755`, S9, `P̂ = 1.000`), `(b)` confident `Upstairs → Walking` error (`test:878`, S9, `P̂ = 0.971`), and `(c)` `Sitting` window (`test:520`, S4) used for the four-question Temporal QA trace where two of four QA predictions are exact BF16 ties:

![Raw Accelerometer Case Studies](assets/case_studies.png)

## Repository Structure

```text
.
├── .github/workflows/pages.yml # GitHub Pages deployment for demo/
├── .gitignore
├── README.md
├── requirements.txt            # Pinned training, evaluation, figure, and poster deps
├── results.csv                 # Summary metrics for all 40 formal runs
├── assets/                     # README previews rendered from report figures
├── data/
│   └── subjects.json           # Frozen subject split: PCG64(20261124)
├── demo/                       # Interactive bilingual web demo (EN / 中文)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   ├── build_demo_data.py
│   └── data/demo_data.json
├── docs/
│   └── reproduction.md         # Full 40-run commands, architecture spec, and pins
├── har/                        # Core Python package
│   ├── data.py                 # UCI HAR loader + exact integer milli-g variance labels
│   ├── numeric_text.py         # CSV serialization, frozen feature cache, linear head
│   ├── soft_prompt.py          # SignalEncoder + plain / QA / binary soft-prompt training
│   ├── cross_attention.py      # Layer 23->24 FP32 residual cross-attention block
│   ├── evaluate.py             # Unified UCI HAR, 4-question Temporal QA, and ARC-Easy eval
│   └── plot_results.py         # Summary plots from runs/eval/
├── poster/                     # A2 course poster, figure assets, and build scripts
│   ├── csc5051-b12-poster.pdf
│   ├── csc5051-b12-poster.pptx
│   ├── assets/
│   └── tools/
└── report/                     # 6-page NeurIPS 2024 report, bibliography, and vector PDFs
    ├── main.pdf
    ├── main.tex
    ├── refs.bib
    ├── neurips_2024.sty
    ├── build_figures.py
    ├── publication_figures.py
    ├── architecture/sensor_waist_icon.png
    └── figures/*.pdf
```

## Installation

### Local (macOS / Linux)

Python 3.12 and all pinned dependencies are listed in [`requirements.txt`](requirements.txt):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### AMD ROCm cluster (ModelScope DSW-AMD)

Formal runs executed on an AMD Instinct MI308X VF (`0x74b6`, 191.69 GiB HBM3) using the image's preinstalled ROCm PyTorch 2.12 build (`ROCm 7.2.53211`, Python `3.12.13`). On ROCm images, keep the system `torch` build intact and install only non-torch dependencies if missing. Code targets ROCm through `--device cuda`. See [`docs/reproduction.md`](docs/reproduction.md) for full pins and commands.

## Reproducing the Pipeline

```bash
# 1. Download and verify UCI HAR with the frozen subject split
mkdir -p data/raw
curl --fail --location --remove-on-error \
  --output 'data/raw/UCI HAR Dataset.zip' \
  'https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip'
.venv/bin/python -B -m har.data

# 2. Train representative interfaces (full 40-run grid in docs/reproduction.md)
.venv/bin/python -B -m har.numeric_text extract --device cuda --batch-size 8
.venv/bin/python -B -m har.numeric_text train --train-subjects 17 --seed 42
.venv/bin/python -B -m har.soft_prompt train --mode plain --train-subjects 17 --patch-size 16 --seed 42 --device cuda
.venv/bin/python -B -m har.cross_attention train --train-subjects 17 --patch-size 8 --seed 42 --device cuda

# 3. Formal evaluation across UCI HAR, 4-question Temporal QA, and ARC-Easy
HF_HUB_OFFLINE=1 python3 -B -m har.evaluate all --device cuda --feature-device cuda --eval-dir runs/eval
.venv/bin/python -B -m har.plot_results
```

**Report figures and PDF:**

```bash
PYTHONPATH=. .venv/bin/python -B report/build_figures.py
cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex && cd ..
```

**Interactive web demo locally:**

```bash
.venv/bin/python -B demo/build_demo_data.py
python3 -m http.server 8000 --directory demo
```

Open `http://localhost:8000`. Pushing to `main` deploys `demo/` automatically via GitHub Pages.

## Deliverables & Documentation

| Deliverable | Contents |
| --- | --- |
| [Interactive Web Demo](https://jackknifer.github.io/imu-llm-adapters/) | Mobile- and desktop-ready EN / 中文 explorer for all 40 runs, 12 test waveforms, 12 ARC-Easy items, and the Temporal QA reversal lab. |
| [`report/main.pdf`](report/main.pdf) | Compiled NeurIPS 2024 report (6-page main body, numbered references, portrait 40-run archive). |
| [`poster/csc5051-b12-poster.pdf`](poster/csc5051-b12-poster.pdf) | Print-ready A2 course poster with vector diagrams and QR links to the demo and repository. |
| [`docs/reproduction.md`](docs/reproduction.md) | Pinned model/dataset revisions, layer 23→24 cross-attention spec (112,646 params), and all 40 training/evaluation commands. |
| [`results.csv`](results.csv) | Machine-readable formal results table across all 40 runs. |

## References & Credits

- **UCI HAR Dataset** — Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra, and Jorge L. Reyes-Ortiz, *A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN 2013, pp. 437–442. [UCI Machine Learning Repository (Dataset 240)](https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones) (raw archives and feature caches are git-ignored and downloaded via script).
- **OpenTSLM** — Patrick Langer et al., *OpenTSLM: Time-Series Language Models for Reasoning over Multivariate Medical Text- and Time-Series Data*, 2025. [arXiv:2510.02410](https://arxiv.org/abs/2510.02410).
- **Qwen2.5-1.5B-Instruct** — Qwen Team, *Qwen2.5 Technical Report*, 2024. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115) · [Hugging Face (`989aa798`)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306).
- **ARC-Easy** — Peter Clark et al., *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge*, 2018. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457) · [Hugging Face (`allenai/ai2_arc`, `210d026f`)](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453).
- **Author** — **XUE Yantong / 薛焱桐**.
