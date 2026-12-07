# Teaching a Frozen LLM to Read Accelerometers

**CSC5051 Track B12 · CUHK-SZ** — Comparing numerical text, soft prompts, and late-layer cross-attention on `Qwen2.5-1.5B-Instruct` over UCI HAR and ARC-Easy.

| Deliverable | Link |
| --- | --- |
| **Interactive Web Demo** (mobile-friendly, EN & 中文) | [jackknifer.github.io/imu-llm-adapters](https://jackknifer.github.io/imu-llm-adapters/) |
| **Final Report** (NeurIPS 2024, 6-page main body) | [report/main.pdf](report/main.pdf) |
| **Course Poster** (A2) | [poster/course-template/csc5051-b12-poster-course-template.pdf](poster/course-template/csc5051-b12-poster-course-template.pdf) |
| **4-Minute Oral Script** | [poster/presentation-script.md](poster/presentation-script.md) |
| **Full Reproduction Guide** | [docs/reproduction.md](docs/reproduction.md) |

## Research Question & Core Takeaways

Can a frozen language model recognize a new user's activity from a 2.56-second smartphone accelerometer window while retaining its text ability? Each window has 128 samples on three axes and one of six activity labels. We compare three ways to feed the signal into a frozen `Qwen2.5-1.5B-Instruct`: serialized numerical text, learned soft prompts, and a residual cross-attention block inserted after layer 23.

- **Cross-attention wins the trade-off.** At 17 training subjects and 8-sample patches, it reaches **0.7935** activity macro-F1 while keeping **90.44%** ARC-Easy accuracy, with only **0.44%** of answers changed and **3.12 GiB** peak training memory at **812 windows/s**.
- **Text retention depends on where the signal enters.** Plain soft prompts reach **0.7997** F1 but collapse ARC-Easy to **41.84%**; late cross-attention preserves **90.44%**, close to the **90.70%** text-only baseline.
- **Cross-attention scales with data.** At 16-sample patches, its macro-F1 climbs from **0.5740** with 4 training subjects to **0.7246** with 17, and it beats plain soft prompts on eight of nine held-out test subjects.
- **Auxiliary supervision is a double dissociation.** A direct binary head raises soft-prompt F1 by **+0.1219** (0.6087 → 0.7306), while English temporal QA lowers F1 to **0.5088** yet rescues ARC-Easy by **35.3** points (45.26% → 80.53%).
- **The four-question reversal test is hard.** Across evaluated soft-prompt runs, all-four-correct rates stay at **0.00%–0.98%**, below the 6.25% independent-random reference.

## Main Results (17 Training Subjects, 9 Test Subjects / 2,947 Windows)

Two-seed means (`s42` / `s43`). Activity metrics use the official UCI HAR test split; ARC-Easy uses 570 validation questions paired with fixed unrelated windows. All adapter rows train the same frozen backbone.

| Method | Patch | Trainable Params | Test Macro-F1 | HAR Acc. | ARC-Easy Acc. | Answers Changed | Peak GiB / Speed |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| Pure text (frozen Qwen) | — | 0 | — | — | 90.70% | 0.00% | — |
| Numerical text | — | 9,222 | 0.5945 / 0.7234 → 0.6589 | 67.8% | 86.32% | 8.07% | 4.21\* / 25.9K\* |
| Soft prompt: plain | 16 | 110,086 | 0.6134 / 0.6040 → 0.6087 | 64.1% | 45.26% | 55.00% | 4.05 / 537 |
| Soft prompt: temporal QA | 16 | 110,086 | 0.4107 / 0.6070 → 0.5088 | 55.4% | 80.53% | 17.28% | 5.32 / 372 |
| Soft prompt: binary | 16 | 111,623 | 0.7602 / 0.7010 → 0.7306 | 74.1% | 70.53% | 29.56% | 4.05 / 531 |
| **Cross-attention** | **16** | **112,646** | 0.7036 / 0.7456 → **0.7246** | 74.5% | 90.09% | **0.96%** | **3.12 / 817** |
| Soft prompt: plain | 8 | 110,086 | 0.7867 / 0.8127 → **0.7997** | **80.3%** | 41.84% | 58.60% | 4.62 / 486 |
| **Cross-attention** | **8** | **112,646** | 0.7894 / 0.7975 → **0.7935** | 79.8% | **90.44%** | **0.44%** | **3.12 / 812** |

\*Numerical-text memory is for frozen feature extraction; speed is in tokens per second. All other speeds are training windows per second. Full 40-run records are in [results.csv](results.csv).

## Repository Structure

```text
har/                    Core Python package: data, numerical text, soft prompt,
                        cross-attention, unified evaluation, plotting
demo/                   Interactive bilingual web demo (static HTML/CSS/JS + JSON data)
report/                 NeurIPS 2024 report source, compiled PDF, and vector figures
poster/                 A2 course poster, presentation script, and build tools
docs/                   Reproduction guide
data/subjects.json      Frozen subject split: PCG64(20261124)
results.csv             Summary of all 40 formal runs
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

The complete 40-run matrix is in [docs/reproduction.md](docs/reproduction.md). A single configuration looks like this:

```bash
# Numerical-text features and six-class head
.venv/bin/python -B -m har.numeric_text extract --device cuda --batch-size 8
.venv/bin/python -B -m har.numeric_text train --train-subjects 17 --seed 42

# Soft prompt (plain / temporal QA / binary)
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

Open `http://localhost:8000`. The same `demo/` directory is deployed to GitHub Pages.

## Reproducibility

Pinned versions, the frozen subject split, the layer-24 residual architecture with its exact parameter breakdown (112,646 trainable parameters), and every training and figure-generation command are documented in [docs/reproduction.md](docs/reproduction.md). Key pinned revisions:

- `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- ARC-Easy (`allenai/ai2_arc`) @ `210d026faf9955653af8916fad021475a3f00453` (570 questions)
- Formal hardware: AMD Instinct MI308X VF (`0x74b6`, 191.69 GiB), ROCm `7.2.53211`, PyTorch `2.12.0`, Transformers `4.57.6`

## Author & Course

**XUE Yantong / 薛焱桐** — CUHK-SZ, CSC5051 Track B12.

Course deliverables: A2 poster with a 4-minute presentation (10%) and a NeurIPS 2024-format final report with at most 6 pages of main body (45%).
