# CSC5051 B12 复现指南

本指南覆盖环境版本、数据划分、交叉注意力结构、40 次正式运行命令，以及报告图表、课程海报与交互式网页的本地复现入口。所有命令在项目根目录执行。

## 一、环境与固定版本

| 项目 | 固定版本 |
| --- | --- |
| 基础模型 | `Qwen/Qwen2.5-1.5B-Instruct`，提交 `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| 活动数据 | UCI HAR 官方压缩包（UCI Machine Learning Repository 数据集 240） |
| 文本问答数据 | `allenai/ai2_arc`，`ARC-Easy` 验证集，提交 `210d026faf9955653af8916fad021475a3f00453`（570 题） |
| 正式显卡 | ModelScope DSW-AMD，AMD Instinct MI308X VF，设备 ID `0x74b6`，显存 `191.69 GiB` |
| 正式运行栈 | ROCm `7.2.53211`，Python `3.12.13`，PyTorch `2.12.0+git6bbd260`，Transformers `4.57.6` |
| 数值依赖 | NumPy `2.4.6`，scikit-learn `1.8.0` |

正式运行使用镜像预装的 ROCm 版 PyTorch，通过 `--device cuda` 调用显卡。本地 Mac 使用 MPS 与 `eager` 注意力，只用于 `inspect` 和 `train --check` 校验，不参与正式成绩。依赖锁定见 [requirements.txt](../requirements.txt) 与 [requirements-visuals.txt](../requirements-visuals.txt)。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## 二、数据下载与冻结划分

```bash
mkdir -p data/raw
curl --fail --location --remove-on-error \
  --output 'data/raw/UCI HAR Dataset.zip' \
  'https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip'
.venv/bin/python -B -m har.data
```

读取入口为 `har.data`：`load_training_data()` 返回训练集与验证集，`load_test_data()` 读取官方测试集。每个窗口含 `total_acc_x`、`total_acc_y`、`total_acc_z` 三轴共 128 个采样点（50 Hz，2.56 秒），相邻窗口重叠 50%。数值保留到 0.001 g。

官方训练组共 21 人。将受试者编号按升序排列，用 `numpy.random.PCG64(20261124)` 做一次随机排列，前 4 人进入验证集，其余 17 人的顺序写入 [data/subjects.json](../data/subjects.json)。训练子集依次取该顺序的前 4、8、12、17 人。

| 集合 | 人数 | 窗口数 |
| --- | ---: | ---: |
| 训练集（全量） | 17 | 5,891 |
| 训练子集 4 / 8 / 12 / 17 人 | 4 / 8 / 12 / 17 | 1,376 / 2,762 / 4,194 / 5,891 |
| 验证集 | 4 | 1,461 |
| 官方测试集 | 9 | 2,947 |

## 三、第 24 层残差交叉注意力结构与参数

基础模型有 28 个解码层，隐藏维度 1,536，原生自注意力为 12 个 Query 头与 2 个 Key/Value 头。适配器接在 `qwen.model.layers[23]` 的返回值与 `layers[24]` 的输入之间，下标从 0 开始。层 0～23 只处理文本，因此不接信号时输出与原生 Qwen 逐项相等。

`SignalEncoder` 对三个轴做一维卷积，输出 64 通道，卷积核宽 5、步长 1、两端各复制 2 点，经 GELU、平均池化和固定正弦位置编码。16 点片段产生 8 个向量，8 点片段产生 16 个向量。

| 张量 | 计算 | 形状 |
| --- | --- | --- |
| `H` | 第 24 个解码层返回的全部文本隐藏状态 | `[B,T,1536]` |
| `S` | 信号编码器输出 | `[B,P,64]` |
| Query | `q_proj(text_norm(H.float()))`，按 4 头排列 | `[B,4,T,8]` |
| Key / Value | `k_proj` / `v_proj(signal_norm(S))`，按 4 头排列 | `[B,4,P,8]` |
| `delta` | `softmax(QKᵀ/√8)V`，合并后经 `o_proj` | `[B,T,1536]` |

交叉注意力使用 4 头、每头 8 维，FP32 计算，`dropout_p=0`。`text_norm` 与 `signal_norm` 的 `LayerNorm` 设 `eps=1e-5`、`elementwise_affine=False`，四个投影均设 `bias=False`。文本填充位置的 `delta` 置零，再加到原始 `H`；下一层接收 `(H.float() + delta).to(H.dtype)`，形状不变。

可训练参数如下，16 点与 8 点片段完全相同。

| 模块 | 计算式 | 参数量 |
| --- | --- | ---: |
| `signal_encoder.conv` | `64 × 3 × 5 + 64` | 1,024 |
| `cross_attention.q_proj` | `1536 × 32` | 49,152 |
| `cross_attention.k_proj` | `64 × 32` | 2,048 |
| `cross_attention.v_proj` | `64 × 32` | 2,048 |
| `cross_attention.o_proj` | `32 × 1536` | 49,152 |
| `activity_head` | `6 × 1536 + 6` | 9,222 |
| **可训练合计** | | **112,646** |

冻结的 Qwen 共 1,543,714,304 个参数，含冻结权重合计 1,543,826,950 个参数。作为对照，普通软提示可训练 110,086 个参数，普通二分类为 111,623 个。

**训练设置。** 加载 Qwen 后设 `torch.manual_seed(seed)`。Qwen 使用 BF16 并冻结，可训练参数、优化器状态与损失使用 FP32。AdamW 对信号编码器与四个投影使用学习率 `0.0003`，对分类层使用 `0.001`；两组均设 `weight_decay=0.01`、`betas=(0.9, 0.999)`、`eps=1e-8`。训练 8 轮，每次更新 32 个窗口，种子 `42` 与 `43`。每轮按验证集六类宏平均 F1 选权重，并列时保留较早轮次。

**真实窗口 `train:348` 校验。** 该窗口来自官方训练文件第 348 行，受试者 3，标签 `4`（`STANDING`）。16 点片段下 `S` 形状为 `[1,8,64]`，8 点片段下为 `[1,16,64]`；活动问题有 8 个有效词元，末词元 `?` 编号为 `30`；活动分数为 `[1,6]` 且各项有限。用原生层位钩子对照，最大绝对差为 `0`；卷积、四个投影与分类层的梯度有限且非零；纯文本输出在一次参数更新前后均与原生 Qwen 逐项相等。

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B -m har.cross_attention inspect --device mps --patch-size 16
HF_HUB_OFFLINE=1 .venv/bin/python -B -m har.cross_attention inspect --device mps --patch-size 8
```

## 四、40 次正式训练与评分命令

正式运行按步骤 5～8 共 40 次训练，覆盖 4 / 8 / 12 / 17 名训练者与两个种子。同一训练名单在各方法间共用。

```bash
# 步骤 5：开发集数值文本特征提取（train 5,891 + val 1,461）
.venv/bin/python -B -m har.numeric_text extract --device cuda --batch-size 8

# 数值文本六分类头（8 次：4 / 8 / 12 / 17 人 × 种子 42, 43）
for n in 4 8 12 17; do
  for s in 42 43; do
    .venv/bin/python -B -m har.numeric_text train --train-subjects "$n" --seed "$s"
  done
done

# 普通软提示，p16（8 次）
for n in 4 8 12 17; do
  for s in 42 43; do
    .venv/bin/python -B -m har.soft_prompt train --mode plain --train-subjects "$n" --patch-size 16 --seed "$s" --device cuda
  done
done

# 时间问答软提示，p16（8 次）
for n in 4 8 12 17; do
  for s in 42 43; do
    .venv/bin/python -B -m har.soft_prompt train --mode qa --train-subjects "$n" --patch-size 16 --seed "$s" --device cuda
  done
done

# 普通二分类对照，p16（4 次：4 与 17 人 × 种子 42, 43）
for n in 4 17; do
  for s in 42 43; do
    .venv/bin/python -B -m har.soft_prompt train --mode binary --train-subjects "$n" --patch-size 16 --seed "$s" --device cuda
  done
done

# 交叉注意力，p16（8 次）
for n in 4 8 12 17; do
  for s in 42 43; do
    .venv/bin/python -B -m har.cross_attention train --train-subjects "$n" --patch-size 16 --seed "$s" --device cuda
  done
done

# 片段长度消融，p8，17 人（4 次：两种适配器 × 种子 42, 43）
for s in 42 43; do
  .venv/bin/python -B -m har.soft_prompt train --mode plain --train-subjects 17 --patch-size 8 --seed "$s" --device cuda
  .venv/bin/python -B -m har.cross_attention train --train-subjects 17 --patch-size 8 --seed "$s" --device cuda
done

# 步骤 9 预备：官方测试集数值文本特征（2,947 窗）
.venv/bin/python -B -m har.numeric_text extract --device cuda --batch-size 8 --split test
```

训练产物写入 `runs/<run_id>/`：数值文本为 `head.pt`，两种适配器为 `adapter.pt`。运行编号由方法、人数、片段长度、种子与精度组成，例如 `cross-attention-17-p8-s42-bfloat16`。`--resume` 使用同一运行编号从最近保存的轮次续训。

完成训练后，用统一入口评估活动识别、时间问答与 ARC-Easy，并生成主表与图表：

```bash
# 全量正式评分，产出 results.csv 与 runs/eval/
HF_HUB_OFFLINE=1 python3 -B -m har.evaluate all --device cuda --feature-device cuda --eval-dir runs/eval

# 本机生成 5 组正式图表（PNG + PDF）
.venv/bin/python -B -m har.plot_results
```

评分读取 [results.csv](../results.csv) 的同一分母：活动识别使用官方 9 名测试者的 2,947 个窗口；时间问答要求四题全对；ARC-Easy 为 570 道配对固定无关窗口的选择题。全部数字以 [results.csv](../results.csv) 与 [report/main.pdf](../report/main.pdf) 为准。

## 五、报告图表、课程海报与网页演示

### 1. 报告图表与 PDF

`report/build_figures.py` 从正式评估数据生成 6 份矢量图，`latexmk` 编译英文报告。

```bash
uv pip install --python .venv/bin/python -r requirements-visuals.txt
PYTHONPATH=. .venv/bin/python -B report/build_figures.py
cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex && cd ..
```

图表写入 `report/figures/`，编译产物为 [report/main.pdf](../report/main.pdf)。需要清理 LaTeX 中间文件时，可在 `report/` 执行 `latexmk -c`。

### 2. 课程海报

课程模板海报由 Node.js 填写 `materials/Poster_LLM.pptx`，并调用 Python 生成配图与二维码。Python 依赖见 `requirements-visuals.txt`。

```bash
uv pip install --python .venv/bin/python -r requirements-visuals.txt
npm --prefix poster/tools install
node poster/tools/build_course_template.mjs --python .venv/bin/python
.venv/bin/python -B poster/tools/verify_course_template.py \
  poster/course-template/csc5051-b12-poster-course-template.pptx
```

在 macOS 上可用 Microsoft PowerPoint 将 PowerPoint 导出为打印 PDF：

```bash
osascript poster/tools/export_course_template.applescript \
  "$PWD/poster/course-template/csc5051-b12-poster-course-template.pptx" \
  "$PWD/poster/course-template/csc5051-b12-poster-course-template.pdf"
```

输出为 [PowerPoint](../poster/course-template/csc5051-b12-poster-course-template.pptx) 与 [打印 PDF](../poster/course-template/csc5051-b12-poster-course-template.pdf)。二维码分别指向交互式网页与 GitHub 仓库。

### 3. 交互式网页演示

网页数据由 `demo/build_demo_data.py` 从 `runs/eval/` 与正式运行记录重新生成。

```bash
.venv/bin/python -B demo/build_demo_data.py
python3 -m http.server 8000 --directory demo
```

在浏览器打开 `http://localhost:8000`。线上版本为 [https://jackknifer.github.io/imu-llm-adapters/](https://jackknifer.github.io/imu-llm-adapters/)，由 `.github/workflows/pages.yml` 在推送到 `main` 时部署 `demo/` 目录。
