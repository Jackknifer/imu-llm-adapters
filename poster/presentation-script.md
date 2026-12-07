# CSC5051 B12 Poster Presentation Script

Poster: [PowerPoint](course-template/csc5051-b12-poster-course-template.pptx) · [Print PDF](course-template/csc5051-b12-poster-course-template.pdf)

Metrics come from [results.csv](../results.csv) and the formal predictions in `runs/eval/`. The main pitch follows the poster from the top research question and KPI strip through Panels 1 to 5. It contains approximately 530 words; speaking time depends on delivery. The poster QR codes link to the [live interactive demo](https://jackknifer.github.io/imu-llm-adapters/) and the [GitHub repository](https://github.com/Jackknifer/imu-llm-adapters).

## Four-minute pitch

### 0:00–0:35 · Research question and headline KPIs

Can a frozen language model recognize a new user’s motion while retaining its text accuracy? We study this question using smartphone accelerometer windows from UCI HAR. Each window contains 128 samples on three axes, covering 2.56 seconds and one of six activities.

We separate subjects into 17 for training, four for validation and nine for the official test set. All methods share the same frozen Qwen2.5-1.5B-Instruct backbone. We complete 40 runs across two random seeds, selecting checkpoints by validation activity macro-F1. The top KPI cards summarize our main takeaway: late cross-attention reaches 0.7935 macro-F1 while keeping 90.44 percent ARC-Easy accuracy at 3.12 GiB VRAM.

### 0:35–1:25 · Main trade-off and subject scaling (Panels 1–2)

Panel 1 compares activity recognition and text retention across all 17-subject models. Halving the pooling stride from 16 to eight adds zero parameters and lifts plain soft prompts to 0.7997 activity F1, but collapses ARC-Easy accuracy to 41.84 percent. Cross-attention at p8 reaches 0.7935 macro-F1 while preserving 90.44 percent ARC accuracy, versus 90.70 percent for text-only Qwen, with only 0.44 percent of answers changed.

ARC uses 570 questions paired with fixed unrelated training windows. This measures language interference; it does not establish general sensor-grounded question answering.

Panel 2 shows scaling and per-subject generalization. On the left, p16 cross-attention climbs monotonically from 0.5740 with four training subjects to 0.7246 with 17, whereas numerical text destabilizes at 17 subjects. On the right, cross-attention beats soft prompts on eight of the nine held-out test subjects.

### 1:25–2:20 · Three signal interfaces (Panel 3)

Panel 3 shows where the sensor stream enters each model. Numerical text serializes 128 CSV rows, about 2,400 tokens per window, and trains only a six-class head. Soft prompts use a convolutional encoder and projection to prepend signal tokens before the activity question across all 28 layers, perturbing the frozen output head.

Cross-attention shares the same encoder architecture and inserts one four-head, eight-dim residual block between Qwen layers 23 and 24, using zero-based numbering. Layers 0 through 23 process pure text only, guaranteeing bit-exact text behavior when no signal is attached.

The two adapters train 110,086 and 112,646 parameters. On our MI308X GPU, cross-attention p8 uses 3.12 GiB peak training memory and runs at 812 windows per second.

### 2:20–3:15 · Auxiliary supervision and reversal test (Panel 4)

Panel 4 compares two same-window auxiliary controls sharing exact half-window variance labels and the same loss weight on p16 soft prompts.

At 17 training subjects, a direct FP32 binary head raises activity F1 by 0.1219, from 0.6087 to 0.7306, lifting walking recall from 18.5 to 75.4 percent. In contrast, English temporal QA drops activity F1 to 0.5088 yet rescues ARC-Easy accuracy by 35.3 percentage points, from 45.26 to 80.53 percent, showing a double dissociation.

We also run a four-question forward and reversed variability check. Across 16 evaluated soft-prompt runs, all-four-correct rates stay between 0.00 and 0.98 percent, below the 6.25 percent independent random reference, with 47.2 to 49.1 percent exact BF16 logit ties in the top QA run.

### 3:15–4:00 · Failure case and limitations (Panel 5)

Panel 5 shows a real test window from subject nine, test:878. Cross-attention p8 predicts walking with 97.1 percent confidence even though the true label is walking upstairs, because regular half-second vertical peaks mimic level gait.

Four caveats bound our findings: 50 percent window overlap within subjects, subject and window co-scaling, unrelated-sensor ARC scope, and a single frozen 1.5B backbone trained for eight activity-selected epochs. Broader sensor-grounded QA remains unverified. Thank you.

## Ninety-second pitch

We compare three ways to connect smartphone accelerometer signals to a frozen Qwen2.5-1.5B-Instruct model: numerical text, soft prompts and late-layer cross-attention. UCI HAR subjects are separated into training, validation and official test groups. We complete 40 runs with two seeds.

With eight samples per patch, cross-attention reaches 0.7935 activity macro-F1 and 90.44 percent ARC-Easy accuracy. Soft prompts reach 0.7997 F1 and 41.84 percent ARC accuracy. Text-only Qwen scores 90.70 percent. ARC questions use unrelated sensor windows, measuring text retention under that condition.

For auxiliary supervision, a direct binary head raises soft-prompt F1 from 0.6087 to 0.7306 at 16-sample patches. English temporal QA reaches 0.5088 F1 and 80.53 percent ARC accuracy. Four-question forward/reversed consistency stays below one percent across the evaluated soft-prompt runs.

Our displayed failure is an upstairs window classified as walking with 97.1 percent confidence. The study covers one dataset, one backbone and two seeds. Wider sensor-grounded question answering remains unverified.

## Questions and answers

1. **Why is four-question QA below the 6.25 percent random reference?**

   The reference assumes four independent random answers. Observed model answers depend on each other. Plain soft prompts usually choose A in every condition, while correct answers must change when the signal is reversed. Frequent exact BF16 A/B score ties are also observed in the highest-scoring QA run. Their causal contribution requires a comparison with controlled output precision. Checkpoints were selected by activity validation F1.

2. **Why does temporal QA improve ARC retention?**

   At 17 subjects and p16, ARC accuracy is 80.53 percent with QA and 45.26 percent with activity-only soft prompts. QA gradients pass through the frozen language output head. This provides a possible explanation for the difference, but the experiment does not establish the mechanism.

3. **Why does binary supervision improve activity recognition?**

   Binary and QA training use the same variability label and loss weight. Their readouts and gradient paths differ. Binary training improves mean activity F1 by 0.1219 in the 17-subject setting. Identifying which implementation difference causes the gain requires further controls.

4. **Why does a shorter patch help?**

   Average pooling over eight samples produces 16 signal tokens per window, compared with eight tokens for 16-sample pooling. This preserves greater temporal resolution without changing parameter count. Both adapters improve activity F1 in this comparison; the study does not isolate a specific gait feature responsible for the gain.

5. **Why does cross-attention use less training memory here?**

   Its first 24 frozen layers process only the question text. The trainable signal module enters near the end. Soft prompts insert signal tokens into all 28 layers. The recorded 17-subject p8 comparison uses 3.12 GiB for cross-attention and 4.62 GiB for soft prompts on MI308X.

6. **How can the results be checked?**

   Subject lists, model revisions, seeds, checkpoint-selection rules and run identifiers are recorded. The 40-row summary can be checked against saved activity, temporal-QA and ARC predictions. The report includes the complete run table. Code, the 40-row summary and the interactive demo are available at the [GitHub repository](https://github.com/Jackknifer/imu-llm-adapters) and [project page](https://jackknifer.github.io/imu-llm-adapters/).
