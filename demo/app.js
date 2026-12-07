"use strict";

const $ = (id) => document.getElementById(id);
const pct = (value, places = 2) => `${(100 * value).toFixed(places)}%`;
const f1 = (value, places = 4) => value.toFixed(places);
const integer = (value) => value.toLocaleString("en-US");
const escapeHtml = (value) => String(value).replace(/[&<>"']/g, (c) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
})[c]);

/* Luminous academic palette synced with report/publication_figures.py */
const PALETTE = {
  numeric_text: "#627184",
  plain: "#C94B6B",
  cross_attention: "#2B6CB0",
  qa: "#B9651B",
  binary: "#198771",
  text_only: "#334155"
};
const AXIS_COLORS = ["#2B6CB0", "#D15B78", "#1E9B82"]; // X, Y, Z synced with publication_figures.py
const TABS = ["overview", "signals", "retention", "scaling"];
const STORAGE_KEY = "csc5051_b12_demo_lang";

const I18N = {
  en: {
    pageTitle: "Teaching a Frozen LLM to Read Accelerometers · CSC5051 B12",
    skip: "Skip to content",
    paperPdf: "Paper PDF",
    paperPdfShort: "PDF",
    githubCode: "GitHub Code",
    githubCodeShort: "Code",
    kicker: "CUHK-SZ · CSC5051 B12 · UCI HAR & ARC-EASY",
    paperTitle: "Teaching a Frozen LLM to Read Accelerometers",
    paperSubtitle: "Comparing Numerical Text, Soft Prompts, and Late-Layer Cross-Attention on Qwen2.5\u20111.5B\u2011Instruct",
    authorName: "XUE Yantong",
    corpusMeta: "40 formal runs · 2,947 test windows · 570 ARC-Easy questions",
    kpiF1Label: "Cross-Attention Activity F1",
    kpiF1Sub: "p=8 · 17 subjects · 2-seed mean",
    kpiArcLabel: "ARC-Easy Retention",
    kpiArcSub: "vs. 90.70% text-only Qwen",
    kpiChangedFmt: (v) => `(${v} changed)`,
    kpiMemLabel: "Peak Training VRAM",
    kpiMemSub: "812 win/s · vs. 4.62 GiB soft prompt",
    tabOverview: "Overview & Trade-off",
    tabOverviewShort: "Overview",
    tabSignals: "Signal & Interfaces",
    tabSignalsShort: "Signals",
    tabRetention: "Text Retention",
    tabRetentionShort: "ARC-Easy",
    tabScaling: "Scaling & Temporal QA",
    tabScalingShort: "Scaling",
    loading: "Loading experiment measurements…",
    loadError: (msg) => `Could not load course experiment data. ${msg}`,

    ovTitle: "Activity recognition vs. text retention",
    ovLede: "Co-primary metrics are unseen-subject activity macro-F1 (six unequal classes) and ARC-Easy retention, weighed against sequence length and GPU cost. Numerical text is a strong high-token baseline (2,327–2,455 tokens/window); p=8 is a zero-parameter patch-stride ablation confirmed on validation.",
    fig1Tag: "Figure 1",
    fig1Title: "Activity F1 vs. ARC-Easy trade-off",
    fig1Meta: "17 subjects · 2 seeds",
    fig1Caption: "Marker area scales with trainable parameters. Select any point to inspect exact metrics and token length.",
    inspectLabel: "Selected configuration",
    scatterYAxis: "ARC-Easy accuracy (%)",
    scatterXAxis: "Activity macro-F1",
    textOnlyRef: (v) => `Text-only Qwen (${v})`,
    scatterAria: "Activity macro-F1 versus ARC-Easy accuracy across seven 17-subject configurations",
    metricF1: "Activity macro-F1",
    metricArc: "ARC-Easy accuracy",
    specInput: "Signal input",
    specChanged: "Answers changed",
    specParams: "Trainable parameters",
    specMemTrain: "Peak training VRAM",
    specMemExtract: "Feature extraction VRAM",
    specSpeedTrain: "Training throughput",
    specSpeedExtract: "Extraction speed",
    specSeeds: "Seed 42 / 43 F1",
    inputNone: "None",
    inputNumeric: "2,327–2,455 tok",
    inputPatchesFmt: (n) => `${n} patches`,
    unitWinSec: "win/s",
    unitKTokSec: "k tok/s",

    tab1Tag: "Table 1",
    tab1Title: "Full 17-subject comparison",
    tab1Meta: "2,947 test windows · 570 ARC-Easy questions",
    tblHeaders: ["Interface", "Input", "Macro-F1", "HAR acc.", "ARC-Easy", "Changed", "Params", "Peak GiB"],
    tblFoot: "* Numerical text extracts frozen Qwen features on GPU (662 s for train+val) and fits a linear head on CPU. p=8 is a zero-parameter patch-stride ablation confirmed on validation.",

    sigTitle: "One signal, three interfaces",
    sigLede: "Select an official UCI HAR test window to inspect its 128-sample three-axis acceleration trace, patch stride, and six-class predictions across three interfaces.",
    sigPickerLabel: "Sample test windows (12)",
    totalAccel: "Total acceleration (g) · 50 Hz · 2.56 s",
    patchOff: "Raw",
    patch16: "p=16 (8 patches)",
    patch8: "p=8 (16 patches)",
    sigIdFmt: (wid, sid) => `${wid} · Subject ${sid} · Official test`,
    sigSettingFmt: (p) => `17 subjects · seed 42 · adapters p=${p}`,
    fig2Tag: "Comparison",
    ifacePredTitle: "Interface predictions & cost",
    rows128: "128 rows",
    descNumeric: (tok) => `128 CSV rows plus the activity prompt produce ${tok} text tokens; a linear head reads the final token.`,
    descPlain: (n) => `${n} pooled signal patches are prepended to the 8-token prompt across all 28 decoder layers.`,
    descCross: (n) => `The 8 text tokens attend to ${n} signal patches via one residual cross-attention block between layers 23 and 24 (0-indexed).`,
    trainableFmt: (n) => `${n} trainable`,
    peakTrainFmt: (g) => `${g} GiB peak`,
    peakExtractFmt: (g) => `${g} GiB extraction`,
    correct: "Correct",
    wrong: "Wrong",

    retTitle: "Does adding the sensor change science answers?",
    retLede: "Each ARC-Easy validation item is paired with an unrelated training accelerometer window. Attaching a sensor adapter should leave the frozen LLM's answers on unrelated text questions unchanged.",
    fig3Tag: "Figure 2",
    fig3Title: "Accuracy vs. answers changed",
    fig3Meta: "570 questions · 17 training subjects · 2-seed means",
    legAcc: "Accuracy",
    legChg: "Answers changed",
    arcColAcc: "Acc.",
    arcColChg: "Changed",
    fig3Caption: "Answer change rate is measured against frozen, text-only Qwen on the same 570 validation questions.",
    caseBrowserTag: "Case Inspector",
    caseBrowserTitle: "ARC-Easy question browser",
    filterFlipped: "Soft prompt flipped wrong (8)",
    filterAll: "All sample items (12)",
    prevQ: "Previous question",
    nextQ: "Next question",
    origEnNote: "",
    answerKeyFmt: (gold) => `Answer key: <b>${gold}</b> · adapters p=8, seed 42`,
    optCol: "Option",
    arcOutcome: (letter, ok) => `${letter} · ${ok ? "correct" : "wrong"}`,
    pairedTitle: "Paired unrelated sensor window",
    pairedMeta: (wid, sid, act) => `${wid} · S${sid} · ${act} · unrelated training window`,

    scaleTitle: "Data scaling & temporal QA diagnostics",
    scaleLede: "Adjust training subjects to inspect scaling and per-class errors. Reverse a real accelerometer trace to check half-window variances, four-question consistency, and BF16 logit ties.",
    fig4Tag: "Figure 3",
    fig4Title: "Data scaling",
    fig4Meta: "p=16 adapters",
    trainSubjLabel: "Training subjects",
    subjCountFmt: (n) => `${n} subjects`,
    effYAxis: "Activity macro-F1",
    effXAxis: "Training subjects",
    fig4Caption: "Filled circles show two-seed means; open circles show seeds 42 and 43. Numerical text is strong at 8–12 subjects (0.7141 at 12) but seed-sensitive at 17; binary supervision was run at 4 and 17 subjects.",
    foldSeeds: "Exact seed scores at selected subject count",
    seedTblHeaders: ["Interface", "Seed 42", "Seed 43", "Mean"],

    fig5Tag: "Figure 4",
    fig5Title: "Confusion matrix",
    matrixSizeFmt: (n) => `${n} training subjects`,
    patchLabel: "Patch",
    seedLabel: "Seed",
    matrixCaption: "Rows: true activity · columns: predicted activity (tap any cell)",
    matrixTrueHdr: "True",
    matrixReading: (tAct, pAct, n, total, share) => `True ${tAct} → predicted ${pAct}: ${n} / ${total} windows (${share}).`,
    foldSubjects: "Macro-F1 by official test subject",
    subjPanelNote: (seed) => `Macro-F1 across the 9 official test subjects · seed ${seed}`,
    windowsUnit: "windows",

    fig6Tag: "Figure 5",
    qaLabTitle: "Temporal QA reversal lab",
    qaCase0: "test:520 · Official test",
    qaCase1: "train:951 · Training illustration",
    orderOriginal: "Original",
    orderReversed: "Reversed",
    flipBtnOriginal: "Original → Flip to Reversed",
    flipBtnReversed: "Reversed → Restore Original",
    qaOrderFmt: (ord) => `${ord} order · acceleration (g)`,
    halfA: "First half (A, 0–1.28 s) variance",
    halfB: "Second half (B, 1.28–2.56 s) variance",
    fourQTitle: "Four reversal questions",
    fourQNote: "A = first half (0–1.28 s) · B = second half (1.28–2.56 s)",
    qaTblHdr: ["Order · question", "Gold", "Soft prompt", "+ Temporal QA"],
    qaTblHdrTrain: ["Order · question", "Gold"],
    qGreater: "greater",
    qLower: "lower",
    tieTag: "tie",
    qaNoteMeasured: "Values in brackets show [logit A, logit B] for 17 subjects, p=16, seed 43. Exact ties break to A.",
    qaNoteTrain: "Training illustration from the poster motivation figure. Gold answers follow directly from the half-window variances; archived model logits cover the official test split.",

    diag1Title: "Auxiliary objective dissociation",
    diag1Metric1: "+ Binary · activity F1 gain",
    diag1Metric2: "+ Temporal QA · ARC-Easy",
    diag1Body: (plainArc, qaArc) => `At 17 subjects and p=16, binary supervision adds +0.1219 to soft-prompt activity F1 while preserving moderate text accuracy. Temporal QA raises ARC-Easy from ${plainArc} to ${qaArc}, but lowers activity F1 to 0.5088.`,
    diag2Title: "Reversal consistency & BF16 ties",
    diag2Metric1: (runs) => `All 4 correct · ${runs} scored runs`,
    diag2Metric2: "Exact A/B logit ties · best run",
    diag2Body: (best, total) => `Even the top temporal QA run passes all four forward/reversed questions on only ${best} of ${total} eligible test windows. Nearly half of A/B logit pairs tie exactly in BF16.`,
    foldTies: "Exact BF16 tie counts across the four conditions",
    tieTblHdr: ["Condition", "Equal / total", "Tie rate"],
    condNames: {
      forward_greater: "Original · greater",
      forward_lower: "Original · lower",
      reversed_greater: "Reversed · greater",
      reversed_lower: "Reversed · lower"
    },

    footerMeta: "CUHK-SZ · CSC5051 B12 · UCI HAR & ARC-Easy",
    downloadData: "Download archived JSON",

    methods: {
      numeric_text: "Numerical text",
      plain: "Soft prompt",
      qa: "+ Temporal QA",
      binary: "+ Binary",
      cross_attention: "Cross-attention",
      text_only: "Text-only Qwen"
    },
    scatterShort: {
      numeric_text: "Numeric",
      soft_prompt_p16: "Soft · p=16",
      soft_prompt_p8: "Soft · p=8",
      cross_attention_p16: "Cross · p=16",
      cross_attention_p8: "Cross · p=8",
      soft_prompt_qa_p16: "+ Temporal QA",
      soft_prompt_binary_p16: "+ Binary"
    },
    activities: {
      WALKING: "Walking",
      WALKING_UPSTAIRS: "Upstairs",
      WALKING_DOWNSTAIRS: "Downstairs",
      SITTING: "Sitting",
      STANDING: "Standing",
      LAYING: "Laying"
    },
    shortActivities: ["Walk", "Up", "Down", "Sit", "Stand", "Lay"],
    windowNotes: {
      "test:755": ["Five correct", "All five configurations identify walking downstairs."],
      "test:878": ["Stair error", "Cross-attention predicts level walking at both patch sizes."],
      "test:797": ["Posture confusion", "Both cross-attention runs predict standing for this seated subject."],
      "test:2020": ["Patch effect", "Cross-attention changes from walking at p=16 to the correct downstairs label at p=8."],
      "test:2319": ["Interface split", "Cross-attention identifies walking. Numerical text and plain soft prompt predict upstairs."],
      "test:520": ["Reversal case", "The temporal QA lab uses this seated window. Shorter patches also correct the cross-attention activity prediction."],
      "test:1222": ["Standing", "All five activity classifiers identify the standing posture."],
      "test:2859": ["Laying", "All five configurations identify the laying posture."],
      "test:289": ["Climbing stairs", "All five configurations recognize the ascent."],
      "test:994": ["Level walking", "All five configurations agree on level walking for subject 10."],
      "test:2360": ["Both improve", "Both adapters change from walking to the correct downstairs label at p=8."],
      "test:1645": ["Interface split", "Only cross-attention at p=8 identifies the descent among these five runs."]
    }
  },

  zh: {
    pageTitle: "让冻结大语言模型读懂加速度计信号 · CSC5051 B12",
    skip: "跳至正文",
    paperPdf: "论文 PDF",
    paperPdfShort: "论文",
    githubCode: "GitHub 代码",
    githubCodeShort: "代码",
    kicker: "香港中文大学（深圳）· CSC5051 B12 · UCI HAR 与 ARC-Easy",
    paperTitle: "让冻结大语言模型读懂加速度计信号",
    paperSubtitle: "在 Qwen2.5\u20111.5B\u2011Instruct 上比较数值文本、软提示与深层交叉注意力接口",
    authorName: "薛焱桐 (XUE Yantong)",
    corpusMeta: "40 次正式运行 · 2,947 条测试窗口 · 570 道 ARC-Easy 题目",
    kpiF1Label: "交叉注意力活动 F1",
    kpiF1Sub: "p=8 · 17 名受试者 · 双种子均值",
    kpiArcLabel: "ARC-Easy 文本保持",
    kpiArcSub: "纯文本 Qwen 基线为 90.70%",
    kpiChangedFmt: (v) => `（改判 ${v}）`,
    kpiMemLabel: "训练峰值显存",
    kpiMemSub: "812 窗口/秒 · 软提示 p=8 为 4.62 GiB",
    tabOverview: "总览与权衡",
    tabOverviewShort: "总览",
    tabSignals: "信号与接口",
    tabSignalsShort: "信号",
    tabRetention: "文本保持",
    tabRetentionShort: "文本保持",
    tabScaling: "数据扩展与时间问答",
    tabScalingShort: "扩展与问答",
    loading: "正在载入正式实验数据⋯⋯",
    loadError: (msg) => `无法载入实验数据。${msg}`,

    ovTitle: "活动识别与文本保持权衡",
    ovLede: "两项并列主指标为未见受试者活动宏平均 F1（六类样本不均衡）与 ARC-Easy 文本保持率，同时衡量输入词元数与显存开销。数值文本是高词元强基线（每窗 2,327～2,455 词元）；p=8 为验证集支持的零新增参数分块消融。",
    fig1Tag: "图 1",
    fig1Title: "活动识别 F1 与 ARC-Easy 权衡",
    fig1Meta: "17 名受试者 · 2 个随机种子",
    fig1Caption: "散点面积按可训练参数量缩放。点击或选择任意配置可查看详细指标与信号输入长度。",
    inspectLabel: "当前选定配置",
    scatterYAxis: "ARC-Easy 准确率（%）",
    scatterXAxis: "活动宏平均 F1",
    textOnlyRef: (v) => `纯文本 Qwen（${v}）`,
    scatterAria: "七组 17 受试者配置的活动宏平均 F1 与 ARC-Easy 准确率权衡散点图",
    metricF1: "活动宏平均 F1",
    metricArc: "ARC-Easy 准确率",
    specInput: "信号输入长度",
    specChanged: "答案改判率",
    specParams: "可训练参数量",
    specMemTrain: "训练峰值显存",
    specMemExtract: "特征提取峰值显存",
    specSpeedTrain: "训练吞吐量",
    specSpeedExtract: "特征提取速度",
    specSeeds: "种子 42 / 43 F1",
    inputNone: "无",
    inputNumeric: "2,327～2,455 词元",
    inputPatchesFmt: (n) => `${n} 个分块`,
    unitWinSec: "窗口/秒",
    unitKTokSec: "k token/秒",

    tab1Tag: "表 1",
    tab1Title: "17 名受试者完整对比",
    tab1Meta: "2,947 条测试窗口 · 570 道 ARC-Easy 题目",
    tblHeaders: ["接口配置", "信号输入", "宏平均 F1", "活动准确率", "ARC-Easy", "改判率", "参数量", "峰值显存 (GiB)"],
    tblFoot: "* 数值文本先在 GPU 上提取冻结 Qwen 特征（训练+验证共 662 s），再于 CPU 上拟合线性头。p=8 为验证集支持的零新增参数分块消融。",

    sigTitle: "同一信号，三种接口",
    sigLede: "选择官方 UCI HAR 测试窗口，查看其 128 采样点三轴加速度波形、分块步长，以及三种接口的六分类概率分布。",
    sigPickerLabel: "代表性测试窗口（12 条）",
    totalAccel: "合加速度（g）· 50 Hz · 2.56 s",
    patchOff: "原始波形",
    patch16: "p=16（8 块）",
    patch8: "p=8（16 块）",
    sigIdFmt: (wid, sid) => `${wid} · 受试者 ${sid} · 官方测试集`,
    sigSettingFmt: (p) => `17 名受试者 · 种子 42 · 适配器 p=${p}`,
    fig2Tag: "接口对比",
    ifacePredTitle: "接口预测与开销",
    rows128: "128 行序列",
    descNumeric: (tok) => `128 行 CSV 数值与活动问句共占 ${tok} 个文本词元，由线性分类头读取末位表征。`,
    descPlain: (n) => `${n} 个池化信号分块拼接在 8 词元问句之前，经过全部 28 层解码器。`,
    descCross: (n) => `8 个文本词元在 0 索引第 23 层与第 24 层之间，通过一层残差交叉注意力模块读取 ${n} 个信号分块。`,
    trainableFmt: (n) => `${n} 可训练参数`,
    peakTrainFmt: (g) => `${g} GiB 训练峰值`,
    peakExtractFmt: (g) => `${g} GiB 特征提取`,
    correct: "正确",
    wrong: "误判",

    retTitle: "接入传感器会改变科学问答结果吗？",
    retLede: "每道 ARC-Easy 验证题均配对一条无关的训练加速度窗口。接入传感器适配器后，冻结大模型对无关科学题的回答应尽量保持不变。",
    fig3Tag: "图 2",
    fig3Title: "准确率与答案改判率对比",
    fig3Meta: "570 道题目 · 17 名训练受试者 · 双种子均值",
    legAcc: "准确率",
    legChg: "答案改判率",
    arcColAcc: "准确率",
    arcColChg: "改判率",
    fig3Caption: "改判率以相同 570 道验证题上的纯文本冻结 Qwen 输出为参照计算。",
    caseBrowserTag: "逐题检视",
    caseBrowserTitle: "ARC-Easy 考题浏览器",
    filterFlipped: "软提示改错（8 题）",
    filterAll: "全部示例（12 题）",
    prevQ: "上一题",
    nextQ: "下一题",
    origEnNote: "ARC-Easy 英文原题",
    answerKeyFmt: (gold) => `标准答案：<b>${gold}</b> · 适配器 p=8，种子 42`,
    optCol: "选项",
    arcOutcome: (letter, ok) => `${letter} · ${ok ? "正确" : "错误"}`,
    pairedTitle: "配对的无关传感器窗口",
    pairedMeta: (wid, sid, act) => `${wid} · S${sid} · ${act} · 与题干无关的训练窗口`,

    scaleTitle: "数据扩展与时间问答诊断",
    scaleLede: "拖动训练受试者数量以观察数据扩展趋势与混淆矩阵；翻转真实加速度波形，检验前后半窗方差对调、四题一致性与 BF16 logit 平票现象。",
    fig4Tag: "图 3",
    fig4Title: "数据扩展曲线",
    fig4Meta: "p=16 适配器",
    trainSubjLabel: "训练受试者数量",
    subjCountFmt: (n) => `${n} 名受试者`,
    effYAxis: "活动宏平均 F1",
    effXAxis: "训练受试者数量",
    fig4Caption: "实心圆点表示双种子均值，空心圆点表示种子 42 与 43。数值文本在 8～12 人时表现较强（12 人达 0.7141），但在 17 人时种子波动较大；二分类对照在 4 人与 17 人下评估。",
    foldSeeds: "展开当前规模下的逐种子成绩",
    seedTblHeaders: ["接口", "种子 42", "种子 43", "均值"],

    fig5Tag: "图 4",
    fig5Title: "6×6 混淆矩阵",
    matrixSizeFmt: (n) => `${n} 名训练受试者`,
    patchLabel: "分块",
    seedLabel: "种子",
    matrixCaption: "行：真实活动 · 列：预测活动（点击任意单元格查看明细）",
    matrixTrueHdr: "真实",
    matrixReading: (tAct, pAct, n, total, share) => `真实${tAct} → 预测${pAct}：${n} / ${total} 条窗口（${share}）。`,
    foldSubjects: "展开 9 名官方测试受试者的宏平均 F1",
    subjPanelNote: (seed) => `9 名官方测试受试者各自的宏平均 F1 · 种子 ${seed}`,
    windowsUnit: "条窗口",

    fig6Tag: "图 5",
    qaLabTitle: "时间问答正倒序反转实验台",
    qaCase0: "test:520 · 官方测试案例",
    qaCase1: "train:951 · 训练集示例",
    orderOriginal: "正序",
    orderReversed: "倒序",
    flipBtnOriginal: "当前正序 · 切换为倒序",
    flipBtnReversed: "当前倒序 · 恢复为正序",
    qaOrderFmt: (ord) => `${ord}播放 · 三轴加速度（g）`,
    halfA: "前半窗方差（A，0～1.28 s）",
    halfB: "后半窗方差（B，1.28～2.56 s）",
    fourQTitle: "四道反转一致性问句",
    fourQNote: "A = 前半窗（0～1.28 s）· B = 后半窗（1.28～2.56 s）",
    qaTblHdr: ["时序 · 问句", "真值", "软提示", "+ 时间问答"],
    qaTblHdrTrain: ["时序 · 问句", "真值"],
    qGreater: "更大",
    qLower: "更小",
    tieTag: "平票",
    qaNoteMeasured: "括号内为 [logit A, logit B]（17 名受试者，p=16，种子 43）。严格相等时默认取 A。",
    qaNoteTrain: "海报动机图所用的训练窗口示例。标准答案由前后半窗精确方差唯一决定；已保存的模型 logit 覆盖官方测试集。",

    diag1Title: "两类辅助目标的分离现象",
    diag1Metric1: "+ 普通二分类 · 活动 F1 增益",
    diag1Metric2: "+ 时间问答 · ARC-Easy 准确率",
    diag1Body: (plainArc, qaArc) => `在 17 名受试者与 p=16 设置下，普通二分类监督使软提示活动 F1 提高 +0.1219；时间问答将 ARC-Easy 从 ${plainArc} 提升至 ${qaArc}，却使活动 F1 降至 0.5088。`,
    diag2Title: "反转一致性与 BF16 平票率",
    diag2Metric1: (runs) => `四题全对率 · ${runs} 次评分运行`,
    diag2Metric2: "A/B 严格平票率 · 最优运行",
    diag2Body: (best, total) => `即便是最优时间问答运行，在 ${total} 条符合条件的测试窗口中也仅有 ${best} 条答对全部四题；BF16 精度下近半数 A/B logit 完全相等。`,
    foldTies: "展开四类问句条件下的精确 BF16 平票统计",
    tieTblHdr: ["问句条件", "平票数 / 总数", "平票率"],
    condNames: {
      forward_greater: "正序 · 波动更大",
      forward_lower: "正序 · 波动更小",
      reversed_greater: "倒序 · 波动更大",
      reversed_lower: "倒序 · 波动更小"
    },

    footerMeta: "CUHK-SZ · CSC5051 B12 · UCI HAR 与 ARC-Easy",
    downloadData: "下载归档 JSON 数据",

    methods: {
      numeric_text: "数值文本",
      plain: "软提示",
      qa: "+ 时间问答",
      binary: "+ 普通二分类",
      cross_attention: "交叉注意力",
      text_only: "纯文本 Qwen"
    },
    scatterShort: {
      numeric_text: "数值文本",
      soft_prompt_p16: "软提示 p=16",
      soft_prompt_p8: "软提示 p=8",
      cross_attention_p16: "交叉 p=16",
      cross_attention_p8: "交叉 p=8",
      soft_prompt_qa_p16: "+ 时间问答",
      soft_prompt_binary_p16: "+ 普通二分类"
    },
    activities: {
      WALKING: "步行",
      WALKING_UPSTAIRS: "上楼",
      WALKING_DOWNSTAIRS: "下楼",
      SITTING: "坐姿",
      STANDING: "站姿",
      LAYING: "平躺"
    },
    shortActivities: ["步行", "上楼", "下楼", "坐姿", "站姿", "平躺"],
    windowNotes: {
      "test:755": ["五组全对", "全部五组配置均正确识别出下楼动作。"],
      "test:878": ["楼梯误判", "交叉注意力在两种分块长度下均将该上楼窗口误判为步行。"],
      "test:797": ["静姿混淆", "两组交叉注意力模型均将该受试者的坐姿窗口预测为站姿。"],
      "test:2020": ["分块效应", "交叉注意力在 p=16 时预测为步行，缩短至 p=8 后修正为正确的下楼标签。"],
      "test:2319": ["接口分化", "交叉注意力正确识别步行，而数值文本与软提示均预测为上楼。"],
      "test:520": ["反转案例", "时间问答反转实验采用该坐姿窗口；缩短分块至 p=8 同样修正了交叉注意力的活动预测。"],
      "test:1222": ["站姿", "全部五组活动分类器均正确识别站姿。"],
      "test:2859": ["平躺", "全部五组配置均正确识别平躺姿态。"],
      "test:289": ["上楼", "全部五组配置均正确识别上楼动作。"],
      "test:994": ["平地步行", "对于受试者 10 的该窗口，五组配置一致正确预测为平地步行。"],
      "test:2360": ["双接口改进", "分块长度缩短至 p=8 后，软提示与交叉注意力均由步行修正为正确的下楼标签。"],
      "test:1645": ["接口分化", "在这五组运行中，仅有 p=8 的交叉注意力正确识别出下楼动作。"]
    }
  }
};

function detectInitialLang() {
  const params = new URLSearchParams(location.search);
  const q = params.get("lang");
  if (q === "zh" || q === "en") return q;
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === "zh" || saved === "en") return saved;
  } catch {}
  return "en";
}

const state = {
  lang: detectInitialLang(),
  tab: "overview",
  point: "cross_attention_p8",
  window: 0,
  stride: 8,
  modelPatch: 8,
  arcFilter: "flipped",
  arcIndex: 0,
  size: 17,
  matrixMode: "cross_attention",
  matrixPatch: 16,
  matrixSeed: 42,
  cell: [3, 4],
  qaCase: 0,
  reversed: false
};

let data;

function t() {
  return I18N[state.lang];
}

function config(key) {
  return data.overview.configurations[key];
}

function color(key) {
  return key === "text_only" ? PALETTE.text_only : PALETTE[config(key).mode];
}

function inputBudget(key) {
  if (key === "text_only") return t().inputNone;
  const rec = config(key);
  if (rec.mode === "numeric_text") return t().inputNumeric;
  return t().inputPatchesFmt(128 / rec.patch_size);
}

function methodLabel(key) {
  if (key === "text_only") return t().methods.text_only;
  const rec = config(key);
  const base = t().methods[rec.mode];
  return rec.patch_size ? `${base} · p=${rec.patch_size}` : base;
}

function methodBaseName(mode) {
  return t().methods[mode];
}

function actName(code) {
  return t().activities[code] ?? code;
}

function swatch(key) {
  return `<i class="swatch" style="--method:${color(key)}" aria-hidden="true"></i>`;
}

function optionHtml(value, text) {
  return `<option value="${escapeHtml(value)}">${escapeHtml(text)}</option>`;
}

function renderButtons(id, items, selected) {
  const host = $(id);
  host.innerHTML = items.map(([value, text]) =>
    `<button type="button" data-value="${escapeHtml(value)}" aria-pressed="${String(value) === String(selected)}">${escapeHtml(text)}</button>`
  ).join("");
}

function setPressed(id, selected) {
  for (const btn of $(id).querySelectorAll("button[data-value]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.value === String(selected)));
  }
}

function probability(value) {
  if (value > 0 && value < 0.0001) return "<0.01%";
  return pct(value, value >= 0.01 ? 1 : 2);
}

function trackBar(value, cls = "") {
  const clamped = Math.max(0, Math.min(1, value));
  return `<span class="track" aria-hidden="true"><i class="${cls}" style="width:${(clamped * 100).toFixed(2)}%"></i></span>`;
}

function outcomeTag(correct, text) {
  const label = text ?? (correct ? t().correct : t().wrong);
  return `<span class="outcome${correct ? "" : " wrong"}">${escapeHtml(label)}</span>`;
}

function svgWrap(w, h, title, content, role = "img") {
  return `<svg class="chart" viewBox="0 0 ${w} ${h}" role="${role}" aria-label="${escapeHtml(title)}">${content}</svg>`;
}

function svgLine(x1, y1, x2, y2, cls = "gridline") {
  return `<line class="${cls}" x1="${x1.toFixed(2)}" y1="${y1.toFixed(2)}" x2="${x2.toFixed(2)}" y2="${y2.toFixed(2)}"/>`;
}

function svgText(x, y, value, anchor = "middle", cls = "") {
  return `<text class="${cls}" x="${x.toFixed(2)}" y="${y.toFixed(2)}" text-anchor="${anchor}">${escapeHtml(value)}</text>`;
}

function pathOf(points) {
  return points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`).join(" ");
}

function drawWaveform(id, rows, { patch = 0, halves = false, small = false } = {}) {
  const host = $(id);
  const w = host ? host.clientWidth : 0;
  if (!w) return;
  const h = small ? 96 : Math.max(150, Math.min(235, w * 0.36));
  const l = small ? 28 : 38;
  const r = w - 10;
  const top = small ? 9 : 14;
  const bot = h - (small ? 18 : 24);
  const values = rows.flat();
  const low = Math.min(...values);
  const high = Math.max(...values);
  const rough = (high - low) / (small ? 2 : 4);
  const order = 10 ** Math.floor(Math.log10(rough || 1));
  const step = ([1, 2, 2.5, 5, 10].find((s) => s * order >= rough) ?? 10) * order;
  const min = Math.floor(low / step) * step;
  const max = Math.max(min + step, Math.ceil(high / step) * step);
  const x = (i) => l + (i / rows.length) * (r - l);
  const y = (v) => bot - ((v - min) / (max - min)) * (bot - top);

  let marks = "";
  if (halves) {
    // Synced with report Figure 5(c): soft apricot for First Half (A), ice blue for Second Half (B)
    marks += `<rect x="${l.toFixed(2)}" y="${top}" width="${(x(64) - l).toFixed(2)}" height="${bot - top}" fill="#fef4e8"/>`;
    marks += `<rect x="${x(64).toFixed(2)}" y="${top}" width="${(r - x(64)).toFixed(2)}" height="${bot - top}" fill="#edf5fd"/>`;
  } else if (patch) {
    for (let i = 0; i < rows.length; i += patch) {
      const fill = (i / patch) % 2 ? "#faf8f2" : "#f1ede2";
      marks += `<rect x="${x(i).toFixed(2)}" y="${top}" width="${(x(i + patch) - x(i)).toFixed(2)}" height="${bot - top}" fill="${fill}"/>`;
      if (i > 0) {
        marks += `<line x1="${x(i).toFixed(2)}" y1="${top}" x2="${x(i).toFixed(2)}" y2="${bot}" stroke="#cbc4cf" stroke-dasharray="3 3"/>`;
      }
    }
  }

  for (let v = min; v <= max + step / 10; v += step) {
    marks += svgLine(l, y(v), r, y(v));
    marks += svgText(l - 5, y(v) + 3, Number(v.toFixed(3)), "end");
  }

  const times = small || w < 360 ? [0, 64, 128] : [0, 32, 64, 96, 128];
  for (const i of times) {
    marks += svgLine(x(i), top, x(i), bot);
    const label = `${i === 0 ? "0" : (i / data.overview.sample_rate_hz).toFixed(2)}${i === 128 ? " s" : ""}`;
    marks += svgText(x(i), bot + 14, label, i === 0 ? "start" : i === 128 ? "end" : "middle");
  }

  if (halves) {
    marks += `<line x1="${x(64).toFixed(2)}" x2="${x(64).toFixed(2)}" y1="${top}" y2="${bot}" stroke="#5d5666" stroke-width="1.1" stroke-dasharray="4 3"/>`;
  }

  for (let a = 0; a < AXIS_COLORS.length; a++) {
    const d = pathOf(rows.map((row, i) => [x(i), y(row[a])]));
    marks += `<path d="${d}" fill="none" stroke="${AXIS_COLORS[a]}" stroke-width="${small ? 1.45 : 1.75}" stroke-linecap="round" stroke-linejoin="round"/>`;
  }

  const aria = state.lang === "zh"
    ? `2.56 秒三轴加速度波形${patch ? `，${128 / patch} 个分块` : ""}`
    : `Three-axis acceleration waveform over 2.56 seconds${patch ? `, ${128 / patch} patches` : ""}`;
  host.innerHTML = svgWrap(w, h, aria, marks);
}

/* ── 01 Overview & Trade-off ─────────────────────────────────────── */
function drawScatter() {
  const host = $("scatter");
  const w = host.clientWidth;
  if (!w) return;
  const narrow = w < 440;
  const h = narrow ? 248 : 280;
  const l = 34;
  const r = w - 18;
  const top = 34;
  const bot = h - 38;
  const x = (v) => l + ((v - 0.46) / 0.39) * (r - l);
  const y = (v) => bot - ((v - 0.34) / 0.64) * (bot - top);

  let marks = svgText(l, 15, t().scatterYAxis, "start", "axis-title");
  for (const v of [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) {
    marks += svgLine(l, y(v), r, y(v)) + svgText(l - 7, y(v) + 3, Math.round(v * 100), "end");
  }
  for (const v of [0.5, 0.6, 0.7, 0.8]) {
    marks += svgLine(x(v), top, x(v), bot) + svgText(x(v), bot + 14, v.toFixed(2));
  }
  marks += svgLine(l, bot, r, bot, "axis");
  marks += svgText((l + r) / 2, h - 3, t().scatterXAxis, "middle", "axis-title");

  const baseline = data.overview.text_only.accuracy;
  marks += svgLine(l, y(baseline), r, y(baseline), "baseline");
  marks += svgText(l + 2, y(baseline) - 6, t().textOnlyRef(pct(baseline)), "start", "baseline-label");

  // Carefully positioned label offsets to guarantee zero overlap on 390px mobile & 1440px desktop in both EN & ZH
  const offsets = {
    soft_prompt_qa_p16: [-6, 22, "start"],
    soft_prompt_p16: [0, -14, "middle"],
    numeric_text: [-4, 17, "end"],
    cross_attention_p16: [0, 21, "middle"],
    cross_attention_p8: [6, -15, "end"],
    soft_prompt_binary_p16: [0, 20, "middle"],
    soft_prompt_p8: [-13, 4, "end"]
  };

  for (const [key, rec] of Object.entries(data.overview.configurations)) {
    const cx = x(rec.test_macro_f1);
    const cy = y(rec.arc_accuracy);
    const radius = Math.max(3.6, 9 * Math.sqrt(rec.trainable_parameters / 112646));
    const [dx, dy, anchor] = offsets[key];
    const shortName = t().scatterShort[key];
    const aria = `${methodLabel(key)}, ${t().metricF1} ${f1(rec.test_macro_f1)}, ${t().metricArc} ${pct(rec.arc_accuracy)}`;
    marks += `<g data-point="${key}" role="button" tabindex="0" aria-pressed="${state.point === key}" aria-label="${escapeHtml(aria)}">
      <circle cx="${cx.toFixed(2)}" cy="${cy.toFixed(2)}" r="22" fill="transparent"/>
      <circle class="point-ring" cx="${cx.toFixed(2)}" cy="${cy.toFixed(2)}" r="${(radius + 4).toFixed(2)}" stroke="${color(key)}"/>
      <circle cx="${cx.toFixed(2)}" cy="${cy.toFixed(2)}" r="${radius.toFixed(2)}" fill="${color(key)}" stroke="#ffffff" stroke-width="1.4"/>
      <text class="plot-label" x="${(cx + dx).toFixed(2)}" y="${(cy + dy).toFixed(2)}" text-anchor="${anchor}" style="fill:${color(key)}">${escapeHtml(shortName)}</text>
    </g>`;
  }

  host.innerHTML = svgWrap(w, h, t().scatterAria, marks, "group");
}

function selectPoint(key) {
  state.point = key;
  $("trade-select").value = key;
  for (const dot of $("scatter").querySelectorAll("[data-point]")) {
    dot.setAttribute("aria-pressed", String(dot.dataset.point === key));
  }
  const rec = config(key);
  const numeric = key === "numeric_text";
  const extraction = data.overview.numeric_feature_extraction;
  const mem = numeric ? extraction.peak_memory_gib : rec.peak_memory_gib;
  const rows = [
    [t().specInput, inputBudget(key)],
    [t().specChanged, pct(rec.arc_change_rate)],
    [t().specParams, integer(rec.trainable_parameters)],
    [numeric ? t().specMemExtract : t().specMemTrain, `${mem.toFixed(2)} GiB`],
    [numeric ? t().specSpeedExtract : t().specSpeedTrain, numeric ? `${(extraction.tokens_per_second / 1000).toFixed(1)} ${t().unitKTokSec}` : `${Math.round(rec.train_throughput)} ${t().unitWinSec}`],
    [t().specSeeds, rec.seed_f1.map((v) => f1(v, 4)).join(" / ")]
  ];
  $("trade-details").innerHTML = `<div class="metric-duo">
      <div><strong style="color:${color(key)}">${f1(rec.test_macro_f1)}</strong><small>${escapeHtml(t().metricF1)}</small></div>
      <div><strong>${pct(rec.arc_accuracy)}</strong><small>${escapeHtml(t().metricArc)}</small></div>
    </div>` +
    rows.map(([name, val]) => `<div class="spec-row"><small>${escapeHtml(name)}</small><strong>${escapeHtml(val)}</strong></div>`).join("");
}

function renderSummaryTable() {
  const headers = t().tblHeaders;
  const rows = [
    `<tr><th scope="row">${swatch("text_only")}${escapeHtml(t().methods.text_only)}</th><td>—</td><td>—</td><td>—</td><td>${pct(data.overview.text_only.accuracy)}</td><td>0.00%</td><td>0</td><td>—</td></tr>`
  ];
  for (const [key, rec] of Object.entries(data.overview.configurations)) {
    const mem = rec.peak_memory_gib === null
      ? `${data.overview.numeric_feature_extraction.peak_memory_gib.toFixed(2)}*`
      : rec.peak_memory_gib.toFixed(2);
    const hl = key === "cross_attention_p8" ? ' class="row-highlight"' : "";
    rows.push(`<tr${hl}><th scope="row">${swatch(key)}${escapeHtml(methodLabel(key))}</th><td>${escapeHtml(inputBudget(key))}</td><td>${f1(rec.test_macro_f1)}</td><td>${pct(rec.test_accuracy, 1)}</td><td>${pct(rec.arc_accuracy)}</td><td>${pct(rec.arc_change_rate)}</td><td>${integer(rec.trainable_parameters)}</td><td>${mem}</td></tr>`);
  }
  $("summary-table").innerHTML = `<thead><tr>${headers.map((s) => `<th scope="col">${escapeHtml(s)}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody><tfoot><tr><td colspan="8">${escapeHtml(t().tblFoot)}</td></tr></tfoot>`;
}

/* ── 02 Signal & Interfaces ──────────────────────────────────────── */
function renderSignalPicker() {
  $("signal-picker").innerHTML = data.signal_samples.map((s, i) => {
    const [tag] = t().windowNotes[s.window_id] ?? [s.story_tag, s.story_note];
    const act = actName(s.true_label);
    return `<button class="win-btn" type="button" data-value="${i}" aria-pressed="${i === state.window}" aria-label="${escapeHtml(`${s.window_id}, ${act}, ${tag}`)}"><span>${escapeHtml(act)}</span><small>${escapeHtml(tag)}</small></button>`;
  }).join("");
}

function renderSignals() {
  const sample = data.signal_samples[state.window];
  const p = state.modelPatch;
  setPressed("signal-picker", state.window);
  setPressed("patch-control", state.stride);
  $("signal-id").textContent = t().sigIdFmt(sample.window_id, sample.subject_id);
  $("signal-title").textContent = actName(sample.true_label);
  const [, note] = t().windowNotes[sample.window_id] ?? [sample.story_tag, sample.story_note];
  $("signal-note").textContent = note;
  $("signal-setting").textContent = t().sigSettingFmt(p);
  drawWaveform("signal-wave", sample.acceleration, { patch: state.stride });

  const names = data.overview.activity_names;
  const keys = ["numeric_text", `soft_prompt_p${p}`, `cross_attention_p${p}`];
  $("interface-cards").innerHTML = keys.map((key) => {
    const rec = config(key);
    const probs = sample.probabilities[key];
    const winner = probs.indexOf(Math.max(...probs));
    const correct = names[winner] === sample.true_label;
    const numeric = key === "numeric_text";
    const mem = numeric ? data.overview.numeric_feature_extraction.peak_memory_gib : rec.peak_memory_gib;
    const desc = rec.mode === "numeric_text"
      ? t().descNumeric(integer(sample.numeric_token_count))
      : rec.mode === "plain"
        ? t().descPlain(128 / p)
        : t().descCross(128 / p);
    return `<article class="interface-card" style="--method:${color(key)}">
      <div class="interface-top">
        <h4>${escapeHtml(methodBaseName(rec.mode))}</h4>
        <span class="mini-label mono">${escapeHtml(numeric ? t().rows128 : `p=${p}`)}</span>
      </div>
      <p class="interface-desc">${escapeHtml(desc)}</p>
      <div class="hardware mono">
        <span>${escapeHtml(t().trainableFmt(integer(rec.trainable_parameters)))}</span>
        <span>${escapeHtml(numeric ? t().peakExtractFmt(mem.toFixed(2)) : t().peakTrainFmt(mem.toFixed(2)))}</span>
      </div>
      <div class="prediction">
        <b>${escapeHtml(actName(names[winner]))}</b>
        ${outcomeTag(correct)}
      </div>
      <div class="prob-list">${probs.map((v, i) => {
        const isTrue = names[i] === sample.true_label;
        return `<div class="prob-row${isTrue ? " is-true" : ""}" title="${pct(v, 4)}">
          <span>${escapeHtml(actName(names[i]))}</span>
          ${trackBar(v)}
          <output>${escapeHtml(probability(v))}</output>
        </div>`;
      }).join("")}</div>
    </article>`;
  }).join("");
}

/* ── 03 Text Retention (ARC-Easy) ────────────────────────────────── */
function renderArcBars() {
  const summary = data.arc_retention.summary;
  const header = `<div class="arc-bars-head" aria-hidden="true"><span></span><span></span><span>${escapeHtml(t().arcColAcc)}</span><span>${escapeHtml(t().arcColChg)}</span></div>`;
  $("arc-bars").innerHTML = header + summary.map(({ configuration: key, accuracy, change_rate: changed }) => {
    const rec = key === "text_only" ? null : config(key);
    const title = key === "text_only" ? t().methods.text_only : methodBaseName(rec.mode);
    const sub = key === "text_only"
      ? (state.lang === "zh" ? "无传感器基线" : "Baseline")
      : (rec.patch_size ? `p=${rec.patch_size}` : t().rows128);
    return `<div class="arc-bar-row" style="--method:${color(key)}" aria-label="${escapeHtml(`${methodLabel(key)}, ${t().legAcc} ${pct(accuracy)}, ${t().legChg} ${pct(changed)}`)}">
      <span class="bar-name">${escapeHtml(title)}<small>${escapeHtml(sub)}</small></span>
      <span class="bar-pair">${trackBar(accuracy)}${trackBar(changed, "changed")}</span>
      <output>${pct(accuracy)}</output>
      <output>${pct(changed)}</output>
    </div>`;
  }).join("");
}

function filteredQuestions() {
  return data.arc_retention.cases.filter((c) => state.arcFilter === "all" || c.soft_flipped_wrong);
}

function renderArc() {
  setPressed("arc-filters", state.arcFilter);
  const questions = filteredQuestions();
  if (state.arcIndex >= questions.length) state.arcIndex = 0;
  const c = questions[state.arcIndex];
  const sample = c.paired_window;
  const models = ["text_only", "soft_prompt_p8", "cross_attention_p8"];

  const modelHeaders = models.map((key) => {
    const m = c.models[key];
    const title = key === "text_only" ? t().methods.text_only : `${methodBaseName(config(key).mode)} (p=8)`;
    return `<th scope="col">${escapeHtml(title)}<br>${outcomeTag(m.correct, t().arcOutcome(m.pred_letter, m.correct))}</th>`;
  }).join("");

  const probRows = c.letters.map((letter, idx) => `<tr>
    <th scope="row" class="mono">${escapeHtml(letter)}</th>
    ${models.map((key) => {
      const m = c.models[key];
      const value = m.probabilities[idx];
      return `<td style="--method:${color(key)}" title="Logit ${m.valid_scores[idx]} · ${pct(value, 4)}">${trackBar(value)}<span class="mono">${escapeHtml(probability(value))}</span></td>`;
    }).join("")}
  </tr>`).join("");

  const enBadge = t().origEnNote ? `<span class="orig-en-note">${escapeHtml(t().origEnNote)}</span>` : "";

  $("arc-case").innerHTML = `<div class="case-nav">
      <div class="case-id-group"><span>${escapeHtml(c.question_id)}</span>${enBadge}</div>
      <div class="pager">
        <button type="button" data-arc-step="-1" aria-label="${escapeHtml(t().prevQ)}"${state.arcIndex === 0 ? " disabled" : ""}>←</button>
        <span aria-live="polite">${state.arcIndex + 1} / ${questions.length}</span>
        <button type="button" data-arc-step="1" aria-label="${escapeHtml(t().nextQ)}"${state.arcIndex === questions.length - 1 ? " disabled" : ""}>→</button>
      </div>
    </div>
    <p class="question" lang="en">${escapeHtml(c.question)}</p>
    <ul class="choices" lang="en">${c.choices.map((text, i) => {
      const gold = c.letters[i] === c.gold_letter;
      return `<li class="${gold ? "gold" : ""}"><span class="letter">${escapeHtml(c.letters[i])}</span><span>${escapeHtml(text)}${gold ? " ✓" : ""}</span></li>`;
    }).join("")}</ul>
    <p class="panel-note">${t().answerKeyFmt(escapeHtml(c.gold_letter))}</p>
    <table class="arc-probs">
      <thead><tr><th scope="col">${escapeHtml(t().optCol)}</th>${modelHeaders}</tr></thead>
      <tbody>${probRows}</tbody>
    </table>
    <div class="pairing">
      <div class="pairing-head">
        <strong>${escapeHtml(t().pairedTitle)}</strong>
        <small class="mono">${escapeHtml(t().pairedMeta(sample.window_id, sample.subject_id, actName(sample.true_label)))}</small>
      </div>
      <div id="paired-wave" class="plot-host"></div>
    </div>`;

  drawWaveform("paired-wave", sample.acceleration, { small: true });
}

/* ── 04 Scaling & Temporal QA ────────────────────────────────────── */
function drawEfficiency() {
  const scaling = data.scaling_and_diagnostics;
  const host = $("efficiency");
  const w = host.clientWidth;
  if (!w) return;
  const h = w < 440 ? 210 : 234;
  const l = 38;
  const r = w - 14;
  const top = 24;
  const bot = h - 36;
  const values = Object.values(scaling.curves).flatMap((pts) => pts.flatMap((p) => p.seed_f1));
  const low = Math.floor(Math.min(...values) * 10) / 10;
  const high = Math.ceil(Math.max(...values) * 10) / 10;
  const x = (n) => l + ((n - 4) / 13) * (r - l);
  const y = (v) => bot - ((v - low) / (high - low)) * (bot - top);

  let marks = svgText(l, 14, t().effYAxis, "start", "axis-title");
  for (let v = low; v <= high + 0.001; v += 0.1) {
    marks += svgLine(l, y(v), r, y(v)) + svgText(l - 6, y(v) + 3, v.toFixed(2), "end");
  }
  const marker = x(state.size);
  marks += `<rect x="${(marker - 7).toFixed(2)}" y="${top}" width="14" height="${bot - top}" fill="#eaf3fc"/>`;
  marks += `<line x1="${marker.toFixed(2)}" y1="${top}" x2="${marker.toFixed(2)}" y2="${bot}" stroke="#2b6cb0" stroke-width="1.1" stroke-dasharray="3 3"/>`;
  for (const size of scaling.subject_sizes) {
    marks += svgText(x(size), bot + 14, size);
  }
  marks += svgLine(l, bot, r, bot, "axis");
  marks += svgText((l + r) / 2, h - 3, t().effXAxis, "middle", "axis-title");

  for (const [key, points] of Object.entries(scaling.curves)) {
    const hue = color(key);
    if (points.length === scaling.subject_sizes.length) {
      marks += `<path d="${pathOf(points.map((p) => [x(p.train_subjects), y(p.mean)]))}" fill="none" stroke="${hue}" stroke-width="1.85"/>`;
    }
    for (const p of points) {
      const cx = x(p.train_subjects);
      for (const [i, val] of p.seed_f1.entries()) {
        marks += `<circle cx="${(cx + (i ? 2.4 : -2.4)).toFixed(2)}" cy="${y(val).toFixed(2)}" r="2.4" fill="#ffffff" stroke="${hue}" stroke-width="1.1" opacity="0.8"/>`;
      }
      marks += `<circle cx="${cx.toFixed(2)}" cy="${y(p.mean).toFixed(2)}" r="${p.train_subjects === state.size ? 4.8 : 3.5}" fill="${hue}" stroke="#ffffff" stroke-width="1.1"/>`;
    }
  }

  host.innerHTML = svgWrap(w, h, `${t().fig4Title}, ${t().subjCountFmt(state.size)}`, marks);

  const seedRows = Object.entries(scaling.curves).map(([key, points]) => {
    const p = points.find((pt) => pt.train_subjects === state.size);
    const vals = p ? [...p.seed_f1, p.mean].map((v) => f1(v, 4)) : ["—", "—", "—"];
    return `<tr><th scope="row">${swatch(key)}${escapeHtml(methodBaseName(config(key).mode))}</th>${vals.map((v) => `<td>${v}</td>`).join("")}</tr>`;
  });
  $("scale-seeds").innerHTML = `<table class="booktabs"><thead><tr>${t().seedTblHeaders.map((s) => `<th scope="col">${escapeHtml(s)}</th>`).join("")}</tr></thead><tbody>${seedRows.join("")}</tbody></table>`;
}

function currentMatrix() {
  const run = data.runs_40.find((r) =>
    r.mode === state.matrixMode && r.patch_size === state.matrixPatch &&
    r.train_subjects === state.size && r.seed === state.matrixSeed
  );
  return data.scaling_and_diagnostics.confusions[run.run_id];
}

function updateHeatReading() {
  const [row, col] = state.cell;
  const counts = currentMatrix().counts[row];
  const total = counts.reduce((a, b) => a + b, 0);
  const names = data.overview.activity_names;
  const tAct = state.lang === "en" ? actName(names[row]).toLowerCase() : actName(names[row]);
  const pAct = state.lang === "en" ? actName(names[col]).toLowerCase() : actName(names[col]);
  $("matrix-reading").textContent = t().matrixReading(tAct, pAct, counts[col], total, pct(counts[col] / total, 1));
  for (const btn of $("heatmap").querySelectorAll("button")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.cell === `${row},${col}`));
  }
}

function renderMatrix() {
  const matrix = currentMatrix();
  const names = data.overview.activity_names;
  const shorts = t().shortActivities;
  const hue = PALETTE[state.matrixMode];
  $("matrix-size").textContent = t().matrixSizeFmt(state.size);
  setPressed("matrix-method", state.matrixMode);
  $("matrix-patch").querySelector('[value="8"]').disabled = state.size !== 17;
  $("matrix-patch").value = String(state.matrixPatch);
  $("matrix-seed").value = String(state.matrixSeed);

  const rows = matrix.counts.map((row, i) => {
    const total = row.reduce((a, b) => a + b, 0);
    const cells = row.map((n, j) => {
      const share = n / total;
      const bg = `color-mix(in srgb, ${hue} ${(5 + 95 * share).toFixed(1)}%, #fdfcfa)`;
      const fg = share > 0.62 ? "#ffffff" : "#231f28";
      const aria = `${actName(names[i])} → ${actName(names[j])}: ${n} / ${total} (${pct(share, 1)})`;
      return `<td><button type="button" data-cell="${i},${j}" style="background:${bg};color:${fg}" aria-label="${escapeHtml(aria)}">${n}</button></td>`;
    });
    return `<tr><th scope="row" title="${escapeHtml(actName(names[i]))}">${escapeHtml(shorts[i])}</th>${cells.join("")}</tr>`;
  });

  $("heatmap").innerHTML = `<p class="matrix-caption">${escapeHtml(t().matrixCaption)}</p>
    <table class="heatmap">
      <thead><tr><th>${escapeHtml(t().matrixTrueHdr)}</th>${shorts.map((n, i) => `<th scope="col" title="${escapeHtml(actName(names[i]))}">${escapeHtml(n)}</th>`).join("")}</tr></thead>
      <tbody>${rows.join("")}</tbody>
    </table>`;

  $("subject-scores").innerHTML = `<p class="panel-note mono">${escapeHtml(t().subjPanelNote(state.matrixSeed))}</p>
    <div class="subject-grid">${data.overview.test_subjects.map((id) =>
      `<span title="${matrix.per_subject[id].windows} ${escapeHtml(t().windowsUnit)}">S${id}<b>${f1(matrix.per_subject[id].macro_f1, 4)}</b></span>`
    ).join("")}</div>`;

  updateHeatReading();
}

function setSize(size) {
  state.size = size;
  if (size !== 17) state.matrixPatch = 16;
  $("size-slider").value = String(data.scaling_and_diagnostics.subject_sizes.indexOf(size));
  $("size-slider").setAttribute("aria-valuetext", t().subjCountFmt(size));
  $("size-value").textContent = t().subjCountFmt(size);
  setPressed("scale-ticks", size);
  drawEfficiency();
  renderMatrix();
}

function renderQaLab() {
  const lab = data.scaling_and_diagnostics.temporal_qa;
  const c = lab.cases[state.qaCase];
  const measured = Object.keys(c.models).length > 0;
  const reversed = state.reversed;
  const halves = reversed ? [...c.half_variances_g2].reverse() : c.half_variances_g2;
  const ordLabel = reversed ? t().orderReversed : t().orderOriginal;

  setPressed("qa-picker", state.qaCase);
  $("qa-id").textContent = `${c.window_id} · S${c.subject_id}`;
  $("qa-title").textContent = actName(c.true_label);
  $("qa-order").textContent = t().qaOrderFmt(ordLabel);
  $("flip").setAttribute("aria-pressed", String(reversed));
  $("flip").textContent = reversed ? t().flipBtnReversed : t().flipBtnOriginal;

  drawWaveform("qa-wave", reversed ? [...c.acceleration].reverse() : c.acceleration, { halves: true });

  const maxVar = Math.max(...halves);
  $("variances").innerHTML = halves.map((v, i) => `
    <div class="variance-row" style="--method:${i ? "#2b6cb0" : "#b9651b"}">
      <div class="variance-label">
        <span>${escapeHtml(i ? t().halfB : t().halfA)}</span>
        <output title="${v} g²">${v.toFixed(5)} g²</output>
      </div>
      ${trackBar(v / maxVar)}
    </div>`).join("");

  const conditions = [
    ["forward_greater", false, t().orderOriginal, t().qGreater],
    ["forward_lower", false, t().orderOriginal, t().qLower],
    ["reversed_greater", true, t().orderReversed, t().qGreater],
    ["reversed_lower", true, t().orderReversed, t().qLower]
  ];

  const headers = measured ? t().qaTblHdr : t().qaTblHdrTrain;
  const rows = conditions.map(([key, isRev, dirText, qText]) => {
    const modelCells = measured ? ["plain", "qa"].map((m) => {
      const ans = c.models[m].answers[key];
      const tied = ans.logits[0] === ans.logits[1];
      return `<td><b>${ans.pred}</b>${tied ? `<span class="tie-tag">${escapeHtml(t().tieTag)}</span>` : ""}<small>[${ans.logits.map((v) => v.toFixed(3)).join(", ")}]</small></td>`;
    }).join("") : "";
    return `<tr class="${reversed === isRev ? "current" : ""}"><th scope="row">${escapeHtml(`${dirText} · ${qText}`)}</th><td class="mono"><b>${c.gold[key]}</b></td>${modelCells}</tr>`;
  });

  const note = measured ? t().qaNoteMeasured : t().qaNoteTrain;
  $("qa-outputs").innerHTML = `<table><thead><tr>${headers.map((h) => `<th scope="col">${escapeHtml(h)}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table><p class="panel-note" style="margin-top:10px">${escapeHtml(note)}</p>`;
}

function renderQaDiagnostics() {
  const lab = data.scaling_and_diagnostics.temporal_qa;
  const ties = Object.values(lab.tie_rates).map((row) => row.rate);
  const sep = state.lang === "zh" ? "～" : "–";
  const tieRange = `${pct(Math.min(...ties), 2)}${sep}${pct(Math.max(...ties), 2)}`;
  const all4Range = lab.all4_rate_range.map((v) => pct(v)).join(sep);

  const tieRows = Object.entries(lab.tie_rates).map(([key, row]) =>
    `<tr><th scope="row">${escapeHtml(t().condNames[key] ?? key)}</th><td>${integer(row.tied)} / ${integer(row.total)}</td><td>${pct(row.rate, 2)}</td></tr>`
  ).join("");

  $("qa-diagnostics").innerHTML = `
    <article class="diag-card">
      <h4>${escapeHtml(t().diag1Title)}</h4>
      <div class="diag-numbers">
        <div><strong style="color:${PALETTE.binary}">+${lab.binary_f1_gain.toFixed(4)}</strong><small>${escapeHtml(t().diag1Metric1)}</small></div>
        <div><strong style="color:${PALETTE.qa}">${pct(lab.qa_arc_accuracy)}</strong><small>${escapeHtml(t().diag1Metric2)}</small></div>
      </div>
      <p>${escapeHtml(t().diag1Body(pct(config("soft_prompt_p16").arc_accuracy), pct(lab.qa_arc_accuracy)))}</p>
    </article>
    <article class="diag-card">
      <h4>${escapeHtml(t().diag2Title)}</h4>
      <div class="diag-numbers">
        <div><strong>${escapeHtml(all4Range)}</strong><small>${escapeHtml(t().diag2Metric1(lab.scored_runs))}</small></div>
        <div><strong>${escapeHtml(tieRange)}</strong><small>${escapeHtml(t().diag2Metric2)}</small></div>
      </div>
      <p>${escapeHtml(t().diag2Body(lab.best_all4_count, integer(lab.eligible_windows)))}</p>
      <details class="fold">
        <summary>${escapeHtml(t().foldTies)}</summary>
        <div class="fold-body">
          <table class="booktabs">
            <thead><tr>${t().tieTblHdr.map((h) => `<th scope="col">${escapeHtml(h)}</th>`).join("")}</tr></thead>
            <tbody>${tieRows}</tbody>
          </table>
        </div>
      </details>
    </article>`;
}

/* ── Global Language & Navigation Sync ───────────────────────────── */
function applyLanguage(lang, updateUrl = false) {
  state.lang = lang;
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.title = t().pageTitle;
  try {
    localStorage.setItem(STORAGE_KEY, lang);
  } catch {}
  if (updateUrl) {
    const url = new URL(location.href);
    url.searchParams.set("lang", lang);
    history.replaceState(null, "", url.pathname + url.search + url.hash);
  }

  for (const btn of $("lang-switch").querySelectorAll("button[data-lang]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.lang === lang));
  }
  for (const el of document.querySelectorAll("[data-i18n]")) {
    const key = el.dataset.i18n;
    if (typeof t()[key] === "string") el.textContent = t()[key];
  }

  if (!data) return;

  const lead = config("cross_attention_p8");
  $("hero-f1").textContent = f1(lead.test_macro_f1);
  $("hero-arc").textContent = pct(lead.arc_accuracy);
  $("hero-changed").textContent = t().kpiChangedFmt(pct(lead.arc_change_rate));
  $("hero-memory").textContent = lead.peak_memory_gib.toFixed(2);

  $("trade-select").innerHTML = Object.keys(data.overview.configurations)
    .map((key) => optionHtml(key, methodLabel(key))).join("");
  $("trade-select").value = state.point;

  renderSignalPicker();
  renderButtons("patch-control", [[0, t().patchOff], [16, t().patch16], [8, t().patch8]], state.stride);
  renderButtons("arc-filters", [["flipped", t().filterFlipped], ["all", t().filterAll]], state.arcFilter);
  renderButtons("matrix-method", [["cross_attention", t().methods.cross_attention], ["plain", t().methods.plain]], state.matrixMode);
  renderButtons("scale-ticks", data.scaling_and_diagnostics.subject_sizes.map((v) => [v, v]), state.size);
  renderButtons("qa-picker", [[0, t().qaCase0], [1, t().qaCase1]], state.qaCase);

  $("scale-legend").innerHTML = Object.keys(data.scaling_and_diagnostics.curves)
    .map((k) => `<span style="--method:${color(k)}"><i></i>${escapeHtml(methodBaseName(config(k).mode))}</span>`).join("");

  for (const el of document.querySelectorAll(".axis-key")) {
    el.innerHTML = AXIS_COLORS.map((h, i) => `<span style="--method:${h}"><i></i>${"XYZ"[i]}</span>`).join("");
  }

  renderSummaryTable();
  renderArcBars();
  renderQaDiagnostics();
  activate(state.tab, false);
}

function activate(tab, scrollTop = false) {
  state.tab = tab;
  for (const key of TABS) {
    const selected = key === tab;
    $(key).hidden = !selected;
    $(`tab-${key}`).setAttribute("aria-selected", String(selected));
    $(`tab-${key}`).tabIndex = selected ? 0 : -1;
  }
  $("paper-header").hidden = tab !== "overview";
  if (tab === "overview") {
    drawScatter();
    selectPoint(state.point);
  } else if (tab === "signals") {
    renderSignals();
  } else if (tab === "retention") {
    renderArc();
  } else {
    setSize(state.size);
    renderQaLab();
  }
  if (scrollTop) window.scrollTo({ top: 0, behavior: "instant" });
}

function navigate(tab) {
  if (location.hash !== `#${tab}`) history.pushState(null, "", `${location.search}#${tab}`);
  activate(tab, true);
}

function bindEvents() {
  document.addEventListener("click", (event) => {
    const langBtn = event.target.closest("#lang-switch button[data-lang]");
    if (langBtn) {
      applyLanguage(langBtn.dataset.lang, true);
      return;
    }

    const anchor = event.target.closest("a[href^='#']");
    if (anchor && TABS.includes(anchor.hash.slice(1)) && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) {
      event.preventDefault();
      navigate(anchor.hash.slice(1));
      return;
    }

    const point = event.target.closest("[data-point]");
    if (point) {
      selectPoint(point.dataset.point);
      return;
    }

    const btn = event.target.closest("button");
    if (!btn) return;
    const value = btn.dataset.value;
    switch (btn.parentElement?.id) {
      case "signal-picker":
        state.window = Number(value);
        renderSignals();
        return;
      case "patch-control":
        state.stride = Number(value);
        if (state.stride) state.modelPatch = state.stride;
        renderSignals();
        return;
      case "arc-filters":
        state.arcFilter = value;
        state.arcIndex = 0;
        renderArc();
        return;
      case "scale-ticks":
        setSize(Number(value));
        return;
      case "matrix-method":
        state.matrixMode = value;
        renderMatrix();
        return;
      case "qa-picker":
        state.qaCase = Number(value);
        state.reversed = false;
        renderQaLab();
        return;
    }

    if (btn.dataset.arcStep) {
      const step = Number(btn.dataset.arcStep);
      state.arcIndex += step;
      renderArc();
      const target = $("arc-case").querySelector(`[data-arc-step="${step}"]:not(:disabled)`) ??
        $("arc-case").querySelector(".pager button:not(:disabled)");
      if (target) target.focus({ preventScroll: true });
    } else if (btn.dataset.cell) {
      state.cell = btn.dataset.cell.split(",").map(Number);
      updateHeatReading();
    } else if (btn.id === "flip") {
      state.reversed = !state.reversed;
      renderQaLab();
    }
  });

  $("scatter").addEventListener("pointerover", (event) => {
    const p = event.target.closest("[data-point]");
    if (event.pointerType === "mouse" && p && p.dataset.point !== state.point) {
      selectPoint(p.dataset.point);
    }
  });
  $("scatter").addEventListener("focusin", (event) => {
    const p = event.target.closest("[data-point]");
    if (p) selectPoint(p.dataset.point);
  });
  $("scatter").addEventListener("keydown", (event) => {
    const p = event.target.closest("[data-point]");
    if (p && ["Enter", " "].includes(event.key)) {
      event.preventDefault();
      selectPoint(p.dataset.point);
    }
  });

  document.querySelector(".tabs").addEventListener("keydown", (event) => {
    const i = TABS.indexOf(state.tab);
    const next = { ArrowRight: (i + 1) % 4, ArrowLeft: (i + 3) % 4, Home: 0, End: 3 }[event.key];
    if (next !== undefined) {
      event.preventDefault();
      navigate(TABS[next]);
      $(`tab-${TABS[next]}`).focus({ preventScroll: true });
    }
  });

  $("trade-select").addEventListener("change", (e) => selectPoint(e.target.value));
  $("size-slider").addEventListener("input", (e) => setSize(data.scaling_and_diagnostics.subject_sizes[Number(e.target.value)]));
  $("matrix-patch").addEventListener("change", (e) => { state.matrixPatch = Number(e.target.value); renderMatrix(); });
  $("matrix-seed").addEventListener("change", (e) => { state.matrixSeed = Number(e.target.value); renderMatrix(); });

  window.addEventListener("hashchange", () => {
    const tab = location.hash.slice(1);
    if (!tab || TABS.includes(tab)) activate(tab || "overview", true);
  });

  let lastWidth = window.innerWidth;
  let frame;
  window.addEventListener("resize", () => {
    if (lastWidth === window.innerWidth) return;
    lastWidth = window.innerWidth;
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => activate(state.tab, false));
  });
}

async function init() {
  applyLanguage(state.lang, false);
  const response = await fetch("./data/demo_data.json");
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  data = await response.json();
  bindEvents();
  $("load-status").hidden = true;
  const hashTab = location.hash.slice(1);
  state.tab = TABS.includes(hashTab) ? hashTab : "overview";
  applyLanguage(state.lang, false);
}

init().catch((error) => {
  $("load-status").hidden = false;
  $("load-status").textContent = t().loadError(error.message);
  throw error;
});
