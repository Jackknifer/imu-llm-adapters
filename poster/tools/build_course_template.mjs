import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import JSZip from 'jszip';
import xml from 'xml-js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const sourcePath = path.join(root, 'materials/Poster_LLM.pptx');
const buildDirectory = path.join(root, 'runs/poster-course-template');
const assetsDirectory = path.join(buildDirectory, 'assets');
const matplotlibDirectory = path.join(buildDirectory, 'matplotlib');
const { values } = parseArgs({ options: {
  output: { type: 'string', default: path.join(root, 'poster/csc5051-b12-poster.pptx') },
  python: { type: 'string', default: 'python3' },
} });
const candidatePath = path.resolve(values.output);

function descendants(node, name) {
  return [
    ...(node.name === name ? [node] : []),
    ...(node.elements ?? []).flatMap(child => descendants(child, name)),
  ];
}

function setText(node, text) {
  node.elements = [{ type: 'text', text }];
}

const METHODOLOGY_EXPAND_EMU = 1180000;
const METHODOLOGY_GAP_EMU = 195000;
const INTRO_SHRINK_EMU = 1220000;
const MOTIVATION_FIG_EXPAND_EMU = 920000;
const MOTIVATION_TEXT_SHIFT_EMU = 300000;
const RESIZED_IDS = new Set(['89', '99', '101', '109', '114', '115']);
const INSET_IDS = new Set(['90', '99', '101']);

function contentSignature(node) {
  if (node.name === 'a:t') return { ...node, elements: [] };
  if (node.name === 'p:spTree') {
    return {
      ...node,
      elements: node.elements
        .filter(child => !descendants(child, 'p:cNvPr').some(properties => properties.attributes.id === '116'))
        .map(child => {
          const id = descendants(child, 'p:cNvPr')[0]?.attributes?.id;
          if (RESIZED_IDS.has(id) || INSET_IDS.has(id)) {
            const copy = structuredClone(child);
            if (RESIZED_IDS.has(id)) {
              const xfrm = descendants(copy, 'a:xfrm')[0];
              descendants(xfrm, 'a:off')[0].attributes.y = 'NORMALIZED';
              descendants(xfrm, 'a:ext')[0].attributes.cy = 'NORMALIZED';
            }
            if (INSET_IDS.has(id)) {
              const bpr = descendants(copy, 'a:bodyPr')[0];
              if (bpr?.attributes) {
                for (const key of ['lIns', 'rIns', 'tIns', 'bIns']) {
                  if (key in bpr.attributes) bpr.attributes[key] = 'NORMALIZED';
                }
              }
            }
            return contentSignature(copy);
          }
          return contentSignature(child);
        }),
    };
  }
  return {
    ...node,
    ...(node.elements ? { elements: node.elements.map(contentSignature) } : {}),
  };
}

await fs.mkdir(matplotlibDirectory, { recursive: true });
const figureResult = spawnSync(values.python, ['-B', 'poster/tools/make_course_template_figures.py'], {
  cwd: root,
  env: {
    ...process.env,
    PYTHONPATH: [root, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
    MPLCONFIGDIR: matplotlibDirectory,
  },
  stdio: 'inherit',
});
if (figureResult.error) throw figureResult.error;
assert.equal(figureResult.status, 0, '生成正式图表失败');
await fs.mkdir(buildDirectory, { recursive: true });
const metrics = JSON.parse(await fs.readFile(path.join(assetsDirectory, 'metrics.json'), 'utf8'));
const sourceBytes = await fs.readFile(sourcePath);
const archive = await JSZip.loadAsync(sourceBytes);
const slide = xml.xml2js(await archive.file('ppt/slides/slide1.xml').async('string'), { compact: false });
const originalStyle = contentSignature(structuredClone(slide));
const shapes = new Map(
  descendants(slide, 'p:spTree')[0].elements
    .filter(node => ['p:sp', 'p:pic', 'p:graphicFrame'].includes(node.name))
    .map(node => [descendants(node, 'p:cNvPr')[0].attributes.id, node]),
);

function fillParagraph(id, index, segments) {
  const shape = shapes.get(String(id));
  assert.ok(shape, `模板缺少对象 ${id}`);
  const paragraph = descendants(shape, 'a:p')[index];
  assert.ok(paragraph, `模板对象 ${id} 缺少第 ${index} 个段落`);
  const runs = descendants(paragraph, 'a:t');
  assert.equal(runs.length, segments.length, `模板对象 ${id} 的文字格式数量发生变化`);
  runs.forEach((run, runIndex) => setText(run, segments[runIndex]));
}

fillParagraph(91, 0, ['CSC5051  Natural Language Processing']);
fillParagraph(92, 0, ['NLP Course of CUHK-SZ']);
fillParagraph(94, 0, ['Teaching a Frozen LLM to Read Accelerometers']);
fillParagraph(95, 1, ['Author: ', 'XUE Yantong', '', '']);
fillParagraph(95, 2, ['Student ID', ': 226040278']);
fillParagraph(95, 3, ['Email:', '  226040278@link.cuhk.edu.cn']);
fillParagraph(98, 0, ['Introduction', '', '', '']);

fillParagraph(99, 0, [
  'We ask how a frozen large language model (LLM) can recognize human activity from smartphone accelerometers without losing its English question-answering accuracy.',
]);
fillParagraph(99, 1, [
  'UCI HAR records 50 Hz three-axis acceleration in 2.56 s windows (128 samples) across six unequal classes. ',
  '', '', '', '', '',
  'Using strict subject splits (17 train, 4 validation, 9 official test subjects; ',
  '2,947', ' test windows), our co-primary metrics are unseen-subject activity ',
  'macro-F1', ' and ', 'ARC-Easy', ' text retention.',
]);
fillParagraph(99, 2, [
  'Over frozen Qwen2.5-1.5B-Instruct, we ask two questions. (Q1) How do serialized numerical text, prepended soft prompts, and late-layer residual cross-attention trade off unseen-subject macro-F1, token and memory cost, and ARC-Easy retention?',
]);
fillParagraph(99, 3, [
  '(Q2) Does same-window half-variability supervision—via English temporal QA or a matched FP32 binary head—improve unseen-subject recognition on soft prompts?',
]);
fillParagraph(99, 4, [
  `Across ${metrics.formal_runs} eight-epoch runs (4, 8, 12, and 17 training subjects; two seeds; validation macro-F1 checkpointing), we also ablate pooling stride (p=16 to p=8, zero added parameters). Dataset: `,
  'UCI HAR', '.',
]);

fillParagraph(101, 0, ['I. Frozen LLM with Three Interfaces']);
fillParagraph(101, 1, ['Numerical Text and Soft Prompts']);
fillParagraph(101, 2, [
  'Numerical text serializes 128 x 3 values into 2,327–2,455 tokens per window and trains only a six-class head. Soft prompts pass the window through a 1-D Conv + GELU encoder, pool 8 or 16 patches, and prepend projected tokens across all 28 layers.',
]);
fillParagraph(101, 3, ['Residual Cross-Attention']);
fillParagraph(101, 4, [
  'Between layers 23 and 24 (0-indexed), question tokens attend to 8 or 16 signal patches through one trainable FP32 residual block (112,646 parameters). Layers 0–23 see text alone, keeping pure-text outputs bit-exact when no signal is attached.',
]);
fillParagraph(101, 5, ['II. Same-Window Auxiliary Training']);
fillParagraph(101, 6, [
  `Temporal QA asks which half has greater or lower acceleration variance; a binary head trains on the exact same label. We test all four forward/reversed questions on 2,947 windows and score ARC-Easy (${metrics.arc_questions} items paired with fixed unrelated windows).`,
]);
fillParagraph(112, 0, ['Activity Recognition']);
fillParagraph(113, 0, ['Text ', 'Retention']);
fillParagraph(90, 15, [
  `Numerical text scores ${metrics.numeric_f1.toFixed(4)} F1 (~2.4K tok); p=16 cross-attention reaches ${metrics.cross_p16_f1.toFixed(4)}. At p=8 (zero added params), soft prompts reach ${metrics.soft_p8_f1.toFixed(4)} F1 (${(100 * metrics.soft_p8_arc).toFixed(2)}% ARC), while cross-attention reaches ${metrics.cross_p8_f1.toFixed(4)} with ${(100 * metrics.cross_p8_arc).toFixed(2)}% ARC at 3.12 GiB. Binary adds +${metrics.binary_f1_gain.toFixed(4)} F1; QA passes ${(100 * metrics.qa_min).toFixed(2)}%–${(100 * metrics.qa_max).toFixed(2)}% (2 seeds, 1 dataset).`,
]);
fillParagraph(118, 0, ['Interactive Demo']);
fillParagraph(120, 0, ['GitHub Code']);

function element(name, attributes = {}, elements = []) {
  return { type: 'element', name, attributes, elements };
}

const motivationPlaceholder = shapes.get('116');
const placeholderFrame = descendants(motivationPlaceholder, 'p:xfrm')[0];
const position = descendants(placeholderFrame, 'a:off')[0].attributes;
const motivationWidth = descendants(motivationPlaceholder, 'a:gridCol').reduce((total, column) => total + Number(column.attributes.w), 0);
assert.ok(motivationWidth > 0);
const qrPosition = descendants(shapes.get('117'), 'a:off')[0].attributes;
const motivationBody = structuredClone(shapes.get('101'));
const motivationProperties = descendants(motivationBody, 'p:cNvPr')[0];
motivationProperties.attributes = structuredClone(descendants(motivationPlaceholder, 'p:cNvPr')[0].attributes);
const motivationFrame = descendants(motivationBody, 'a:xfrm')[0];
const motivationTextY = Number(position.y) - MOTIVATION_TEXT_SHIFT_EMU;
descendants(motivationFrame, 'a:off')[0].attributes = { x: String(position.x), y: String(motivationTextY) };
descendants(motivationFrame, 'a:ext')[0].attributes = { cx: String(motivationWidth), cy: String(Number(qrPosition.y) - motivationTextY - 20 * 12700) };
const motivationText = descendants(motivationBody, 'p:txBody')[0];
const bodyProperties = structuredClone(descendants(motivationText, 'a:bodyPr')[0]);
bodyProperties.attributes = { ...bodyProperties.attributes, wrap: 'square', lIns: '114300', rIns: '114300', tIns: '101600', bIns: '88900', anchor: 't' };
bodyProperties.elements = [element('a:noAutofit')];
const paragraphPrototype = descendants(shapes.get('101'), 'a:p')[2];
const runProperties = descendants(paragraphPrototype, 'a:rPr')[0];
const motivationParagraphs = [
  ['New subjects. ', 'Motion signals vary across people. Recognition should transfer to users outside the training group.'],
  ['Text competence. ', "Sensor inputs change the LLM's context. We seek activity cues while retaining text ability."],
  ['Temporal supervision. ', 'Comparing the two halves supplies automatic labels. Can these labels improve recognition?'],
];
motivationText.elements = [
  bodyProperties,
  structuredClone(descendants(motivationText, 'a:lstStyle')[0]),
  ...motivationParagraphs.map((segments, index) => element('a:p', {}, [
    element('a:pPr', { indent: '0', lvl: '0', marL: '0', marR: '0', rtl: '0', algn: 'l' }, [
      element('a:lnSpc', {}, [element('a:spcPct', { val: '100000' })]),
      element('a:spcBef', {}, [element('a:spcPts', { val: '0' })]),
      element('a:spcAft', {}, [element('a:spcPts', { val: index === motivationParagraphs.length - 1 ? '0' : '300' })]),
      element('a:buNone'),
    ]),
    ...segments.map((text, runIndex) => {
      const properties = structuredClone(runProperties);
      properties.attributes = { ...properties.attributes, sz: '1900', b: runIndex === 0 ? '1' : '0' };
      return element('a:r', {}, [properties, { type: 'element', name: 'a:t', elements: [{ type: 'text', text }] }]);
    }),
    structuredClone(descendants(paragraphPrototype, 'a:endParaRPr')[0]),
  ])),
];
// Expand Methodology architecture figure downward into unused space of shape 101 (preserving bottom edge)
const archFrame = descendants(shapes.get('109'), 'a:xfrm')[0];
const archOff = descendants(archFrame, 'a:off')[0].attributes;
const archExt = descendants(archFrame, 'a:ext')[0].attributes;
const newArchCy = Number(archExt.cy) + METHODOLOGY_EXPAND_EMU;
archExt.cy = String(newArchCy);
const methodBoxFrame = descendants(shapes.get('101'), 'a:xfrm')[0];
const methodOff = descendants(methodBoxFrame, 'a:off')[0].attributes;
const methodExt = descendants(methodBoxFrame, 'a:ext')[0].attributes;
const methodBottom = Number(methodOff.y) + Number(methodExt.cy);
const newMethodY = Number(archOff.y) + newArchCy + METHODOLOGY_GAP_EMU;
methodOff.y = String(newMethodY);
methodExt.cy = String(methodBottom - newMethodY);

// Rebalance left column: tighten Introduction bottom blank space and expand Motivation figure upward
const introExt = descendants(shapes.get('99'), 'a:ext')[0].attributes;
introExt.cy = String(Number(introExt.cy) - INTRO_SHRINK_EMU);
const motBannerOff = descendants(shapes.get('114'), 'a:off')[0].attributes;
motBannerOff.y = String(Number(motBannerOff.y) - INTRO_SHRINK_EMU);
const motBoxFrame = descendants(shapes.get('89'), 'a:xfrm')[0];
const motBoxOff = descendants(motBoxFrame, 'a:off')[0].attributes;
const motBoxExt = descendants(motBoxFrame, 'a:ext')[0].attributes;
motBoxOff.y = String(Number(motBoxOff.y) - INTRO_SHRINK_EMU);
motBoxExt.cy = String(Number(motBoxExt.cy) + INTRO_SHRINK_EMU);
const motFigFrame = descendants(shapes.get('115'), 'a:xfrm')[0];
const motFigOff = descendants(motFigFrame, 'a:off')[0].attributes;
const motFigExt = descendants(motFigFrame, 'a:ext')[0].attributes;
motFigOff.y = String(Number(motFigOff.y) - INTRO_SHRINK_EMU);
motFigExt.cy = String(Number(motFigExt.cy) + MOTIVATION_FIG_EXPAND_EMU);

// Add comfortable inner padding so text never crowds or touches yellow borders
for (const [id, insets] of [
  ['99', { lIns: '114300', rIns: '114300', tIns: '127000', bIns: '101600' }],
  ['101', { lIns: '114300', rIns: '114300', tIns: '127000', bIns: '101600' }],
  ['90', { lIns: '114300', rIns: '114300', bIns: '101600' }],
]) {
  const bpr = descendants(shapes.get(id), 'a:bodyPr')[0];
  bpr.attributes = { ...bpr.attributes, ...insets };
}

const shapeTree = descendants(slide, 'p:spTree')[0];
shapeTree.elements[shapeTree.elements.indexOf(motivationPlaceholder)] = motivationBody;
assert.deepEqual(contentSignature(slide), originalStyle, '模板的对象、格式或布局发生变化');

archive.file('ppt/slides/slide1.xml', xml.js2xml(slide, { compact: false }), { createFolders: false });
const relationships = xml.xml2js(await archive.file('ppt/slides/_rels/slide1.xml.rels').async('string'), { compact: false });
const hyperlink = descendants(relationships, 'Relationship').find(node => node.attributes.Id === 'rId3');
assert.equal(hyperlink.attributes.Type, 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink');
hyperlink.attributes.Target = 'https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones';
archive.file('ppt/slides/_rels/slide1.xml.rels', xml.js2xml(relationships, { compact: false }), { createFolders: false });

for (const [target, image] of [
  ['image1.png', 'methodology.png'],
  ['image6.png', 'activity-results.png'],
  ['image2.png', 'text-results.png'],
  ['image7.png', 'motivation.png'],
  ['image3.png', 'image3.png'],
  ['image5.png', 'image5.png'],
]) {
  archive.file(`ppt/media/${target}`, await fs.readFile(path.join(assetsDirectory, image)), { createFolders: false });
}

const notes = xml.xml2js(await archive.file('ppt/notesSlides/notesSlide1.xml').async('string'), { compact: false });
const notesBody = descendants(notes, 'p:sp').find(node => descendants(node, 'p:ph').some(placeholder => placeholder.attributes.type === 'body'));
assert.ok(notesBody, '模板缺少讲者备注正文');
const sourceNotes = [
  'CSC5051 B12. Author: XUE Yantong, 226040278.',
  'Dataset: Reyes-Ortiz et al. (2013), Human Activity Recognition Using Smartphones. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K',
  'Protocol and methods: README.md, har/data.py, har/numeric_text.py, har/soft_prompt.py, har/cross_attention.py, and report/main.tex.',
  'Results figures use the 40 formal runs in results.csv. Means use seeds 42 and 43. Data-efficiency shading shows the two-seed range. Training uses 4, 8, 12 or 17 subjects. The fixed validation and official test sets have 4 and 9 subjects, respectively.',
  'Activity: official UCI HAR test split, 2,947 windows. The patch ablation uses 17 training subjects. Text: ARC-Easy validation, 570 questions, fixed unrelated training signal. Answer changes are relative to the text-only answer. The text-only row has no change-rate comparison.',
  'Auxiliary supervision uses half-window acceleration variance. Temporal success requires all four questions to be correct across greater/lower wording and forward/reversed order. Source: runs/eval/temporal_qa_summary.json and runs/eval/arc_easy_summary.json.',
  `Motivation evidence: ${JSON.stringify(metrics.motivation)}. Across-subject traces illustrate two real walking windows from the fixed training/validation split. Temporal labels are derived from the summed per-axis half-window variances. Figure sources: poster/assets/architecture.pdf and poster/assets/motivation.pdf.`,
  `Formal run IDs: ${metrics.run_ids.join(', ')}.`,
];
const notesParagraph = descendants(notesBody, 'a:p')[0];
const finalParagraphProperties = notesParagraph.elements.findIndex(node => node.name === 'a:endParaRPr');
assert.ok(finalParagraphProperties >= 0, '模板讲者备注缺少段末格式');
notesParagraph.elements.splice(finalParagraphProperties, 0, { type: 'element', name: 'a:r', elements: [{ type: 'element', name: 'a:t', elements: [{ type: 'text', text: sourceNotes.join('\n\n') }] }] });
archive.file('ppt/notesSlides/notesSlide1.xml', xml.js2xml(notes, { compact: false }), { createFolders: false });
await fs.mkdir(path.dirname(candidatePath), { recursive: true });
await fs.writeFile(candidatePath, await archive.generateAsync({ type: 'nodebuffer', compression: 'DEFLATE' }));
console.log(`已填写课程模板：${candidatePath}`);
