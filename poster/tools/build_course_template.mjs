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
  output: { type: 'string', default: path.join(root, 'poster/course-template/csc5051-b12-poster-course-template.pptx') },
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

function contentSignature(node) {
  if (node.name === 'a:t') return { ...node, elements: [] };
  if (node.name === 'p:spTree') {
    return { ...node, elements: node.elements.filter(child => !descendants(child, 'p:cNvPr').some(properties => properties.attributes.id === '116')).map(contentSignature) };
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
fillParagraph(95, 1, ['Authors: ', 'XUE Yantong', '', '']);
fillParagraph(95, 2, ['Student IDs', ': 226040278']);
fillParagraph(95, 3, ['Email:', '  226040278@link.cuhk.edu.cn']);
fillParagraph(98, 0, ['Introduction', '', '', '']);

fillParagraph(99, 0, [
  'We study how a frozen large language model (LLM) can recognize human activity from smartphone accelerometers while retaining its English question-answering ability.',
]);
fillParagraph(99, 1, [
  'UCI HAR provides ', 'three-axis ', 'acceleration', ' recorded at 50 Hz. Each ',
  '2.56-second ', 'window', ' contains 128 samples. We use ', '17',
  ' training subjects, four validation subjects and ', 'nine',
  ' official test subjects. The test split contains ', '2,947', ' windows across six activities.',
]);
fillParagraph(99, 2, [
  'We compare numerical text, soft prompts and late-layer cross-attention over Qwen2.5-1.5B-Instruct. The language model remains frozen. Only a six-class head and, where applicable, a small signal adapter receive updates.',
]);
fillParagraph(99, 3, [
  'Our research question is whether comparing acceleration variability between the two halves of a window improves recognition on new subjects. We compare English temporal QA with a binary head trained from the same labels.',
]);
fillParagraph(99, 4, [
  `Across ${metrics.formal_runs} formal runs, we vary training subjects (4, 8, 12 and 17) and use two seeds. Both adapters also compare patch lengths of 16 and 8 samples. Models train for eight epochs with batches of 32 windows. Validation macro F1 selects each checkpoint. We report activity macro F1, text accuracy and temporal consistency. Dataset: `,
  'UCI HAR', '.',
]);

fillParagraph(101, 0, ['I. Frozen LLM with Three Interfaces']);
fillParagraph(101, 1, ['Numerical Text and Soft Prompts']);
fillParagraph(101, 2, [
  'Numerical text serializes 128 x 3 values. Soft prompts encode the signal with a shared 1-D convolution, pool consecutive patches and prepend projected vectors to the activity question. A frozen Qwen backbone supplies features for a six-class head.',
]);
fillParagraph(101, 3, ['Residual Cross-attention']);
fillParagraph(101, 4, [
  'After layer 24, question tokens attend to signal patches through a trainable residual module. This configuration trains 112,646 parameters. The ordinary text path remains unchanged when no signal is supplied.',
]);
fillParagraph(101, 5, ['II. Same-window Auxiliary Training']);
fillParagraph(101, 6, [
  `Temporal QA predicts A/B for greater or lower variability in the first or second half. A binary head uses the same labels. We jointly train activity and auxiliary losses, select checkpoints by validation macro F1, and test all four forward/reversed questions. ARC-Easy uses ${metrics.arc_questions} questions with a fixed unrelated training window.`,
]);
fillParagraph(112, 0, ['Activity Recognition']);
fillParagraph(113, 0, ['Text ', 'Retention']);
fillParagraph(90, 15, [
  `At p=8, soft prompts reach F1 ${metrics.soft_p8_f1.toFixed(4)}. Cross-attention reaches ${metrics.cross_p8_f1.toFixed(4)} with ${(100 * metrics.cross_p8_arc).toFixed(2)}% ARC-Easy accuracy. At p=16, binary supervision adds ${metrics.binary_f1_gain.toFixed(4)} to soft-prompt F1. Temporal QA passes ${(100 * metrics.qa_min).toFixed(2)}%-${(100 * metrics.qa_max).toFixed(2)}% of four-question tests. Evidence covers two seeds and one dataset.`,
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
descendants(motivationFrame, 'a:off')[0].attributes = structuredClone(position);
descendants(motivationFrame, 'a:ext')[0].attributes = { cx: String(motivationWidth), cy: String(Number(qrPosition.y) - Number(position.y) - 20 * 12700) };
const motivationText = descendants(motivationBody, 'p:txBody')[0];
const bodyProperties = structuredClone(descendants(motivationText, 'a:bodyPr')[0]);
bodyProperties.attributes = { ...bodyProperties.attributes, wrap: 'square', lIns: '0', rIns: '0', tIns: '25400', bIns: '25400', anchor: 't' };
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
  `Motivation evidence: ${JSON.stringify(metrics.motivation)}. Across-subject traces illustrate two real walking windows from the fixed training/validation split. Temporal labels are derived from the summed per-axis half-window variances. Figure sources: poster/assets/course-template/architecture.pdf and poster/assets/course-template/motivation.pdf.`,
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
