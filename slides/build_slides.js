// Build the final presentation: plain black text on white, native tables, report figures.
//   npm install pptxgenjs@3.12.0   (once, anywhere on NODE_PATH)
//   node slides/build_slides.js     (from the repository root)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const FIG = path.join(ROOT, "report", "figures");
const OUT = path.join(__dirname, "COMP345_final_presentation_plain.pptx");

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.author = "Ruoyu Gu";
pres.title = "Frozen LLM Embeddings Need Not Beat TF-IDF";
pres.theme = { headFontFace: "Arial", bodyFontFace: "Arial" };

const BLACK = "000000";
const GREY = "555555";
const RULE = "999999";
const W = 13.33;
const M = 0.6; // side margin

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.4, w: W - 2 * M, h: 0.8,
      fontSize: 30, bold: true, color: BLACK, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: W - 1.0, y: 7.0, w: 0.5, h: 0.3, fontSize: 11, color: GREY, align: "right" },
});

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

// Place a figure inside a box, keeping its aspect ratio.
function figure(slide, name, x, y, maxW, maxH, alt) {
  const file = path.join(FIG, name);
  const s = pngSize(file);
  let w = maxW;
  let h = (w * s.h) / s.w;
  if (h > maxH) { h = maxH; w = (h * s.w) / s.h; }
  slide.addImage({ path: file, x: x + (maxW - w) / 2, y, w, h, altText: alt });
  return h;
}

function bullets(slide, items, x, y, w, h, size = 18) {
  const runs = items.map((t, i) => {
    const sub = typeof t === "object" && t.sub;
    const text = typeof t === "object" ? t.text : t;
    return { text, options: { bullet: sub ? { indent: 18 } : true, indentLevel: sub ? 1 : 0,
      fontSize: sub ? size - 2 : size, color: BLACK, breakLine: i < items.length - 1, paraSpaceAfter: 8 } };
  });
  slide.addText(runs, { x, y, w, h, valign: "top", margin: 0, isTextBox: true });
}

function text(slide, t, x, y, w, h, opts = {}) {
  slide.addText(t, { x, y, w, h, fontSize: 18, color: BLACK, valign: "top", margin: 0, isTextBox: true, ...opts });
}

function table(slide, rows, x, y, colW, opts = {}) {
  const size = opts.fontSize || 16;
  const body = rows.map((r, i) => r.map((c, j) => {
    const cell = typeof c === "object" ? c : { text: String(c) };
    return { text: cell.text, options: {
      bold: i === 0 || cell.bold === true, fontSize: size, color: BLACK,
      align: j === 0 || opts.leftAll ? "left" : "center", valign: "middle",
      fontFace: i > 0 && j === 0 && opts.monoFirst ? "Courier New" : "Arial",
      fill: { color: "FFFFFF" }, border: { type: "solid", pt: 0.75, color: RULE }, margin: 0.06 } };
  }));
  slide.addTable(body, { x, y, colW, rowH: opts.rowH || 0.42 });
}

function content(title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}

// 1 ---------------------------------------------------------------- title
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  text(s, "Frozen LLM Embeddings Need Not Beat TF-IDF\nfor Cuisine Classification from Ingredient Lists",
    M, 2.0, W - 2 * M, 1.6, { fontSize: 34, bold: true });
  text(s, "Ruoyu Gu (rg186)\nCOMP 345 Final Project, Fall 2026", M, 4.0, W - 2 * M, 0.9, { fontSize: 20 });
  text(s, "Code: github.com/Karmin77/COMP345ProjectCuisine", M, 5.2, W - 2 * M, 0.4, { fontSize: 16, color: GREY });
  s.addNotes("One question: is a frozen LLM embedding a better input than classical TF-IDF for a simple classifier, and if not, why not.");
}

// 2 ---------------------------------------------------------------- problem and setup
{
  const s = content("Problem, hypothesis, and setup",
    "Ingredient lists are short and lexical. We keep the classifier fixed and change only the representation. Everything after the one-time API call runs offline; group-aware splits stop duplicate ingredient lists from leaking between train and test.");
  bullets(s, [
    "Task: predict 1 of 20 cuisines from an ingredient list (Kaggle What's Cooking, 39,774 recipes)",
    "Question: with the same linear classifier, is a frozen LLM embedding (gemini-embedding-001, 768-d, via API) a better input than TF-IDF?",
    "Preregistered hypothesis: Gemini will NOT beat TF-IDF by 0.02 macro-F1 or more at 100% training",
    "Setup: same probe softmax(Wz + b) on either representation, plus probability fusion and feature fusion",
    "Evaluation: 3 group-aware folds x 8 training sizes (2% to 100%); macro-F1; paired group bootstrap",
  ], M, 1.5, 7.6, 5.2, 17);
  text(s, "Example input", 8.8, 1.5, 3.9, 0.4, { fontSize: 16, bold: true });
  text(s, "black olives\nfeta cheese crumbles\ngarbanzo beans\ngarlic\ngrape tomatoes\npepper\npurple onion\nromaine lettuce\nseasoning",
    8.8, 1.95, 3.9, 3.2, { fontSize: 16, fontFace: "Courier New" });
  text(s, "Label: greek", 8.8, 4.65, 3.9, 0.4, { fontSize: 16, bold: true });
}

// 4 ---------------------------------------------------------------- preregistered
{
  const s = content("Preregistered result: TF-IDF beats the Gemini embedding",
    "Primary contrast: minus 0.059 with an interval far below plus 0.02, so the hypothesis is supported. Note the 0.085 for probability fusion at 2 percent: lower than both of its inputs, which should be impossible for a sensible stacker.");
  table(s, [
    ["Method (100% training)", "Macro-F1", "Accuracy", "Difference vs TF-IDF [95% CI]"],
    ["TF-IDF", "0.705", "0.782", "-"],
    ["Gemini embedding", "0.646", "0.763", "-0.059  [-0.065, -0.052]"],
    ["Probability fusion", "0.720", "0.795", "+0.015  [+0.012, +0.018]"],
    ["Feature fusion", "0.725", "0.800", "+0.021  [+0.016, +0.025]"],
  ], M, 1.5, [3.6, 1.8, 1.8, 4.2]);
  bullets(s, [
    "Hypothesis supported: the interval is far below +0.02",
    "TF-IDF also leads at every training size, from 2% to 100%",
    "Red flag: probability fusion scores 0.085 at 2% training, below both of its own inputs (0.311, 0.188)",
  ], M, 4.2, W - 2 * M, 2.4);
}

// 5 ---------------------------------------------------------------- geometry
{
  const s = content("Why? The probe was under-fit, not the embedding",
    "Every Gemini vector points mostly in the same direction; the cuisine information lives in tiny deviations around it. A weight-decayed probe with a fixed Adam budget barely moves on inputs that small. Same linear model, only the input scaling and optimiser change: converged training adds nothing for TF-IDF at full data but 0.065 for Gemini.");
  const stats = [
    ["81%", "of the average vector's energy lies in one direction shared by all recipes"],
    ["0.81", "cosine similarity between two random recipes"],
    ["0.009", "average standard deviation of one coordinate"],
  ];
  stats.forEach(([big, small], i) => {
    const x = M + i * 4.1;
    text(s, big, x, 1.35, 3.8, 0.75, { fontSize: 36, bold: true });
    text(s, small, x, 2.1, 3.8, 0.6, { fontSize: 14 });
  });
  table(s, [
    ["Same linear softmax probe", "2% data", "20% data", "100% data"],
    ["TF-IDF, preregistered (Adam)", "0.311", "0.612", "0.705"],
    ["TF-IDF, trained to convergence", "0.421", "0.622", "0.705"],
    ["Gemini, preregistered (Adam, raw)", "0.188", "0.582", "0.646"],
    [{ text: "Gemini, standardised + converged", bold: true }, { text: "0.496", bold: true }, { text: "0.648", bold: true }, { text: "0.711", bold: true }],
  ], M, 2.95, [5.0, 2.0, 2.0, 2.0], { fontSize: 15, rowH: 0.38 });
  bullets(s, [
    "With inputs this small, fixed weight decay and 60 Adam epochs under-fit: the search always picked the largest learning rate and smallest weight decay and hit the epoch cap",
    "Trained properly, Gemini ties TF-IDF at 100% (+0.006; +0.003 on a fresh split) and beats it with few labels (0.496 vs 0.421 at 2%)",
  ], M, 5.1, W - 2 * M, 1.8, 16);
}

// 7 ---------------------------------------------------------------- E3-E5
{
  const s = content("What is and is not the cause",
    "Three other explanations were tested on the same splits. Dimensionality and non-linearity are ruled out. The rare-ingredient effect is real but small at the class level.");
  table(s, [
    ["Candidate cause", "Test", "Result (Gemini vs TF-IDF)", "Verdict"],
    ["Under-fit probe", "Converge + standardise", "0.646 → 0.711 (TF-IDF 0.705)", "Main cause"],
    ["768 dims too few", "Compress TF-IDF to k dims (SVD)", "k = 768: 0.711 vs 0.684", "No"],
    ["Information is non-linear", "kNN and MLP read-outs", "kNN 0.674 vs 0.644; MLP 0.718 vs 0.707", "No"],
    ["Rare ingredients blurred", "Predict which ingredients are present", "AP 0.31 vs 0.62 (ingredients seen 5-30 times)", "Yes, small effect"],
  ], M, 1.5, [3.0, 3.3, 4.4, 1.43], { fontSize: 15, rowH: 0.55, leftAll: true });
  bullets(s, [
    "A rare signature ingredient (cachaca, asafoetida, gochugaru) is a strong sparse feature for TF-IDF, but only a small change to a dense vector",
  ], M, 5.0, W - 2 * M, 1.4);
}

// 8 ---------------------------------------------------------------- corrected study
{
  const s = content("Corrected study: all four methods with converged probes",
    "Left: the preregistered curves. Right: the same models trained to convergence. Gemini now beats TF-IDF at every training size and probability fusion no longer collapses.");
  figure(s, "learning_curves_original_vs_corrected.png", M, 1.3, W - 2 * M, 4.2,
    "Learning curves: preregistered vs corrected, macro-F1 against training size");
  bullets(s, [
    "Probability fusion is fixed (its stacker had only 60 Adam steps) and is now the best method: 0.728 (+0.022 over TF-IDF)",
    "Replicated on an independent split (seed 2027): Gemini +0.051 [+0.045, +0.058] at 2%, tied at 100% (+0.003 [-0.002, +0.009])",
  ], M, 5.75, W - 2 * M, 1.2, 16);
}

// 8a --------------------------------------------------------------- other embedders
{
  const s = content("Does it generalise? Three open-source embedders",
    "Same splits, same probes, three open-source models run locally. All three are anisotropic and all three are under-fit by the preregistered protocol. But even after correction they stay below TF-IDF: matching TF-IDF is specific to Gemini.");
  table(s, [
    ["Macro-F1: preregistered → converged", "Shared direction", "2% data", "100% data", "vs TF-IDF at 100%"],
    ["TF-IDF", "-", "0.311 → 0.421", "0.705 → 0.705", "-"],
    [{ text: "Gemini (768-d)", bold: true }, "81%", { text: "0.188 → 0.496", bold: true }, { text: "0.646 → 0.711", bold: true }, { text: "+0.006", bold: true }],
    ["E5-base (768-d)", "84%", "0.206 → 0.411", "0.606 → 0.664", "-0.042"],
    ["BGE-base (768-d)", "71%", "0.254 → 0.409", "0.624 → 0.655", "-0.050"],
    ["MiniLM (384-d)", "49%", "0.215 → 0.345", "0.585 → 0.623", "-0.083"],
  ], M, 1.5, [4.0, 1.9, 2.1, 2.1, 2.0]);
  bullets(s, [
    "The probing pitfall is general: every embedding is under-fit by the original protocol; TF-IDF is not",
    "Rivalling TF-IDF after correction is not: the open models stay 0.04-0.08 below it (all 95% CIs exclude 0)",
    "A larger shared direction does not mean a worse embedding (E5 has the largest and is the best open model)",
  ], M, 4.65, W - 2 * M, 2.2, 17);
}

// 8b --------------------------------------------------------------- deeper analysis + failure analysis
{
  const s = content("Where Gemini helps, and where every method fails",
    "Left: Gemini's lead is largest for recipes containing an ingredient the classifier never saw, and disappears once every ingredient has 20 or more training examples. Right: Gemini's own clusters; accuracy is high in cuisine-pure clusters and low in dish types like desserts, cakes, and drinks that span many cuisines. 15 percent of recipes are wrong for all methods; the big small-class losses of the preregistered run (Brazilian minus 0.22) were an under-fitting artefact and mostly vanish after correction.");
  figure(s, "deeper_mechanism.png", M, 1.25, W - 2 * M, 4.1,
    "Accuracy gap by rarity of the rarest ingredient, and per-cluster accuracy vs cuisine purity");
  bullets(s, [
    "Gemini wins where evidence is scarce: it places a rare or unseen ingredient near similar ones (73% of test recipes have an unseen ingredient at 2% data, 7% at 100%)",
    "Errors concentrate in cuisine-mixed dish types (cakes, desserts, drinks, breads: 60-66% accuracy) and neighbouring cuisines (French \u2192 Italian, Cajun \u2192 Southern US)",
  ], M, 5.55, W - 2 * M, 1.3, 16);
}

// 10 --------------------------------------------------------------- conclusions
{
  const s = content("Conclusions",
    "The headline result stands, but the explanation changed: the embedding was not worse, it was read out badly.");
  bullets(s, [
    "A frozen LLM embedding need not beat TF-IDF: the preregistered hypothesis holds in both studies",
    "The large initial gap was caused by how the embedding was probed, not by what it contains; three open-source embedders show the same pitfall",
    "Once trained properly, Gemini matches TF-IDF with all the data and beats it with few labels, because it generalises to ingredients with little or no training evidence (smaller open models do not)",
    "Its one real weakness: rare signature ingredients are blurred in the dense vector",
    "Fusing both representations is best (0.728 macro-F1)",
    "Lesson for probing API embeddings: standardise them, train the probe to convergence, and check that the chosen hyperparameters are not at the edge of the grid",
  ], M, 1.5, W - 2 * M, 5.3, 18);
}

// 11 --------------------------------------------------------------- demo
{
  const s = content("Reproducibility and demo",
    "results.py prints every table from committed files in about a second. predict.py runs the exported models on recipes they never saw.");
  table(s, [
    ["Command", "What it does"],
    ["python results.py", "Prints every core result table (about 1 s, no API key)"],
    ["python predict.py --random 3", "Live inference on held-out recipes, all three models"],
    ["python predict.py --ingredients \"...\"", "Predicts a typed-in ingredient list (TF-IDF offline)"],
    ["python app/app.py", "Interactive web app (Gradio)"],
  ], M, 1.5, [5.2, 6.9], { fontSize: 16, rowH: 0.5, leftAll: true, monoFirst: true });
  bullets(s, [
    "Code, report, and README with compute requirements: github.com/Karmin77/COMP345ProjectCuisine",
    "Models: 0.6 MB bundle of NumPy arrays with a Hugging Face model card",
  ], M, 4.6, W - 2 * M, 1.6, 16);
}

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT));
