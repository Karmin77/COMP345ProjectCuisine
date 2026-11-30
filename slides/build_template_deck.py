"""Fill the official course template with the final-presentation content.

    python slides/build_template_deck.py      (from the repository root)

Reads slides/CS345_term_project_template.pptx (the course template, unchanged:
its slide titles, backgrounds, footer, and logo are kept), duplicates the
"Results" slide as the template allows, fills every slide, and writes
slides/COMP345_final_presentation.pptx.  Needs python-pptx (>= 1.0).
"""

from __future__ import annotations

import copy
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "slides" / "CS345_term_project_template.pptx"
OUT = ROOT / "slides" / "COMP345_final_presentation.pptx"
FIG = ROOT / "report" / "figures"

NAVY = RGBColor(0x00, 0x20, 0x5B)
GREY = RGBColor(0x55, 0x5F, 0x73)
FONT = "Lato"
MONO = "Courier New"
X0, W0 = 0.9, 18.2          # content box, inches (slide is 20 x 11.25)
TOP = 2.95                  # content starts below a two-line subtitle
GRID_STYLE = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # built-in "No Style, Table Grid"


# ------------------------------------------------------------------ helpers
def shape_starting(slide, prefix: str):
    for shape in slide.shapes:
        if shape.has_text_frame and shape.text_frame.text.strip().startswith(prefix):
            return shape
    raise KeyError(prefix)


def replace_text(shape, text: str) -> None:
    """Replace a template text box's text but keep its first run's formatting."""

    tf = shape.text_frame
    first = tf.paragraphs[0]
    for extra in tf.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    runs = first.runs
    for extra in runs[1:]:
        extra._r.getparent().remove(extra._r)
    runs[0].text = text


def remove(shape) -> None:
    shape._element.getparent().remove(shape._element)


def style_run(run, size: float, *, bold=False, color=NAVY, font=FONT, italic=False) -> None:
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = font


def bulletise(paragraph, level: int = 0, size: float = 22) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    indent = Pt(size * 1.0)
    pPr.set("marL", str(int(indent * (level + 1) + Pt(4) * level)))
    pPr.set("indent", str(-int(indent)))
    for tag in ("a:buNone", "a:buChar", "a:buFont"):
        for old in pPr.findall(qn(tag)):
            pPr.remove(old)
    font = etree.SubElement(pPr, qn("a:buFont"))
    font.set("typeface", "Arial")
    char = etree.SubElement(pPr, qn("a:buChar"))
    char.set("char", "•" if level == 0 else "–")


def text_box(slide, x, y, w, h, items, *, size=22, gap=8, anchor=MSO_ANCHOR.TOP):
    """items: str | (str, opts) where opts may set bullet, level, bold, size, font, color, align."""

    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    for i, item in enumerate(items):
        text, opts = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        s = opts.get("size", size)
        segments = text if isinstance(text, list) else [(text, {})]
        for seg_text, seg_opts in segments:
            run = p.add_run()
            run.text = seg_text
            style_run(run, seg_opts.get("size", s), bold=seg_opts.get("bold", opts.get("bold", False)),
                      color=opts.get("color", NAVY), font=seg_opts.get("font", opts.get("font", FONT)),
                      italic=opts.get("italic", False))
        p.space_after = Pt(opts.get("gap", gap))
        if "align" in opts:
            p.alignment = opts["align"]
        if opts.get("bullet"):
            bulletise(p, opts.get("level", 0), s)
    return box


def table(slide, rows, x, y, col_w, *, size=20, row_h=0.56, bold_rows=(0,), bold_cells=(), mono_col=None,
          left_cols=(0,)):
    shape = slide.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y), Inches(sum(col_w)),
                                   Inches(row_h * len(rows)))
    tbl_el = shape._element.graphic.graphicData.tbl
    tblPr = tbl_el.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    for old in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(old)
    sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = GRID_STYLE
    tbl = shape.table
    for j, w in enumerate(col_w):
        tbl.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = value
            style_run(run, size, bold=(i in bold_rows) or ((i, j) in bold_cells) or ((i, None) in bold_cells),
                      font=MONO if (mono_col == j and i > 0) else FONT)
    return shape


def picture(slide, name, x, y, max_w, max_h):
    from PIL import Image

    path = FIG / name
    with Image.open(path) as im:
        ratio = im.size[1] / im.size[0]
    w = max_w
    h = w * ratio
    if h > max_h:
        h = max_h
        w = h / ratio
    return slide.shapes.add_picture(str(path), Inches(x + (max_w - w) / 2), Inches(y), Inches(w), Inches(h))


def box(slide, x, y, w, h, lines, *, size=21):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    shape.line.color.rgb = NAVY
    shape.line.width = Pt(2)
    shape.shadow.inherit = False
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, (text, bold) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = text
        style_run(run, size if bold else size - 2, bold=bold)
    return shape


def arrow(slide, x1, y1, x2, y2):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = NAVY
    line.line.width = Pt(2.25)
    ln = line.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return line


def duplicate(prs, source_index: int, insert_at: int):
    """Copy a slide (shapes and image relationships) as the template invites for Results."""

    src = prs.slides[source_index]
    dst = prs.slides.add_slide(src.slide_layout)
    for shape in list(dst.shapes):
        remove(shape)
    rid_map = {}
    for rid, rel in src.part.rels.items():
        if rel.reltype.endswith("/image"):
            rid_map[rid] = dst.part.relate_to(rel.target_part, rel.reltype)
    for element in src.shapes._spTree.iterchildren():
        if element.tag in (qn("p:nvGrpSpPr"), qn("p:grpSpPr")):
            continue
        clone = copy.deepcopy(element)
        for blip in clone.iter(qn("a:blip")):
            old = blip.get(qn("r:embed"))
            if old in rid_map:
                blip.set(qn("r:embed"), rid_map[old])
        dst.shapes._spTree.append(clone)
    ids = prs.slides._sldIdLst
    new = ids[-1]
    ids.remove(new)
    ids.insert(insert_at, new)
    return dst


def set_page_number(slide, number: int) -> None:
    for shape in slide.shapes:
        if shape.has_text_frame and shape.text_frame.text.strip().isdigit():
            replace_text(shape, str(number))
            return


def fill(slide, subtitle: str, notes: str):
    replace_text(shape_starting(slide, "[Put"), subtitle)
    remove(shape_starting(slide, "[figures/text"))
    slide.notes_slide.notes_text_frame.text = notes


def B(text, level=0, **opts):
    return (text, dict(bullet=True, level=level, **opts))


def H(text, **opts):
    return (text, dict(bold=True, size=opts.pop("size", 24), gap=opts.pop("gap", 4), **opts))


# ------------------------------------------------------------------ content
def build() -> None:
    prs = Presentation(str(TEMPLATE))
    results_index = 6  # 0-based index of the template's "Results" slide
    for k in range(4):  # five Results slides in total
        duplicate(prs, results_index, results_index + 1 + k)
    s = list(prs.slides)
    title, background, problem, data, arch, training = s[:6]
    r1, r2, r3, r4, r5 = s[6:11]
    discussion = s[11]

    # 1 title -----------------------------------------------------------
    t = shape_starting(title, "[Term Project Title]")
    replace_text(t, "Frozen LLM Embeddings Need Not Beat TF-IDF\nfor Cuisine Classification from Ingredient Lists")
    t.left, t.width, t.top = Inches(0.9), Inches(18.2), Inches(2.55)
    p = t.text_frame.paragraphs[0]
    p.line_spacing = Pt(66)
    for run in p.runs:
        run.font.size = Pt(52)
    replace_text(shape_starting(title, "[Group member"), "Ruoyu Gu (rg186)")
    title.notes_slide.notes_text_frame.text = (
        "One question: if the classifier is held fixed, is a frozen LLM embedding a better input than TF-IDF?")

    # 2 background ------------------------------------------------------
    fill(background,
         "Frozen LLM embeddings are popular drop-in features, but it is unclear whether they beat classical "
         "TF-IDF on short, keyword-like text when the classifier is held fixed.",
         "Short lexical text has a strong classical baseline. Linear probes measure what a frozen representation "
         "makes linearly available. Embeddings are known to be anisotropic.")
    text_box(background, X0, TOP, W0, 7.0, [
        B("TF-IDF with a linear classifier is a strong baseline for short, keyword-driven text "
          "(Joachims, 1998; Wang & Manning, 2012)"),
        B("A linear probe on a frozen representation measures what information is linearly accessible "
          "(Alain & Bengio, 2016)"),
        B("Text-embedding models such as Gemini Embedding are trained for retrieval and similarity; "
          "classification is one of many benchmark tasks (Lee et al., 2025; Muennighoff et al., 2023)"),
        B("Learned embeddings are anisotropic (they occupy a narrow cone); centring or whitening helps "
          "downstream use (Ethayarajh, 2019; Mu & Viswanath, 2018; Su et al., 2021)"),
        B("Standardising inputs is classical advice for gradient-trained models (LeCun et al., 1998)"),
        B("This project: hold the classifier, splits, and text fixed, change only the representation, "
          "and then diagnose why one wins"),
    ], size=26, gap=18)

    # 3 problem statement -----------------------------------------------
    fill(problem,
         "Preregistered hypothesis: with the same linear classifier, a frozen Gemini embedding will not beat "
         "TF-IDF by 0.02 macro-F1 or more at 100% training data.",
         "The hypothesis was fixed in the proposal. After the midterm, the instructor asked why the embedding "
         "underperforms; four candidate causes, each with its own test.")
    text_box(problem, X0, TOP, W0, 7.0, [
        B("Task: predict 1 of 20 cuisines from an unordered ingredient list"),
        B("Secondary questions: does the embedding help more when labels are scarce? Does fusing the two "
          "representations help?"),
        B("Post-hoc question (from the instructor): why does the embedding underperform? "
          "Four candidate causes, each with a targeted test:"),
        B("H-cond: the probe is under-fit on the embedding's small coordinate scale", 1),
        B("H-dim: 768 dense dimensions are an information bottleneck", 1),
        B("H-lin: the information is present but not linearly accessible", 1),
        B("H-rare: rare signature ingredients are blurred in the dense vector", 1),
    ], size=26, gap=16)

    # 4 data --------------------------------------------------------------
    fill(data,
         "Kaggle What's Cooking (kaggle.com/c/whats-cooking): 39,774 labelled recipes, 20 cuisines. "
         "Gemini embeddings come from the Gemini API, called once and cached.",
         "Identical ingredient lists form a group that never crosses a split, so duplicates cannot leak. "
         "Classes are imbalanced, so macro-F1 is the primary metric.")
    table(data, [
        ["Labelled recipes", "39,774"],
        ["Cuisines", "20 (Italian 7,838 ... Brazilian 467)"],
        ["Ingredient-list groups", "39,242"],
        ["Outer evaluation", "3 stratified, group-aware folds"],
        ["Per fold: train / val / test", "≈22.7k / 3.8k / 13.3k"],
        ["Training proportions (nested)", "2, 5, 10, 20, 40, 60, 80, 100%"],
        ["Replication split", "fresh group-aware split, seed 2027"],
    ], X0, TOP, [5.6, 6.6], size=21, row_h=0.6, bold_rows=(), left_cols=(0, 1))
    text_box(data, X0, TOP + 4.55, 12.2, 2.6, [
        B("Each list is lowercased, sorted, and newline-joined; the same string feeds TF-IDF and Gemini"),
        B("Identical lists form a group that never crosses a split boundary"),
        B("Macro-F1 is the primary metric because classes are imbalanced"),
    ], size=22, gap=8)
    text_box(data, 14.0, TOP, 5.1, 6.0, [
        ("Example input", dict(bold=True, size=22, gap=10)),
        *[(line, dict(font=MONO, size=20, gap=2)) for line in
          ["black olives", "feta cheese crumbles", "garbanzo beans", "garlic", "grape tomatoes", "pepper",
           "purple onion", "romaine lettuce", "seasoning"]],
        ("Label: greek", dict(bold=True, size=22, gap=0)),
    ])

    # 5 architecture ------------------------------------------------------
    fill(arch,
         "Both representations feed the same linear softmax probe, softmax(Wz + b); two fusion arms combine them. "
         "Only the input changes.",
         "Same classifier, loss, splits, and text; only the representation changes. The Gemini model is a frozen "
         "feature extractor; everything after the one-time API call runs offline.")
    y_mid = TOP + 2.35
    box(arch, 0.9, y_mid - 0.85, 3.5, 1.7, [("Ingredient list", True), ("normalised and sorted", False)])
    box(arch, 5.3, TOP + 0.1, 4.3, 1.75, [("TF-IDF", True), ("sparse, ≈3k features,", False),
                                          ("fit on training rows", False)])
    box(arch, 5.3, TOP + 2.85, 4.3, 1.75, [("gemini-embedding-001", True), ("768-d, frozen,", False),
                                           ("called once and cached", False)])
    box(arch, 10.5, y_mid - 0.875, 4.4, 1.75, [("Linear softmax probe", True), ("softmax(Wz + b)", False),
                                               ("identical for both inputs", False)])
    box(arch, 15.8, y_mid - 0.6, 3.3, 1.2, [("20 cuisines", True)])
    arrow(arch, 4.4, y_mid, 5.3, TOP + 0.975)
    arrow(arch, 4.4, y_mid, 5.3, TOP + 3.725)
    arrow(arch, 9.6, TOP + 0.975, 10.5, y_mid)
    arrow(arch, 9.6, TOP + 3.725, 10.5, y_mid)
    arrow(arch, 14.9, y_mid, 15.8, y_mid)
    text_box(arch, X0, TOP + 5.0, W0, 2.1, [
        B([("Probability fusion (late): ", dict(bold=True)),
           ("a second probe on the 40 class probabilities of the two base probes, trained on out-of-fold "
            "predictions", {})]),
        B([("Feature fusion (early): ", dict(bold=True)),
           ("one probe on [z_TF-IDF | α z_Gemini], α ∈ {0.25, 1, 4} chosen on validation", {})]),
        B([("Generalisation check: ", dict(bold=True)),
           ("all-MiniLM-L6-v2 (384-d), bge-base-en-v1.5 and e5-base-v2 (768-d), run locally", {})]),
    ], size=22, gap=8)

    # 6 training ----------------------------------------------------------
    fill(training,
         "Cross-entropy with an L2 penalty. Preregistered: Adam with a small grid and a 60-epoch cap. "
         "Post-hoc: standardised inputs and L-BFGS run to convergence.",
         "The loss curves already show the problem. TF-IDF's Adam run reaches the loss of the converged fit. "
         "Gemini's plateaus far above its own: the fixed weight decay acts as a strong prior on inputs this small.")
    table(training, [
        ["", "Preregistered", "Post-hoc (corrected)"],
        ["Optimiser", "Adam, batch 512, ≤60 epochs, early stop", "Full-batch L-BFGS to convergence"],
        ["Tuned on validation", "lr {0.003, 0.01}, weight decay {1e-5, 1e-3}", "L2 from 1e-7 to 1e-1"],
        ["Gemini input", "raw", "standardised per dimension"],
        ["Fusion stacker", "same Adam budget", "L-BFGS on log-probabilities"],
    ], X0, TOP, [2.4, 3.5, 2.6], size=18, row_h=0.95, bold_rows=(0,), left_cols=(0, 1, 2))
    text_box(training, X0, TOP + 5.0, 8.5, 2.1, [
        B("Evaluation: test macro-F1 on 3 outer folds × 8 training sizes"),
        B("Uncertainty: paired group bootstrap, 2,000 replicates"),
    ], size=21, gap=6)
    pic = picture(training, "training_curves.png", 9.8, TOP, 9.3, 5.6)
    text_box(training, 9.8, TOP + pic.height / 914400 + 0.15, 9.3, 1.6, [
        ("TF-IDF's Adam run reaches its converged loss; Gemini's plateaus far above its own (0.86 vs 0.72).",
         dict(size=19, italic=True)),
    ])

    # 7 results: preregistered ---------------------------------------------
    fill(r1,
         "Preregistered study: TF-IDF beats the Gemini embedding (0.705 vs 0.646 macro-F1), so the hypothesis "
         "is supported. But one number looks wrong.",
         "Primary contrast minus 0.059, far below plus 0.02. Note 0.085 for probability fusion at 2 percent: "
         "lower than both of its inputs, which should not happen.")
    table(r1, [
        ["Method (100% training)", "Macro-F1", "Accuracy", "Difference vs TF-IDF [95% CI]"],
        ["TF-IDF", "0.705", "0.782", "-"],
        ["Gemini embedding", "0.646", "0.763", "-0.059  [-0.065, -0.052]"],
        ["Probability fusion", "0.720", "0.795", "+0.015  [+0.012, +0.018]"],
        ["Feature fusion", "0.725", "0.800", "+0.021  [+0.016, +0.025]"],
    ], X0, TOP, [5.6, 2.8, 2.8, 6.8], size=22, row_h=0.66)
    text_box(r1, X0, TOP + 4.0, W0, 3.0, [
        B("Hypothesis supported: the interval lies far below +0.02"),
        B("TF-IDF also leads the embedding at every training size, from 2% to 100%"),
        B("Red flag: at 2% training, probability fusion scores 0.085, below both of its own inputs "
          "(0.311 and 0.188). That points at the training procedure, not the representation"),
    ], size=24, gap=12)

    # 8 results: why --------------------------------------------------------
    fill(r2,
         "Why? The probe was under-fit, not the embedding: the cuisine signal lives in coordinates of "
         "scale ≈0.01, which a fixed Adam and weight-decay budget cannot fit.",
         "All vectors point mostly the same way; cuisine information is in tiny deviations. Same linear model, "
         "only input scaling and optimiser change. Either fix alone closes the gap; TF-IDF does not move at "
         "full data.")
    stats = [("81%", "of the average vector's energy lies in one shared direction"),
             ("0.81", "cosine similarity between two random recipes"),
             ("0.009", "average standard deviation of one coordinate")]
    for k, (big, small) in enumerate(stats):
        text_box(r2, X0 + k * 6.15, TOP - 0.05, 5.8, 1.9, [
            (big, dict(bold=True, size=48, gap=0)), (small, dict(size=20, gap=0))])
    table(r2, [
        ["Same linear softmax probe (macro-F1)", "2% data", "20% data", "100% data"],
        ["TF-IDF, preregistered (Adam)", "0.311", "0.612", "0.705"],
        ["TF-IDF, trained to convergence", "0.421", "0.622", "0.705"],
        ["Gemini, preregistered (Adam, raw)", "0.188", "0.582", "0.646"],
        ["Gemini, standardised + converged", "0.496", "0.648", "0.711"],
    ], X0, TOP + 1.95, [7.7, 3.2, 3.2, 3.2], size=21, row_h=0.56, bold_rows=(0, 4))
    text_box(r2, X0, TOP + 5.0, W0, 2.1, [
        B("Either fix alone closes the gap: standardising only gives 0.701; converging on raw inputs gives 0.710"),
        B("Trained properly, Gemini ties TF-IDF at 100% (+0.006) and beats it with few labels (0.496 vs 0.421 "
          "at 2%)"),
    ], size=22, gap=8)

    # 9 results: other causes ------------------------------------------------
    fill(r3,
         "Other explanations, tested on the same splits: dimensionality and non-linearity are ruled out; "
         "blurred rare ingredients are a real but small effect.",
         "Compressing TF-IDF to 768 dimensions makes it worse than Gemini. kNN and MLP keep the ranking. "
         "Rare signature ingredients are read out of the dense vector far less reliably.")
    table(r3, [
        ["Candidate cause", "Test", "Result (Gemini vs TF-IDF)", "Verdict"],
        ["Under-fit probe", "Standardise + converge", "0.646 → 0.711 (TF-IDF 0.705)", "Main cause"],
        ["768 dims too few", "TF-IDF compressed to k dims (SVD)", "k = 768: 0.711 vs 0.684", "No"],
        ["Non-linear information", "kNN and MLP read-outs", "kNN 0.674 vs 0.644; MLP 0.718 vs 0.707", "No"],
        ["Rare ingredients blurred", "Predict which ingredients are present",
         "AP 0.31 vs 0.62 (ingredients seen 5-30 times)", "Yes, small"],
    ], X0, TOP, [3.9, 4.6, 6.9, 2.8], size=20, row_h=0.8, left_cols=(0, 1, 2, 3))
    text_box(r3, X0, TOP + 4.45, W0, 2.6, [
        B("A rare signature ingredient (cachaca, asafoetida, gochugaru) is a strong sparse feature for TF-IDF, "
          "but only a small change to a dense vector"),
        B("At the cuisine level the cost is small: converged Gemini trails TF-IDF on 7 of 20 cuisines, by at "
          "most 0.023 F1"),
    ], size=22, gap=10)

    # 10 results: corrected + replication ---------------------------------------
    fill(r4,
         "Corrected study: trained properly, Gemini ties TF-IDF at full data and beats it with few labels; "
         "this replicates on a fresh split.",
         "Left: preregistered curves. Right: the same models trained to convergence. The low-data advantage "
         "replicates; at full data the fresh split gives a tie, so I call it a tie.")
    pic = picture(r4, "learning_curves_original_vs_corrected.png", X0, TOP - 0.1, W0, 5.55)
    y = TOP - 0.1 + pic.height / 914400 + 0.15
    text_box(r4, X0, y, W0, 10.0 - y, [
        B("Replicated on an independent split (seed 2027): Gemini +0.051 [+0.045, +0.058] at 2%, tied at 100% "
          "(+0.003 [-0.002, +0.009])"),
        B("Probability fusion no longer collapses (its stacker had only 60 Adam steps) and is best: 0.728"),
        B("Gemini's lead is largest on recipes with an ingredient unseen in training (73% of test recipes at 2%, "
          "7% at 100%)"),
    ], size=21, gap=6)

    # 11 results: open-source embedders ---------------------------------------
    fill(r5,
         "Does it generalise? Three open-source embedders show the same probing pitfall, but even converged "
         "they stay 0.04-0.08 below TF-IDF.",
         "The probing pitfall is general; matching TF-IDF after correction was seen only for Gemini.")
    table(r5, [
        ["Preregistered → converged", "Shared direction", "2% data", "100% data", "vs TF-IDF at 100%"],
        ["TF-IDF", "-", "0.311 → 0.421", "0.705 → 0.705", "-"],
        ["Gemini (768-d)", "81%", "0.188 → 0.496", "0.646 → 0.711", "+0.006"],
        ["E5-base (768-d)", "84%", "0.206 → 0.411", "0.606 → 0.664", "-0.042"],
        ["BGE-base (768-d)", "71%", "0.254 → 0.409", "0.624 → 0.655", "-0.050"],
        ["MiniLM (384-d)", "49%", "0.215 → 0.345", "0.585 → 0.623", "-0.083"],
    ], X0, TOP, [5.2, 3.0, 3.4, 3.4, 3.2], size=21, row_h=0.6, bold_rows=(0, 2))
    text_box(r5, X0, TOP + 4.0, W0, 3.0, [
        B("The pitfall is general: the preregistered protocol under-fits every embedding, but not TF-IDF"),
        B("Matching TF-IDF is not: the open models stay below it at 100% (all 95% CIs exclude 0)"),
        B("A larger shared direction does not mean a worse embedding: E5 has the largest and is the best "
          "open model"),
    ], size=22, gap=10)

    # 12 discussion ---------------------------------------------------------------
    fill(discussion,
         "The embedding was not worse; it was read out badly. Probe API embeddings with standardised inputs "
         "and converged training.",
         "Headline result stands, explanation changed. Failure analysis: 15% of recipes are wrong for every "
         "method. Limitations and next steps on the right.")
    col_w = 8.75
    text_box(discussion, X0, TOP - 0.05, col_w, 7.0, [
        H("Core takeaways"),
        B("The preregistered hypothesis holds: Gemini does not beat TF-IDF by 0.02", size=21),
        B("The -0.059 gap was an under-fit probe; converged, Gemini ties at 100% and wins with few labels",
          size=20),
        B("Fusing both representations is best (0.728 macro-F1)", size=21, gap=14),
        H("Failure analysis"),
        B("15% of recipes are wrong for every method: neighbouring cuisines (French → Italian, "
          "Cajun → Southern US)", size=21),
        B("Dish types that span cuisines (cakes, desserts, drinks) reach only 60-66% accuracy; 14 identical "
          "lists carry conflicting labels", size=21),
    ], size=21, gap=6)
    text_box(discussion, X0 + col_w + 0.7, TOP - 0.05, col_w, 7.0, [
        H("Limitations"),
        B("The diagnostics are post-hoc; the core claims replicated on one fresh split, the deeper analyses "
          "were not re-tested", size=21),
        B("One dataset, one text format, one API model", size=21, gap=14),
        H("Next steps"),
        B("Separate regularisation for the sparse and dense blocks of feature fusion", size=21),
        B("Other text formats and task types; test why the open embedders lag", size=21, gap=14),
        H("Code and demo"),
        ("github.com/Karmin77/COMP345ProjectCuisine", dict(size=17, font=MONO)),
        ("Model: huggingface.co/Karmin77/comp345-cuisine-linear-probes", dict(size=17, font=MONO)),
        ("Web app: huggingface.co/spaces/Karmin77/whats-cooking-cuisine", dict(size=17, font=MONO)),
    ], size=21, gap=6)

    for number, slide in enumerate(prs.slides):
        if number:
            set_page_number(slide, number)
    prs.save(str(OUT))
    print("wrote", OUT)


if __name__ == "__main__":
    build()
