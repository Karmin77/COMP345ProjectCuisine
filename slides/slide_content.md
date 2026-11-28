# Slide content for CS345_term_project_template.pptx

Content to paste into the official template (keep its bolded slide titles).
Each block lists the on-slide text, the figure to place (PNG in
`report/figures/`), and speaker notes for the 2 December recitation. Map the
blocks to the template's sections by name; if the template has fewer slides,
merge the "Why" blocks.

---

## Title

**Frozen LLM Embeddings Need Not Beat TF-IDF for Cuisine Classification from Ingredient Lists**
Ruoyu Gu (rg186) - COMP 345, Fall 2026
Code: github.com/Karmin77/COMP345ProjectCuisine

---

## Background / Problem

* Task: predict 1 of 20 cuisines from an unordered ingredient list (Kaggle *What's Cooking*, 39,774 recipes).
* Question: is a **frozen foundation-model embedding** (`gemini-embedding-001`, 768-d, via API) a better input than classical **TF-IDF** for the *same* linear softmax probe? Are they complementary?
* Ingredient lists are short and lexical: one rare ingredient (garam masala, fish sauce) can decide the label.

Notes: this is a "how does a foundation model behave, and why" project, not a leaderboard project.

---

## Hypothesis

* Preregistered: the frozen embedding will **not** beat TF-IDF by >= 0.02 macro-F1 at 100% training.
* Secondary: do embeddings help with few labels? Does fusion (probability / feature) help?
* Post-hoc (instructor's question): **why** does the embedding underperform? Four candidate causes: probe conditioning, 768-d bottleneck, non-linearity, rare-ingredient blur.

---

## Data / Methods

* Normalise -> sort -> newline-join ingredients; identical lists grouped so they never cross splits.
* 3 group-aware outer folds x 8 nested training sizes (2-100%); validation slice for all tuning.
* Same PyTorch linear softmax probe on TF-IDF or cached Gemini vectors; probability fusion (OOF stacking) and feature fusion (concatenation).
* Primary test: paired group bootstrap (2,000 replicates) of macro-F1 difference.
* Diagnostics E1-E5 reuse the same splits and cached embeddings (no new API calls).

Figure: workflow diagram (Figure 1 of the report) or keep text only.

---

## Results 1 - preregistered study

| Method | Macro-F1 @100% | vs TF-IDF [95% CI] |
| --- | --- | --- |
| TF-IDF | 0.705 | - |
| Gemini | 0.646 | -0.059 [-0.065, -0.052] |
| Probability fusion | 0.720 | +0.015 |
| Feature fusion | **0.725** | +0.021 |

Hypothesis supported. But: probability fusion scores 0.085 at 2% (below both inputs) - a red flag.

Figure: `learning_curves_original_vs_corrected.png` (left panel) or the table only.

---

## Results 2 - why does Gemini lose?

* E2 geometry: **81%** of every Gemini vector's energy is one shared direction; random recipes have cosine 0.81; each dimension varies by ~0.009.
* E1: preregistered probe always picked the largest LR, smallest weight decay, and hit the 60-epoch cap -> **under-fit**.
* Same linear model, converged (L-BFGS) + standardised: Gemini **0.646 -> 0.711** (TF-IDF 0.705 -> 0.705). At 2%: Gemini 0.496 vs TF-IDF 0.421.

Figure: `why_conditioning.png`

Notes: "the gap was about how we read the embedding out, not what it contains".

---

## Results 3 - what is and is not the cause

* E3: not a 768-d bottleneck - TF-IDF compressed to 768 dims scores 0.684 < Gemini 0.711.
* E4: not non-linearity - kNN 0.674 vs 0.644, MLP 0.718 vs 0.707 (Gemini vs TF-IDF).
* E5: real weakness - presence of rare signature ingredients is recovered far worse from the dense vector (AP 0.31 vs 0.62); small at the class level.

Figures: `why_dims.png`, `why_ingredients.png`

---

## Results 4 - corrected study

* Converged probes for all four methods: Gemini beats TF-IDF at every training size (+0.077 at 2%, +0.006 [+0.000, +0.011] at 100%).
* Probability fusion fixed (stacker had only 60 Adam steps) -> best method, **0.728** (+0.022 over TF-IDF).
* Hypothesis still supported - Gemini is not worse, only marginally better.

Figure: `learning_curves_original_vs_corrected.png`

---

## Failure analysis

* 15% of recipes wrong for all methods: French<->Italian, Cajun<->Southern US, Vietnamese->Thai - labels the ingredients cannot determine.
* Pre-correction small-class losses (Brazilian -0.22, Irish -0.12) were an under-fitting artefact; after correction most classes are within +-0.02.

Figure: `per_class_gap.png`

---

## Conclusions / Takeaways

* A frozen LLM embedding need not beat TF-IDF - and here it initially looked much worse only because of how it was probed.
* Probing API embeddings: standardise / centre, fit to convergence, check hyperparameters are not on the grid edge.
* Embeddings win with few labels; TF-IDF reads rare tokens better; fusing both is best.

---

## Demo / Links

* `python results.py` - all core tables (about 1 s, no API key).
* `python predict.py --random 3` - live inference on held-out recipes.
* `python app/app.py` - Gradio web app; Hugging Face model card: (add URL after upload).
