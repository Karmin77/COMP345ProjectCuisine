---
license: mit
language: en
library_name: numpy
pipeline_tag: text-classification
tags:
  - cuisine-classification
  - linear-probe
  - tf-idf
  - gemini-embedding
  - comp345
metrics:
  - f1
  - accuracy
model-index:
  - name: comp345-cuisine-linear-probes
    results:
      - task: {type: text-classification, name: Cuisine classification from ingredient lists}
        dataset: {type: whats-cooking, name: "Kaggle What's Cooking (labelled train.json), outer fold 0 test split"}
        metrics:
          - {type: f1, name: macro-F1 (TF-IDF), value: 0.698}
          - {type: f1, name: macro-F1 (Gemini embedding), value: 0.7065}
          - {type: f1, name: macro-F1 (feature fusion), value: 0.720}
---

# Cuisine linear probes: TF-IDF vs frozen Gemini embeddings

Three multinomial logistic-regression ("linear probe") models that predict one
of **20 cuisines** from a recipe's ingredient list. They come from the COMP 345
(Rice University, Fall 2026) term project *Frozen LLM Embeddings Need Not Beat
TF-IDF for Cuisine Classification from Ingredient Lists* by Ruoyu Gu.

| Model | Input | Held-out macro-F1 | Accuracy |
| --- | --- | ---: | ---: |
| `tfidf` | word-unigram TF-IDF (~3k features) | 0.698 | 0.779 |
| `embedding` | `gemini-embedding-001`, 768-d, `task_type=CLASSIFICATION`, standardised | 0.707 | 0.789 |
| `feature_fusion` | `[TF-IDF | alpha * standardised Gemini / sqrt(768)]` | **0.720** | **0.796** |

Scores are on outer fold 0's 13,270 test recipes, which were never used for
training or model selection. Over all three folds the converged probes score
TF-IDF 0.705 and Gemini 0.711 macro-F1 (see the report).

## Files

* `cuisine_linear_probes.npz` - every parameter as a plain NumPy array (no
  pickles): TF-IDF vocabulary and IDF, embedding mean/SD, and `W_*`, `b_*` for
  the three models, plus a JSON `meta` record (labels, L2, alpha, scores).
* `inference.py` - a dependency-light loader (`CuisineModel`) and the TF-IDF
  transform, reimplemented to match scikit-learn exactly.

```python
from inference import CuisineModel, serialise
model = CuisineModel.load("cuisine_linear_probes.npz")
text = serialise(["fish sauce", "lime juice", "rice vinegar", "sugar", "garlic"])
probs = model.predict_proba([text])                  # TF-IDF only, offline
print(model.top_k(probs["tfidf"][0], 3))
# With a Gemini embedding of `text` (same model/config) you also get the
# "embedding" and "feature_fusion" predictions:
# probs = model.predict_proba([text], embedding_768d)
```

## Training

* **Data:** the labelled `train.json` of Kaggle *What's Cooking* (39,774
  recipes, 20 cuisines). Ingredients are lowercased, whitespace-normalised,
  sorted, and newline-joined; identical lists are grouped so they never cross a
  split. These models use outer fold 0: 22,703 training recipes, 3,801
  validation recipes (used only to choose L2 strength and alpha), 13,270 test
  recipes.
* **Model:** `softmax(W z + b)` trained with cross-entropy + L2 by full-batch
  L-BFGS to convergence (PyTorch). The Gemini block is z-scored with training
  statistics; this matters because raw Gemini coordinates are tiny
  (per-dimension SD ~0.009; 81% of the energy is a shared mean direction), and
  an under-trained probe on raw vectors scores only ~0.65 macro-F1.

## Intended use and limitations

Research and teaching: comparing a frozen foundation-model representation with
a lexical baseline. Not a production recipe tagger. Labels come from a single
Kaggle source and reflect its notion of "cuisine" (for example, the Southern US
and Cajun Creole or French and Italian boundaries are fuzzy); 30 recipes have
conflicting labels. Predictions for the Gemini-based models require calling the
Gemini API with `gemini-embedding-001`, `task_type=CLASSIFICATION`, 768
dimensions; other embedding settings are out of distribution. The weaker
Gemini read-out of rare, signature ingredients means rare-cuisine recipes that
hinge on one unusual ingredient are better served by TF-IDF or fusion.

## Citation

Ruoyu Gu. *Frozen LLM Embeddings Need Not Beat TF-IDF for Cuisine
Classification from Ingredient Lists.* COMP 345 term project, Rice University, 2026.
Code: https://github.com/Karmin77/COMP345ProjectCuisine
Web demo: https://huggingface.co/spaces/Karmin77/whats-cooking-cuisine
