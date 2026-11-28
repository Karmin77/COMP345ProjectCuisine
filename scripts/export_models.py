"""Train the deployable models on the outer-fold-0 training pool and save a bundle.

    python scripts/export_models.py            # writes models/cuisine_linear_probes.npz

The models are the converged ("corrected") linear softmax probes of the final
report.  Outer fold 0's test recipes were never used for fitting or selection,
so ``predict.py --recipe-id`` on those recipes is a genuine held-out prediction.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from why_common import PROJECT, load_context

from comp345.diagnostics import Standardizer, tune_lbfgs
from comp345.inference import CuisineModel
from comp345.metrics import classification_metrics
from comp345.tfidf import fit_transform_pair

OUT = PROJECT / "models"


def main() -> None:
    torch.set_num_threads(6)
    ctx = load_context()
    y = ctx.dataset.labels
    emb = ctx.embeddings
    outer = ctx.plan.folds[0]
    train, val, test = ctx.subsets(0)[100], outer.validation, outer.test
    vectorizer, tr_x, (va_x, te_x) = fit_transform_pair(ctx.texts(train), ctx.texts(val), ctx.texts(test),
                                                        option="word_unigram")
    scaler = Standardizer().fit(emb[train])
    e_tr, e_va, e_te = (scaler.transform(emb[i]) for i in (train, val, test))
    n = 20
    tf = tune_lbfgs(tr_x, y[train], va_x, y[val], n_classes=n)
    em = tune_lbfgs(e_tr, y[train], e_va, y[val], n_classes=n)

    def fuse(a, b, alpha):
        return a, (b * np.float32(alpha / math.sqrt(b.shape[1]))).astype(np.float32)

    best = None
    for alpha in (0.25, 1.0, 4.0):
        ff = tune_lbfgs(fuse(tr_x, e_tr, alpha), y[train], fuse(va_x, e_va, alpha), y[val], n_classes=n,
                        grid=(1e-6, 1e-5, 1e-4))
        if best is None or ff.validation_macro_f1 > best[1].validation_macro_f1:
            best = (alpha, ff)
    alpha, ff = best

    scores = {}
    for name, probe, x in (("tfidf", tf.probe, te_x), ("embedding", em.probe, e_te),
                           ("feature_fusion", ff.probe, fuse(te_x, e_te, alpha))):
        m = classification_metrics(y[test], probe.predict(x), n)
        scores[name] = {"macro_f1": round(m["macro_f1"], 4), "accuracy": round(m["accuracy"], 4)}
    print(json.dumps(scores, indent=2))

    terms = vectorizer.get_feature_names_out()
    meta = {
        "labels": list(ctx.dataset.label_space.classes),
        "alpha": alpha,
        "l2": {"tfidf": tf.l2, "embedding": em.l2, "feature_fusion": ff.l2},
        "trained_on": "outer fold 0 training pool (22,703 recipes); validation slice used for L2/alpha only",
        "fold0_test_scores": scores,
        "fold0_test_recipe_ids": [int(ctx.dataset.recipe_ids[i]) for i in test],
        "embedding": {"model": "gemini-embedding-001", "task_type": "CLASSIFICATION", "dims": 768},
        "tfidf_analyzer": "word_unigram",
    }
    model = CuisineModel(
        labels=meta["labels"], vocabulary={str(t): i for i, t in enumerate(terms)},
        idf=vectorizer.idf_.astype(np.float32), emb_mean=scaler.mean.ravel().astype(np.float32),
        emb_std=scaler.std.ravel().astype(np.float32), alpha=alpha,
        weights={"tfidf": (tf.probe.weights, tf.probe.bias), "embedding": (em.probe.weights, em.probe.bias),
                 "feature_fusion": (ff.probe.weights, ff.probe.bias)},
        meta=meta)
    OUT.mkdir(exist_ok=True)
    path = OUT / "cuisine_linear_probes.npz"
    model.save(path)

    # Round-trip check: the NumPy-only bundle must reproduce the training-time predictions.
    loaded = CuisineModel.load(path)
    texts = ctx.texts(test[:500])
    probs = loaded.predict_proba(texts, emb[test[:500]])
    assert np.array_equal(probs["tfidf"].argmax(1), tf.probe.predict(te_x[:500]))
    assert np.array_equal(probs["embedding"].argmax(1), em.probe.predict(e_te[:500]))
    assert np.array_equal(probs["feature_fusion"].argmax(1), ff.probe.predict(fuse(te_x[:500], e_te[:500], alpha)))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB); round-trip check passed")

    # Small cache of fold-0 test embeddings so the demo can run on held-out recipes offline.
    demo_idx = test
    np.savez_compressed(OUT / "fold0_test_embeddings.npz", recipe_ids=ctx.dataset.recipe_ids[demo_idx],
                        vectors=emb[demo_idx].astype(np.float16))
    print("wrote", OUT / "fold0_test_embeddings.npz")


if __name__ == "__main__":
    main()
