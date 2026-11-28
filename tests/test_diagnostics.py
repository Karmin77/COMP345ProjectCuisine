"""Checks for the post-hoc diagnostics and the portable inference bundle."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from comp345.diagnostics import LBFGSProbe, Standardizer, tune_lbfgs
from comp345.inference import CuisineModel, serialise
from comp345.tfidf import make_vectorizer


def test_blockwise_fusion_probe_matches_concatenated_features():
    rng = np.random.default_rng(0)
    a = sparse.random(200, 30, density=0.2, format="csr", dtype=np.float32, random_state=1)
    d = rng.normal(size=(200, 6)).astype(np.float32)
    y = rng.integers(0, 3, 200)
    blocks = LBFGSProbe(3, 1e-3).fit((a, d), y)
    dense = LBFGSProbe(3, 1e-3).fit(np.hstack([a.toarray(), d]), y)
    assert np.allclose(blocks.weights, dense.weights, atol=1e-3)
    assert np.array_equal(blocks.predict((a, d)), dense.predict(np.hstack([a.toarray(), d])))


def test_lbfgs_probe_separates_linearly_separable_classes():
    rng = np.random.default_rng(2)
    x = np.vstack([rng.normal(-2, 0.5, (50, 2)), rng.normal(2, 0.5, (50, 2))]).astype(np.float32)
    y = np.repeat([0, 1], 50)
    tuned = tune_lbfgs(x, y, x, y, n_classes=2, grid=(1e-4,))
    assert (tuned.probe.predict(x) == y).mean() == 1.0


def test_standardizer_uses_training_statistics_only():
    train = np.array([[0.0, 10.0], [2.0, 10.0]], dtype=np.float32)
    scaler = Standardizer().fit(train)
    out = scaler.transform(np.array([[1.0, 10.0]], dtype=np.float32))
    assert np.allclose(out, 0.0, atol=1e-4)


def test_numpy_tfidf_matches_scikit_learn():
    docs = [serialise(["Fish Sauce", "lime juice", "garlic"]), serialise(["garlic", "olive oil", "basil"]),
            serialise(["soy sauce", "garlic", "ginger"])]
    vec = make_vectorizer("word_unigram")
    reference = vec.fit_transform(docs).toarray()
    terms = vec.get_feature_names_out()
    model = CuisineModel(labels=["a", "b"], vocabulary={str(t): i for i, t in enumerate(terms)},
                         idf=vec.idf_.astype(np.float32), emb_mean=np.zeros(4, np.float32),
                         emb_std=np.ones(4, np.float32), alpha=1.0,
                         weights={m: (np.zeros((len(terms), 2), np.float32), np.zeros(2, np.float32))
                                  for m in ("tfidf", "embedding", "feature_fusion")}, meta={})
    assert np.allclose(model.tfidf(docs), reference, atol=1e-6)
