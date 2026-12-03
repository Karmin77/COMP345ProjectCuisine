"""Visualise the two representations and the overlap between cuisines (no Gemini calls).

    python scripts/visualize_overlap.py

* ``umap_cuisines``   - UMAP maps of TF-IDF and standardised Gemini vectors for a
  stratified sample of recipes, eight cuisines highlighted.
* ``cuisine_overlap`` - row-normalised confusion matrix (off-diagonal) of the best
  corrected method, pooled over the three outer test folds, cuisines ordered by
  hierarchical clustering so that groups of overlapping cuisines form blocks.

Also writes artifacts/why/summary/overlap.json with the neighbourhood-purity numbers
quoted in the report.  Needs ``umap-learn``.
"""

from __future__ import annotations

import json

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import umap

from why_common import OUT, load_context
from summarize_why import INK, MUTED, plt, save

SAMPLE = 12_000
SEED = 345
K = 15
METHOD = "probability_fusion"  # best corrected method at 100% (0.728)
HIGHLIGHT = {  # fixed entity -> colour; others drawn in grey
    "italian": "#2a78d6", "french": "#8a5cd0", "greek": "#1baf7a", "southern_us": "#eda100",
    "mexican": "#d0352b", "indian": "#eb6834", "chinese": "#0b0b0b", "thai": "#e86fb0",
}
PRETTY = {"southern_us": "Southern US", "cajun_creole": "Cajun/Creole"}


def pretty(name: str) -> str:
    return PRETTY.get(name, name.replace("_", " ").title())


def stratified_sample(labels: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    picks = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        take = max(60, int(round(n * len(idx) / len(labels))))
        picks.append(rng.choice(idx, size=min(take, len(idx)), replace=False))
    return np.sort(np.concatenate(picks))


def purity(x: np.ndarray, y: np.ndarray) -> float:
    """Mean share of each recipe's K nearest neighbours (cosine) with the same cuisine."""

    nn = NearestNeighbors(n_neighbors=K + 1, metric="cosine").fit(x)
    _, ind = nn.kneighbors(x)
    return float((y[ind[:, 1:]] == y[:, None]).mean())


def umap_figure(ctx, summary: dict) -> None:
    from comp345.tfidf import make_vectorizer

    y_all = ctx.dataset.labels
    names = ctx.dataset.label_space.classes
    rng = np.random.default_rng(SEED)
    idx = stratified_sample(y_all, SAMPLE, rng)
    y = y_all[idx]

    texts = ctx.dataset.texts
    tfidf = make_vectorizer("word_unigram").fit_transform([texts[int(i)] for i in idx])
    tf_red = TruncatedSVD(n_components=100, random_state=SEED).fit_transform(tfidf)
    emb = ctx.embeddings[idx]
    emb = (emb - emb.mean(0)) / (emb.std(0) + 1e-8)
    em_red = PCA(n_components=100, random_state=SEED).fit_transform(emb)

    summary["sample"] = int(len(idx))
    summary["knn_purity"] = {"k": K, "tfidf": purity(tfidf.toarray(), y), "gemini_standardised": purity(emb, y),
                             "chance": float(np.sum((np.bincount(y) / len(y)) ** 2))}

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.35))
    for ax, red, title in ((axes[0], tf_red, "(a) TF-IDF"), (axes[1], em_red, "(b) Gemini, standardised")):
        xy = umap.UMAP(n_neighbors=30, min_dist=0.25, metric="cosine", random_state=SEED).fit_transform(red)
        hi = np.isin(y, [names.index(c) for c in HIGHLIGHT])
        ax.scatter(xy[~hi, 0], xy[~hi, 1], s=1.2, color="#c9c8c3", alpha=0.5, linewidths=0, rasterized=True)
        for cuisine, col in HIGHLIGHT.items():
            m = y == names.index(cuisine)
            ax.scatter(xy[m, 0], xy[m, 1], s=1.6, color=col, alpha=0.55, linewidths=0, rasterized=True)
            cx, cy = np.median(xy[m], axis=0)
            ax.annotate(pretty(cuisine), (cx, cy), xytext=(0, -9 if cuisine == "greek" else 0),
                        textcoords="offset points", fontsize=7.5, color=INK, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=col, lw=0.8, alpha=0.85))
        ax.set_title(title, color=INK, fontsize=9.5, loc="left")
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_color("#d9d8d3")
    fig.tight_layout(w_pad=0.8)
    save(fig, "umap_cuisines")


def overlap_figure(ctx, summary: dict) -> None:
    names = ctx.dataset.label_space.classes
    n = len(names)
    cm = np.zeros((n, n))
    for fold in range(3):
        d = np.load(OUT / f"corrected_preds_fold{fold}.npz")
        np.add.at(cm, (d["truth"], d[f"pred__p100_{METHOD}"]), 1)
    rate = cm / cm.sum(1, keepdims=True)
    off = rate.copy()
    np.fill_diagonal(off, 0)

    sym = (off + off.T) / 2
    dist = 1 - sym / sym.max()
    np.fill_diagonal(dist, 0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="average"))

    m = off[np.ix_(order, order)] * 100
    fig, ax = plt.subplots(figsize=(4.9, 4.4))
    ax.grid(False)
    im = ax.imshow(m, cmap="Oranges", vmin=0, vmax=max(20, np.ceil(m.max())))
    labels = [pretty(names[i]) for i in order]
    ax.set_xticks(range(n), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n), labels, fontsize=7)
    for i in range(n):
        for j in range(n):
            if m[i, j] >= 5:
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=5.8,
                        color="white" if m[i, j] >= 12 else INK)
            if i == j:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#f1f0ec", ec="none"))
    ax.set_xlabel("Predicted cuisine", fontsize=8, color=INK)
    ax.set_ylabel("True cuisine", fontsize=8, color=INK)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("% of the true cuisine's recipes", fontsize=7, color=MUTED)
    cb.ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    save(fig, "cuisine_overlap")

    pairs = sorted(((off[i, j], names[i], names[j]) for i in range(n) for j in range(n) if i != j), reverse=True)
    summary["overlap_method"] = METHOD
    summary["accuracy"] = float(np.trace(cm) / cm.sum())
    summary["top_pairs_pct"] = [[a, b, round(100 * v, 1)] for v, a, b in pairs[:10]]
    summary["order"] = [names[i] for i in order]


def main() -> None:
    ctx = load_context()
    summary: dict = {}
    overlap_figure(ctx, summary)
    umap_figure(ctx, summary)
    path = OUT / "summary" / "overlap.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
