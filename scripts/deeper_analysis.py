"""Deeper post-hoc analyses (no training of classifiers, no API calls).

    python scripts/deeper_analysis.py oov    # A1: does Gemini win on recipes with unseen ingredients?
    python scripts/deeper_analysis.py axes   # A2: what do Gemini's main axes and clusters encode?

A1 reads the saved test predictions of the corrected study
(artifacts/why/corrected_preds_fold*.npz) and the frozen splits; A2 reads the
embedding cache.  Outputs go to artifacts/deeper/.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from why_common import OUT as WHY, PROJECT, Context, load_context

DEEP = PROJECT / "artifacts" / "deeper"
TOKEN = re.compile(r"(?u)\b\w\w+\b")
METHODS = ("tfidf", "embedding", "probability_fusion", "feature_fusion")


def write(name: str, rows: list[dict]) -> None:
    DEEP.mkdir(parents=True, exist_ok=True)
    with (DEEP / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", DEEP / name, f"({len(rows)} rows)")


# ------------------------------------------------------------------ A1
BINS = [(0.0, 0.0, "0 (all seen)"), (1e-9, 0.25, "(0, 25%]"), (0.25 + 1e-9, 0.5, "(25%, 50%]"), (0.5 + 1e-9, 1.0, "> 50%")]


def oov(ctx: Context) -> None:
    recipes = ctx.dataset.recipes
    y = ctx.dataset.labels
    per_recipe: list[dict] = []
    for fold in range(3):
        d = np.load(WHY / f"corrected_preds_fold{fold}.npz")
        outer = ctx.plan.folds[fold]
        test = outer.test
        assert np.array_equal(d["truth"], y[test]), "prediction order must match the outer test fold"
        subsets = ctx.subsets(fold)
        test_ings = [recipes[int(i)].normalized_ingredients for i in test]
        test_toks = [{t for ing in ings for t in TOKEN.findall(ing)} for ings in test_ings]
        for p in ctx.plan.proportions:
            seen_ing: dict[str, int] = {}
            seen_tok: set[str] = set()
            for i in subsets[p]:
                for ing in recipes[int(i)].normalized_ingredients:
                    seen_ing[ing] = seen_ing.get(ing, 0) + 1
                    seen_tok.update(TOKEN.findall(ing))
            preds = {m: d[f"pred__p{p}_{m}"] for m in METHODS}
            for r, (ings, toks) in enumerate(zip(test_ings, test_toks)):
                per_recipe.append(dict(
                    fold=fold, proportion=p,
                    unseen_ingredient_share=sum(ing not in seen_ing for ing in ings) / len(ings),
                    unseen_token_share=(sum(t not in seen_tok for t in toks) / len(toks)) if toks else 0.0,
                    # Rarity of the recipe's rarest ingredient in this training subset (0 = unseen).
                    min_train_count=min(seen_ing.get(ing, 0) for ing in ings),
                    n_ingredients=len(ings),
                    **{f"correct_{m}": int(preds[m][r] == d["truth"][r]) for m in METHODS},
                ))
    # Exposure: how many test recipes contain an unseen ingredient at each training size?
    exposure = []
    for p in ctx.plan.proportions:
        rows = [r for r in per_recipe if r["proportion"] == p]
        share = np.array([r["unseen_ingredient_share"] for r in rows])
        tok = np.array([r["unseen_token_share"] for r in rows])
        exposure.append(dict(proportion=p,
                             recipes_with_unseen_ingredient=round(float((share > 0).mean()), 4),
                             mean_unseen_ingredient_share=round(float(share.mean()), 4),
                             recipes_with_unseen_token=round(float((tok > 0).mean()), 4),
                             mean_unseen_token_share=round(float(tok.mean()), 4)))
    write("oov_exposure.csv", exposure)

    # Accuracy by unseen-ingredient bucket (pooled over the three disjoint test folds).
    by_bin = []
    for p in ctx.plan.proportions:
        rows = [r for r in per_recipe if r["proportion"] == p]
        share = np.array([r["unseen_ingredient_share"] for r in rows])
        for lo, hi, label in BINS:
            m = (share >= lo) & (share <= hi)
            if m.sum() == 0:
                continue
            acc = {k: float(np.mean([rows[i][f"correct_{k}"] for i in np.flatnonzero(m)])) for k in METHODS}
            by_bin.append(dict(proportion=p, unseen_bin=label, recipes=int(m.sum()),
                               **{f"acc_{k}": round(v, 4) for k, v in acc.items()},
                               gemini_minus_tfidf=round(acc["embedding"] - acc["tfidf"], 4)))
    write("oov_accuracy_by_bin.csv", by_bin)

    # Generalisation of "unseen": bucket by how often the recipe's rarest ingredient was seen in training.
    rarity = []
    rbins = [(0, 0, "0 (unseen)"), (1, 4, "1-4"), (5, 19, "5-19"), (20, 99, "20-99"), (100, 10**9, ">= 100")]
    for p in ctx.plan.proportions:
        rows = [r for r in per_recipe if r["proportion"] == p]
        mc = np.array([r["min_train_count"] for r in rows])
        for lo, hi, label in rbins:
            m = (mc >= lo) & (mc <= hi)
            if m.sum() < 30:
                continue
            idx = np.flatnonzero(m)
            acc = {k: float(np.mean([rows[i][f"correct_{k}"] for i in idx])) for k in ("tfidf", "embedding")}
            rarity.append(dict(proportion=p, rarest_ingredient_train_count=label, recipes=int(m.sum()),
                               acc_tfidf=round(acc["tfidf"], 4), acc_embedding=round(acc["embedding"], 4),
                               gemini_minus_tfidf=round(acc["embedding"] - acc["tfidf"], 4)))
    write("rarity_accuracy.csv", rarity)

    # Decomposition: how much of Gemini's accuracy lead comes from recipes with unseen ingredients?
    decomp = []
    rng = np.random.default_rng(345)
    for p in ctx.plan.proportions:
        rows = [r for r in per_recipe if r["proportion"] == p]
        n = len(rows)
        diff = np.array([r["correct_embedding"] - r["correct_tfidf"] for r in rows], dtype=float)
        has = np.array([r["unseen_ingredient_share"] > 0 for r in rows])
        total = diff.sum() / n
        from_unseen = diff[has].sum() / n
        # Bootstrap the within-group accuracy gaps (recipes resampled within each group).
        def boot(x: np.ndarray) -> tuple[float, float]:
            if len(x) == 0:
                return float("nan"), float("nan")
            b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(1000)]
            return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
        lo_s, hi_s = boot(diff[~has])
        lo_u, hi_u = boot(diff[has])
        decomp.append(dict(
            proportion=p, recipes=n, share_with_unseen=round(float(has.mean()), 4),
            accuracy_gap_total=round(float(total), 4),
            accuracy_gap_all_seen=round(float(diff[~has].mean()), 4), ci_all_seen=f"[{lo_s:+.4f}, {hi_s:+.4f}]",
            accuracy_gap_with_unseen=round(float(diff[has].mean()), 4) if has.any() else "",
            ci_with_unseen=f"[{lo_u:+.4f}, {hi_u:+.4f}]" if has.any() else "",
            share_of_lead_from_unseen=round(float(from_unseen / total), 3) if total != 0 else ""))
    write("oov_decomposition.csv", decomp)


# ------------------------------------------------------------------ A2
def eta_squared(values: np.ndarray, labels: np.ndarray, n_classes: int) -> float:
    """Share of a variable's variance explained by a categorical label."""

    total = ((values - values.mean()) ** 2).sum()
    between = 0.0
    for c in range(n_classes):
        m = labels == c
        if m.any():
            between += m.sum() * (values[m].mean() - values.mean()) ** 2
    return float(between / total)


def ingredient_matrix(ctx: Context, min_count: int = 50):
    recipes = ctx.dataset.recipes
    counts: dict[str, int] = {}
    for r in recipes:
        for ing in r.normalized_ingredients:
            counts[ing] = counts.get(ing, 0) + 1
    vocab = sorted(i for i, c in counts.items() if c >= min_count)
    col = {v: k for k, v in enumerate(vocab)}
    from scipy import sparse

    rows, cols = [], []
    for i, r in enumerate(recipes):
        for ing in r.normalized_ingredients:
            if ing in col:
                rows.append(i)
                cols.append(col[ing])
    x = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(recipes), len(vocab)))
    return vocab, x


def axes(ctx: Context) -> None:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.metrics import normalized_mutual_info_score

    from comp345.tfidf import make_vectorizer

    emb = ctx.embeddings.astype(np.float64)
    y = ctx.dataset.labels
    classes = list(ctx.dataset.label_space.classes)
    n_classes = len(classes)
    centred = emb - emb.mean(axis=0)
    # Principal axes of the centred embedding.
    u, s, vt = np.linalg.svd(centred, full_matrices=False)
    scores = u[:, :10] * s[:10]
    var_share = (s**2) / (s**2).sum()
    vocab, presence = ingredient_matrix(ctx)
    pres = presence.toarray()
    freq = pres.sum(axis=0)
    pcs = []
    for k in range(10):
        z = scores[:, k]
        # Correlation of every common ingredient's presence with the axis.
        zc = (z - z.mean()) / z.std()
        pc_ = (pres - pres.mean(axis=0)) / (pres.std(axis=0) + 1e-12)
        corr = (pc_ * zc[:, None]).mean(axis=0)
        top_pos = [vocab[i] for i in np.argsort(-corr)[:6]]
        top_neg = [vocab[i] for i in np.argsort(corr)[:6]]
        class_means = [float(z[y == c].mean()) for c in range(n_classes)]
        order = np.argsort(class_means)
        pcs.append(dict(axis=k + 1, variance_share=round(float(var_share[k]), 4),
                        cuisine_eta2=round(eta_squared(z, y, n_classes), 4),
                        max_ingredient_corr=round(float(np.abs(corr).max()), 3),
                        positive_end_ingredients="; ".join(top_pos),
                        negative_end_ingredients="; ".join(top_neg),
                        lowest_cuisines="; ".join(classes[i] for i in order[:3]),
                        highest_cuisines="; ".join(classes[i] for i in order[-3:])))
    write("gemini_principal_axes.csv", pcs)

    # How much of each representation's variance is "about cuisine"? (between-class / total trace)
    def between_share(x: np.ndarray) -> float:
        mu = x.mean(axis=0)
        total = ((x - mu) ** 2).sum()
        between = sum((y == c).sum() * ((x[y == c].mean(axis=0) - mu) ** 2).sum() for c in range(n_classes))
        return float(between / total)

    tfidf = make_vectorizer("word_unigram").fit_transform(ctx.dataset.texts)
    tf_svd = TruncatedSVD(n_components=768, random_state=345).fit_transform(tfidf)
    std = centred / centred.std(axis=0)
    shares = {
        "gemini_centred": between_share(centred),
        "gemini_standardised": between_share(std),
        "tfidf_svd768": between_share(tf_svd),
    }

    # Unsupervised structure: k-means clusters and their agreement with cuisine.
    km_rows = []
    cluster_rows = []
    for name, x in (("gemini_standardised", std), ("tfidf_svd768", tf_svd)):
        unit = x / np.linalg.norm(x, axis=1, keepdims=True)
        km = KMeans(n_clusters=20, n_init=4, random_state=345).fit(unit)
        nmi = normalized_mutual_info_score(y, km.labels_)
        purity = sum(np.bincount(y[km.labels_ == c], minlength=n_classes).max() for c in range(20)) / len(y)
        km_rows.append(dict(representation=name, clusters=20, nmi_with_cuisine=round(float(nmi), 4),
                            cuisine_purity=round(float(purity), 4)))
        if name == "gemini_standardised":
            # Accuracy of the corrected probes per cluster (every recipe is tested once across the 3 folds).
            correct = {m: np.zeros(len(y), dtype=bool) for m in ("tfidf", "embedding")}
            for fold in range(3):
                d = np.load(WHY / f"corrected_preds_fold{fold}.npz")
                test = ctx.plan.folds[fold].test
                for m in correct:
                    correct[m][test] = d[f"pred__p100_{m}"] == d["truth"]
            base = pres.mean(axis=0)
            for c in range(20):
                m = km.labels_ == c
                lift = (pres[m].mean(axis=0) + 1e-3) / (base + 1e-3)
                lift[freq < 100] = 0
                top_ing = [vocab[i] for i in np.argsort(-lift)[:6]]
                cnt = np.bincount(y[m], minlength=n_classes)
                top_c = np.argsort(-cnt)[:3]
                cluster_rows.append(dict(
                    cluster=c, recipes=int(m.sum()),
                    top_cuisines="; ".join(f"{classes[i]} {cnt[i] / m.sum():.0%}" for i in top_c),
                    cuisines_over_5pct=int((cnt / m.sum() >= 0.05).sum()),
                    majority_share=round(float(cnt.max() / m.sum()), 4),
                    acc_tfidf=round(float(correct["tfidf"][m].mean()), 4),
                    acc_gemini=round(float(correct["embedding"][m].mean()), 4),
                    distinctive_ingredients="; ".join(top_ing)))
    write("cluster_agreement.csv", km_rows)
    write("gemini_clusters.csv", sorted(cluster_rows, key=lambda r: -r["recipes"]))
    from scipy.stats import spearmanr

    maj = [r["majority_share"] for r in cluster_rows]
    rho_t = spearmanr(maj, [r["acc_tfidf"] for r in cluster_rows])
    rho_g = spearmanr(maj, [r["acc_gemini"] for r in cluster_rows])
    mixed = [r for r in cluster_rows if r["cuisines_over_5pct"] >= 5]
    pure = [r for r in cluster_rows if r["cuisines_over_5pct"] <= 2]
    wavg = lambda rows, k: sum(r[k] * r["recipes"] for r in rows) / sum(r["recipes"] for r in rows)  # noqa: E731
    shares["cluster_accuracy"] = {
        "spearman_majority_share_vs_acc_tfidf": [round(float(rho_t.statistic), 3), round(float(rho_t.pvalue), 4)],
        "spearman_majority_share_vs_acc_gemini": [round(float(rho_g.statistic), 3), round(float(rho_g.pvalue), 4)],
        "mixed_clusters(>=5 cuisines over 5%)": {"clusters": len(mixed), "recipes": sum(r["recipes"] for r in mixed),
                                                  "acc_tfidf": round(wavg(mixed, "acc_tfidf"), 4),
                                                  "acc_gemini": round(wavg(mixed, "acc_gemini"), 4)},
        "pure_clusters(<=2 cuisines over 5%)": {"clusters": len(pure), "recipes": sum(r["recipes"] for r in pure),
                                                 "acc_tfidf": round(wavg(pure, "acc_tfidf"), 4),
                                                 "acc_gemini": round(wavg(pure, "acc_gemini"), 4)},
    }
    pc = list(csv.DictReader((DEEP / "gemini_principal_axes.csv").open(encoding="utf-8")))
    vs = np.array([float(r["variance_share"]) for r in pc])
    eta = np.array([float(r["cuisine_eta2"]) for r in pc])
    shares["top10_axes"] = {"variance_share": round(float(vs.sum()), 4),
                            "variance_weighted_cuisine_eta2": round(float((vs * eta).sum() / vs.sum()), 4),
                            "axes_with_cuisine_eta2_below_0.15": int((eta < 0.15).sum())}
    (DEEP / "variance_about_cuisine.json").write_text(json.dumps(shares, indent=2), encoding="utf-8")
    print(json.dumps(shares, indent=2))


# ------------------------------------------------------------------ figures
CLUSTER_NAMES = {  # short human labels for the clusters discussed in the report
    "ice; ice cubes; tequila": "drinks", "active dry yeast; bread flour": "yeast breads",
    "sweetened condensed milk; vanilla beans": "desserts", "baking soda; baking powder; cake flour": "cakes & baking",
    "enchilada sauce; refried beans": "Mexican", "fettucine; bow-tie pasta": "pasta",
    "curry leaves; coriander powder": "Indian", "catfish fillets; fresh tarragon": "seafood",
}


def figures(ctx: Context | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from summarize_why import COLOR, FIGURES, INK, MUTED, save  # shared style and palette

    # (a) Gemini - TF-IDF accuracy gap by rarity of the recipe's rarest ingredient.
    rar = list(csv.DictReader((DEEP / "rarity_accuracy.csv").open(encoding="utf-8")))
    order = ["0 (unseen)", "1-4", "5-19", "20-99", ">= 100"]
    shades = {"10": "#f3a27f", "20": "#eb6834", "100": "#9c3d14"}  # one hue, light -> dark = more data
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.6))
    ax = axs[0]
    for p, col in shades.items():
        pts = [(order.index(r["rarest_ingredient_train_count"]), float(r["gemini_minus_tfidf"]) * 100)
               for r in rar if r["proportion"] == p and int(r["recipes"]) >= 200]
        pts.sort()
        ax.plot([a for a, _ in pts], [b for _, b in pts], color=col, marker="o", label=f"{p}% training",
                markeredgecolor="white", markeredgewidth=0.8)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["unseen", "1-4", "5-19", "20-99", "100+"])
    ax.set_xlabel("Training count of the recipe's rarest ingredient")
    ax.set_ylabel("Accuracy gap, Gemini - TF-IDF (pts)")
    ax.set_title("(a) Gemini helps where evidence is scarce", color=INK, fontsize=9.5, loc="left")
    ax.legend(loc="upper right", fontsize=7.5)

    # (b) Per-cluster accuracy vs cuisine purity of Gemini's own k-means clusters.
    cl = list(csv.DictReader((DEEP / "gemini_clusters.csv").open(encoding="utf-8")))
    ax = axs[1]
    x = [float(r["majority_share"]) * 100 for r in cl]
    ax.scatter(x, [float(r["acc_tfidf"]) * 100 for r in cl], color=COLOR["tfidf"], s=18, label="TF-IDF", zorder=3)
    ax.scatter(x, [float(r["acc_gemini"]) * 100 for r in cl], color=COLOR["embedding"], s=20, marker="s",
               label="Gemini", zorder=3, edgecolors="white", linewidths=0.5)
    for r in cl:
        name = next((v for k, v in CLUSTER_NAMES.items() if r["distinctive_ingredients"].startswith(k)), None)
        if name:
            offset = {"drinks": (-6, 6), "desserts": (6, 2), "yeast breads": (5, -10), "Indian": (4, -9),
                      "pasta": (4, -9)}.get(name, (4, -3))
            ax.annotate(name, (float(r["majority_share"]) * 100, float(r["acc_gemini"]) * 100),
                        xytext=offset, textcoords="offset points", fontsize=7, color=INK)
    ax.set_xlabel("Largest cuisine's share of the cluster (%)")
    ax.set_ylabel("Accuracy in cluster (%)")
    ax.set_title("(b) Errors live in cuisine-mixed dish types", color=INK, fontsize=9.5, loc="left")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    save(fig, "deeper_mechanism")
    print("wrote", FIGURES / "deeper_mechanism.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("analysis", choices=["oov", "axes", "figures"])
    args = parser.parse_args()
    if args.analysis == "figures":
        figures()
        return
    ctx = load_context(need_embeddings=args.analysis == "axes")
    {"oov": oov, "axes": axes}[args.analysis](ctx)


if __name__ == "__main__":
    main()
