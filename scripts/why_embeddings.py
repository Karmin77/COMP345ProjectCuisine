"""Post-hoc experiments: why does the frozen Gemini embedding trail TF-IDF?

Every experiment reuses the frozen outer folds, nested training subsets, and
validation slices of the preregistered run and reads the cached embeddings, so
no Gemini call is made.  Results go to ``artifacts/why/``.

    python scripts/why_embeddings.py conditioning --fold 0   # E1 (run per fold)
    python scripts/why_embeddings.py geometry                # E2
    python scripts/why_embeddings.py dims --fold 0           # E3 (run per fold)
    python scripts/why_embeddings.py nonlinear --fold 0      # E4 (run per fold)
    python scripts/why_embeddings.py ingredients             # E5
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from why_common import OUT, Context, load_context

from comp345.diagnostics import LBFGSProbe, Standardizer, participation_ratio, tune_lbfgs
from comp345.experiment import default_probe_candidates
from comp345.metrics import classification_metrics
from comp345.model import _macro_f1, tune_probe
from comp345.tfidf import fit_transform_pair

N_CLASSES = 20


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def _split(ctx: Context, fold: int, proportion: int = 100):
    outer = ctx.plan.folds[fold]
    train = ctx.subsets(fold)[proportion]
    return train, outer.validation, outer.test


def _score(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    metrics = classification_metrics(y, pred, N_CLASSES)
    return float(metrics["macro_f1"]), float(metrics["accuracy"])


# ---------------------------------------------------------------- E1
def conditioning(ctx: Context, fold: int) -> None:
    """Same linear softmax model; vary input scaling and optimiser."""

    y = ctx.dataset.labels
    emb = ctx.embeddings
    rows: list[dict] = []
    keep: dict[str, np.ndarray] = {}
    for proportion in ctx.plan.proportions:
        train, val, test = _split(ctx, fold, proportion)
        analyzer = ctx.row(fold, proportion, "tfidf")["tfidf_analyzer"]
        _, tr_x, (va_x, te_x) = fit_transform_pair(ctx.texts(train), ctx.texts(val), ctx.texts(test), option=analyzer)
        scaler = Standardizer().fit(emb[train])
        arms = {
            "tfidf_lbfgs": (tr_x, va_x, te_x),
            "emb_raw_lbfgs": (emb[train], emb[val], emb[test]),
            "emb_std_lbfgs": (scaler.transform(emb[train]), scaler.transform(emb[val]), scaler.transform(emb[test])),
        }
        for original in ("tfidf", "embedding"):
            row = ctx.row(fold, proportion, original)
            rows.append(
                dict(fold=fold, proportion=proportion, arm=f"{original}_adam_original", macro_f1=row["macro_f1"],
                     accuracy=row["accuracy"], validation_macro_f1=row["validation_macro_f1"],
                     l2=row["probe_config"]["l2"], iterations=row["probe_config"]["max_epochs"], seconds=float("nan"))
            )
        for arm, (a, b, c) in arms.items():
            start = time.time()
            tuned = tune_lbfgs(a, y[train], b, y[val], n_classes=N_CLASSES)
            pred = tuned.probe.predict(c)
            f1, acc = _score(y[test], pred)
            rows.append(dict(fold=fold, proportion=proportion, arm=arm, macro_f1=f1, accuracy=acc,
                             validation_macro_f1=tuned.validation_macro_f1, l2=tuned.l2,
                             iterations=tuned.probe.n_iter, seconds=round(time.time() - start, 1)))
            if proportion == 100:
                keep[f"pred__{arm}"] = pred
            print(fold, proportion, arm, round(f1, 4), tuned.l2, flush=True)
        # Same Adam grid and seeds as the preregistered embedding arm, standardised input.
        start = time.time()
        base_seed = 345 + 100000 * (fold + 1) + proportion
        candidates = [replace(c, seed=base_seed + 7) for c in default_probe_candidates(base_seed)]
        a, b, c = arms["emb_std_lbfgs"]
        adam = tune_probe(a, y[train], b, y[val], n_classes=N_CLASSES, candidates=candidates)
        pred = adam.probe.predict(c)
        f1, acc = _score(y[test], pred)
        rows.append(dict(fold=fold, proportion=proportion, arm="emb_std_adam", macro_f1=f1, accuracy=acc,
                         validation_macro_f1=adam.validation_macro_f1, l2=adam.config.l2,
                         iterations=adam.config.max_epochs, seconds=round(time.time() - start, 1)))
        if proportion == 100:
            keep["pred__emb_std_adam"] = pred
        print(fold, proportion, "emb_std_adam", round(f1, 4), flush=True)
    _, _, test = _split(ctx, fold)
    keep["truth"] = y[test]
    keep["groups"] = ctx.dataset.groups[test].astype(str)
    np.savez_compressed(OUT / f"conditioning_preds_fold{fold}.npz", **keep)
    _write(OUT / f"conditioning_fold{fold}.csv", rows)


# ---------------------------------------------------------------- E2
def geometry(ctx: Context) -> None:
    """Anisotropy, scale, and effective dimension of the two representations."""

    from sklearn.decomposition import TruncatedSVD

    rng = np.random.default_rng(345)
    emb = ctx.embeddings
    y = ctx.dataset.labels
    n = len(emb)
    unit = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    centred = emb - emb.mean(axis=0, keepdims=True)
    unit_c = centred / np.linalg.norm(centred, axis=1, keepdims=True)
    i, j = rng.integers(0, n, 200000), rng.integers(0, n, 200000)
    mask = i != j
    i, j = i[mask], j[mask]
    same = y[i] == y[j]

    def cos_stats(u: np.ndarray) -> dict:
        c = np.einsum("ij,ij->i", u[i], u[j])
        return dict(mean_cos_random=float(c.mean()), mean_cos_same_class=float(c[same].mean()),
                    mean_cos_diff_class=float(c[~same].mean()), cos_gap=float(c[same].mean() - c[~same].mean()),
                    cos_gap_in_sd=float((c[same].mean() - c[~same].mean()) / c.std()))

    mu = emb.mean(axis=0)
    sv = np.linalg.svd(centred[rng.choice(n, 20000, replace=False)], compute_uv=False) ** 2
    texts = ctx.dataset.texts
    from comp345.tfidf import make_vectorizer

    tfidf = make_vectorizer("word_unigram").fit_transform(texts)
    tf_unit = tfidf  # rows already L2-normalised
    c_tf = np.asarray(tf_unit[i].multiply(tf_unit[j]).sum(axis=1)).ravel()
    svd = TruncatedSVD(n_components=768, random_state=345).fit(tfidf)
    tf_var = svd.explained_variance_
    result = {
        "gemini_raw": {
            "row_norm_mean": float(np.linalg.norm(emb, axis=1).mean()),
            "per_dim_std_mean": float(emb.std(axis=0).mean()),
            "mean_vector_energy_share": float((mu @ mu) / (np.linalg.norm(emb, axis=1) ** 2).mean()),
            "top1_pc_variance_share": float(sv[0] / sv.sum()),
            "top10_pc_variance_share": float(sv[:10].sum() / sv.sum()),
            "participation_ratio": float(sv.sum() ** 2 / (sv**2).sum()),
            **cos_stats(unit),
        },
        "gemini_centred": cos_stats(unit_c),
        "tfidf_unigram": {
            "vocabulary": int(tfidf.shape[1]),
            "mean_nonzeros_per_recipe": float(tfidf.getnnz(axis=1).mean()),
            "participation_ratio_top768": float(tf_var.sum() ** 2 / (tf_var**2).sum()),
            "mean_cos_random": float(c_tf.mean()),
            "mean_cos_same_class": float(c_tf[same].mean()),
            "mean_cos_diff_class": float(c_tf[~same].mean()),
            "cos_gap": float(c_tf[same].mean() - c_tf[~same].mean()),
            "cos_gap_in_sd": float((c_tf[same].mean() - c_tf[~same].mean()) / c_tf.std()),
        },
    }
    (OUT / "geometry.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


# ---------------------------------------------------------------- E3
DIMS = (16, 32, 64, 128, 256, 512, 768)


def dims(ctx: Context, fold: int) -> None:
    """Compression bottleneck: Gemini prefix dims vs TF-IDF compressed by SVD."""

    from sklearn.decomposition import TruncatedSVD

    y = ctx.dataset.labels
    emb = ctx.embeddings
    train, val, test = _split(ctx, fold)
    _, tr_x, (va_x, te_x) = fit_transform_pair(ctx.texts(train), ctx.texts(val), ctx.texts(test), option="word_unigram")
    svd = TruncatedSVD(n_components=max(DIMS), random_state=345).fit(tr_x)
    z = {name: svd.transform(m).astype(np.float32) for name, m in (("tr", tr_x), ("va", va_x), ("te", te_x))}
    rows = []
    for k in DIMS:
        # Gemini embeddings are Matryoshka-trained: a prefix is a valid smaller embedding.
        g = [emb[idx][:, :k] for idx in (train, val, test)]
        g = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in g]
        sources = {"gemini_prefix": g, "tfidf_svd": [z["tr"][:, :k], z["va"][:, :k], z["te"][:, :k]]}
        for name, (a, b, c) in sources.items():
            scaler = Standardizer().fit(a)
            tuned = tune_lbfgs(scaler.transform(a), y[train], scaler.transform(b), y[val], n_classes=N_CLASSES)
            f1, acc = _score(y[test], tuned.probe.predict(scaler.transform(c)))
            rows.append(dict(fold=fold, representation=name, dims=k, macro_f1=f1, accuracy=acc, l2=tuned.l2))
            print(fold, name, k, round(f1, 4), flush=True)
    _write(OUT / f"dims_fold{fold}.csv", rows)


# ---------------------------------------------------------------- E4
class MLP(nn.Module):
    def __init__(self, d: int, hidden: int = 512, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, N_CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32)


def fit_mlp(a, ya, b, yb, *, seed: int = 345, max_epochs: int = 80, patience: int = 6):
    torch.manual_seed(seed)
    a_t, b_t = torch.from_numpy(_dense(a)), torch.from_numpy(_dense(b))
    ya_t, yb_t = torch.from_numpy(ya), torch.from_numpy(yb)
    model = MLP(a_t.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train()
        for idx in torch.randperm(len(a_t), generator=gen).split(256):
            opt.zero_grad()
            loss_fn(model(a_t[idx]), ya_t[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(loss_fn(model(b_t), yb_t))
        if v < best - 1e-4:
            best, wait = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait > patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def nonlinear(ctx: Context, fold: int) -> None:
    """Is the missing signal present but not linearly accessible?"""

    from sklearn.neighbors import KNeighborsClassifier

    y = ctx.dataset.labels
    emb = ctx.embeddings
    train, val, test = _split(ctx, fold)
    analyzer = ctx.row(fold, 100, "tfidf")["tfidf_analyzer"]
    _, tr_x, (va_x, te_x) = fit_transform_pair(ctx.texts(train), ctx.texts(val), ctx.texts(test), option=analyzer)
    scaler = Standardizer().fit(emb[train])
    reps = {
        "gemini_std": (scaler.transform(emb[train]), scaler.transform(emb[val]), scaler.transform(emb[test])),
        "tfidf": (tr_x, va_x, te_x),
    }
    rows = []
    for name, (a, b, c) in reps.items():
        best = None
        for k in (5, 10, 25, 50):
            knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance", n_jobs=8).fit(a, y[train])
            s = _macro_f1(y[val], knn.predict(b), N_CLASSES)
            if best is None or s > best[0]:
                best = (s, k, knn)
        f1, acc = _score(y[test], best[2].predict(c))
        rows.append(dict(fold=fold, representation=name, probe=f"knn_cosine_k{best[1]}", macro_f1=f1, accuracy=acc))
        print(fold, name, "knn", best[1], round(f1, 4), flush=True)
        model = fit_mlp(a, y[train], b, y[val], seed=345 + fold)
        with torch.no_grad():
            pred = model(torch.from_numpy(_dense(c))).argmax(1).numpy()
        f1, acc = _score(y[test], pred)
        rows.append(dict(fold=fold, representation=name, probe="mlp_512", macro_f1=f1, accuracy=acc))
        print(fold, name, "mlp", round(f1, 4), flush=True)
    _write(OUT / f"nonlinear_fold{fold}.csv", rows)


# ---------------------------------------------------------------- E5
def ingredients(ctx: Context) -> None:
    """Can a linear read-out recover *which* ingredients are in the recipe?"""

    from sklearn.metrics import average_precision_score

    fold = 0
    y = ctx.dataset.labels
    recipes = ctx.dataset.recipes
    train, val, test = _split(ctx, fold)
    counts: dict[str, int] = {}
    for i in train:
        for ing in recipes[int(i)].normalized_ingredients:
            counts[ing] = counts.get(ing, 0) + 1
    vocab = sorted(ing for ing, c in counts.items() if c >= 5)
    col = {ing: k for k, ing in enumerate(vocab)}

    def presence(indices: np.ndarray) -> np.ndarray:
        m = np.zeros((len(indices), len(vocab)), dtype=np.float32)
        for r, i in enumerate(indices):
            for ing in recipes[int(i)].normalized_ingredients:
                if ing in col:
                    m[r, col[ing]] = 1.0
        return m

    p_tr, p_te = presence(train), presence(test)
    emb = ctx.embeddings
    scaler = Standardizer().fit(emb[train])
    _, tf_tr, (tf_te,) = fit_transform_pair(ctx.texts(train), ctx.texts(test), option="word_unigram")

    def multilabel_ap(a, b, l2: float) -> np.ndarray:
        from comp345.diagnostics import _to_tensor

        x, xt = _to_tensor(a), _to_tensor(b)
        t = torch.from_numpy(p_tr)
        w = torch.zeros(x.shape[1], len(vocab), requires_grad=True)
        bias = torch.zeros(len(vocab), requires_grad=True)
        opt = torch.optim.LBFGS([w, bias], lr=1, max_iter=300, line_search_fn="strong_wolfe")
        bce = nn.BCEWithLogitsLoss()

        def closure():
            opt.zero_grad()
            loss = bce(x @ w + bias, t) + 0.5 * l2 * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            scores = (xt @ w + bias).numpy()
        ap = np.full(len(vocab), np.nan)
        for k in range(len(vocab)):
            if p_te[:, k].sum() > 0:
                ap[k] = average_precision_score(p_te[:, k], scores[:, k])
        return ap

    ap_gem = multilabel_ap(scaler.transform(emb[train]), scaler.transform(emb[test]), 1e-4)
    print("gemini AP done", np.nanmean(ap_gem), flush=True)
    ap_tf = multilabel_ap(tf_tr, tf_te, 1e-5)
    print("tfidf AP done", np.nanmean(ap_tf), flush=True)

    # Class-diagnostic ingredients: highest smoothed log-odds for each cuisine.
    classes = list(ctx.dataset.label_space.classes)
    yc = y[train]
    class_count = np.bincount(yc, minlength=N_CLASSES).astype(float)
    in_class = np.zeros((N_CLASSES, len(vocab)))
    for c in range(N_CLASSES):
        in_class[c] = p_tr[yc == c].sum(axis=0)
    total = in_class.sum(axis=0)
    diagnostic: dict[int, list[int]] = {}
    for c in range(N_CLASSES):
        rate_in = (in_class[c] + 0.5) / (class_count[c] + 1)
        rate_out = (total - in_class[c] + 0.5) / (class_count.sum() - class_count[c] + 1)
        score = np.log(rate_in) - np.log(rate_out)
        score[in_class[c] < 5] = -np.inf
        diagnostic[c] = list(np.argsort(-score)[:10])

    rows = []
    freq = np.asarray([counts[v] for v in vocab])
    is_diag = np.zeros(len(vocab), dtype=bool)
    for c, ks in diagnostic.items():
        is_diag[ks] = True
    for k, ing in enumerate(vocab):
        rows.append(dict(ingredient=ing, train_count=int(freq[k]), test_count=int(p_te[:, k].sum()),
                         ap_gemini=ap_gem[k], ap_tfidf=ap_tf[k], diagnostic=bool(is_diag[k])))
    _write(OUT / "ingredient_recovery.csv", rows)

    bins = [(5, 10), (10, 30), (30, 100), (100, 300), (300, 1000), (1000, 10**9)]
    summary = []
    for lo, hi in bins:
        m = (freq >= lo) & (freq < hi) & ~np.isnan(ap_gem)
        summary.append(dict(train_count_bin=f"{lo}-{hi if hi < 10**9 else 'max'}", ingredients=int(m.sum()),
                            mean_ap_gemini=float(np.nanmean(ap_gem[m])), mean_ap_tfidf=float(np.nanmean(ap_tf[m]))))
    _write(OUT / "ingredient_recovery_by_frequency.csv", summary)

    per_class = []
    for c in range(N_CLASSES):
        ks = diagnostic[c]
        per_class.append(dict(cuisine=classes[c], train_recipes=int(class_count[c]),
                              diagnostic_ingredients="; ".join(vocab[k] for k in ks[:5]),
                              mean_ap_gemini=float(np.nanmean(ap_gem[ks])), mean_ap_tfidf=float(np.nanmean(ap_tf[ks])),
                              median_train_count=float(np.median(freq[ks]))))
    _write(OUT / "diagnostic_ingredients_by_class.csv", per_class)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["conditioning", "geometry", "dims", "nonlinear", "ingredients"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    import os

    os.environ["COMP345_DETERMINISTIC"] = "0"
    ctx = load_context()
    start = time.time()
    if args.experiment in ("conditioning", "dims", "nonlinear"):
        globals()[args.experiment](ctx, args.fold)
    else:
        globals()[args.experiment](ctx)
    print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
