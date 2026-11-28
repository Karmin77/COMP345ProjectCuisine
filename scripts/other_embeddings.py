"""Does the Gemini finding generalise? Repeat E1/E2 with three open-source embedders.

    # 1) embed (GPU venv with sentence-transformers; downloads the models from the HF Hub)
    .gpuenv/Scripts/python scripts/other_embeddings.py embed --model minilm
    # 2) geometry (E2) and probe ablation (E1) on the same frozen splits (main environment)
    python scripts/other_embeddings.py geometry --model minilm
    python scripts/other_embeddings.py probes --model minilm --fold 0

Models: sentence-transformers/all-MiniLM-L6-v2 (384-d), BAAI/bge-base-en-v1.5
(768-d), intfloat/e5-base-v2 (768-d, with the recommended "query: " prefix).
The input is the same sorted, newline-joined ingredient string used for Gemini.
Raw model outputs are kept (no extra normalisation) so geometry is comparable.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
OUT = PROJECT / "artifacts" / "other_embeddings"
MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    "bge": ("BAAI/bge-base-en-v1.5", ""),
    "e5": ("intfloat/e5-base-v2", "query: "),
}
PROPORTIONS = (2, 20, 100)


def embed(name: str) -> None:
    from sentence_transformers import SentenceTransformer

    from comp345.data import load_recipes

    model_id, prefix = MODELS[name]
    recipes = load_recipes(PROJECT / "data" / "whats-cooking" / "train.json")
    texts = [prefix + r.serialized_ingredients for r in recipes]
    model = SentenceTransformer(model_id, device="cuda")
    start = time.time()
    vectors = model.encode(texts, batch_size=128, show_progress_bar=False, convert_to_numpy=True,
                           normalize_embeddings=False).astype(np.float32)
    meta = {"model": model_id, "prefix": prefix, "modules": [type(m).__name__ for m in model],
            "max_seq_length": model.max_seq_length, "seconds": round(time.time() - start, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{name}.npz", vectors=vectors, recipe_ids=np.array([r.recipe_id for r in recipes]),
             meta=np.asarray(json.dumps(meta)))
    print(name, vectors.shape, meta)


def load(name: str, ctx) -> np.ndarray:
    d = np.load(OUT / f"{name}.npz")
    assert np.array_equal(d["recipe_ids"], ctx.dataset.recipe_ids), "row order must match the dataset"
    v = d["vectors"].astype(np.float32)
    assert np.isfinite(v).all()
    return v


def geometry(name: str) -> None:
    from why_common import load_context

    ctx = load_context(need_embeddings=False)
    emb = load(name, ctx).astype(np.float64)
    y = ctx.dataset.labels
    rng = np.random.default_rng(345)
    n = len(emb)
    i, j = rng.integers(0, n, 200000), rng.integers(0, n, 200000)
    keep = i != j
    i, j = i[keep], j[keep]
    same = y[i] == y[j]

    def cos(u: np.ndarray) -> dict:
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        c = np.einsum("ij,ij->i", u[i], u[j])
        return {"random": float(c.mean()), "same": float(c[same].mean()), "diff": float(c[~same].mean())}

    mu = emb.mean(axis=0)
    centred = emb - mu
    sv = np.linalg.svd(centred[rng.choice(n, 20000, replace=False)], compute_uv=False) ** 2
    result = {
        "model": MODELS[name][0], "dims": int(emb.shape[1]),
        "row_norm_mean": float(np.linalg.norm(emb, axis=1).mean()),
        "per_dim_std_mean": float(emb.std(axis=0).mean()),
        "mean_vector_energy_share": float((mu @ mu) / (np.linalg.norm(emb, axis=1) ** 2).mean()),
        "participation_ratio": float(sv.sum() ** 2 / (sv**2).sum()),
        "cos_raw": cos(emb), "cos_centred": cos(centred),
    }
    (OUT / f"geometry_{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def probes(name: str, fold: int) -> None:
    import torch

    from why_common import load_context
    from comp345.diagnostics import Standardizer, tune_lbfgs
    from comp345.experiment import default_probe_candidates
    from comp345.metrics import classification_metrics
    from comp345.model import tune_probe

    torch.set_num_threads(4)
    os.environ["COMP345_DETERMINISTIC"] = "0"
    ctx = load_context(need_embeddings=False)
    emb = load(name, ctx)
    y = ctx.dataset.labels
    outer = ctx.plan.folds[fold]
    subsets = ctx.subsets(fold)
    rows, keep = [], {}
    for p in PROPORTIONS:
        train, val, test = subsets[p], outer.validation, outer.test
        scaler = Standardizer().fit(emb[train])
        std = [scaler.transform(emb[idx]) for idx in (train, val, test)]
        raw = [emb[idx] for idx in (train, val, test)]
        base_seed = 345 + 100000 * (fold + 1) + p
        candidates = [replace(c, seed=base_seed + 7) for c in default_probe_candidates(base_seed)]
        arms = {}
        start = time.time()
        adam = tune_probe(raw[0], y[train], raw[1], y[val], n_classes=20, candidates=candidates)
        arms["raw_adam_prereg"] = (adam.probe.predict(raw[2]), adam.config.l2, adam.config.learning_rate,
                                   adam.config.max_epochs)
        for arm, (a, b, c) in (("raw_lbfgs", raw), ("std_lbfgs", std)):
            t = tune_lbfgs(a, y[train], b, y[val], n_classes=20)
            arms[arm] = (t.probe.predict(c), t.l2, "", t.probe.n_iter)
        for arm, (pred, l2, lr, it) in arms.items():
            m = classification_metrics(y[test], pred, 20)
            rows.append(dict(model=name, fold=fold, proportion=p, arm=arm, macro_f1=m["macro_f1"],
                             accuracy=m["accuracy"], l2=l2, learning_rate=lr, epochs_or_iters=it))
            if p == 100:
                keep[f"pred__{arm}"] = pred
        print(name, fold, p, {k: round(r["macro_f1"], 4) for k, r in zip(arms, rows[-3:])},
              f"{time.time() - start:.0f}s", flush=True)
    keep["truth"] = y[outer.test]
    keep["groups"] = ctx.dataset.groups[outer.test].astype(str)
    np.savez_compressed(OUT / f"preds_{name}_fold{fold}.npz", **keep)
    with (OUT / f"probes_{name}_fold{fold}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary() -> None:
    """Mean macro-F1 per model/arm/proportion, TF-IDF and Gemini reference rows, bootstrap vs TF-IDF."""

    from comp345.metrics import paired_group_bootstrap_difference

    why = PROJECT / "artifacts" / "why"
    rows = []
    for path in sorted(OUT.glob("probes_*_fold*.csv")):
        rows += list(csv.DictReader(path.open(encoding="utf-8")))
    cond = [r for p in sorted(why.glob("conditioning_fold*.csv")) for r in csv.DictReader(p.open(encoding="utf-8"))]
    ref = {"tfidf_adam_original": ("tfidf", "raw_adam_prereg"), "tfidf_lbfgs": ("tfidf", "raw_lbfgs"),
           "embedding_adam_original": ("gemini", "raw_adam_prereg"), "emb_raw_lbfgs": ("gemini", "raw_lbfgs"),
           "emb_std_lbfgs": ("gemini", "std_lbfgs")}
    for r in cond:
        if r["arm"] in ref and int(r["proportion"]) in PROPORTIONS:
            model, arm = ref[r["arm"]]
            rows.append(dict(model=model, fold=r["fold"], proportion=r["proportion"], arm=arm, macro_f1=r["macro_f1"]))
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        groups.setdefault((r["model"], int(r["proportion"]), r["arm"]), []).append(float(r["macro_f1"]))
    out = [dict(model=m, proportion=p, arm=a, mean_macro_f1=round(float(np.mean(v)), 6),
                sd_macro_f1=round(float(np.std(v, ddof=1)), 6), folds=len(v))
           for (m, p, a), v in sorted(groups.items())]
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    # Paired bootstrap at 100%: converged standardised embedding minus converged TF-IDF.
    boot = {}
    for name in MODELS:
        ys, a, b, g, s = [], [], [], [], []
        for fold in range(3):
            d = np.load(OUT / f"preds_{name}_fold{fold}.npz")
            t = np.load(why / f"conditioning_preds_fold{fold}.npz")
            assert np.array_equal(d["truth"], t["truth"])
            ys.append(d["truth"]), a.append(t["pred__tfidf_lbfgs"]), b.append(d["pred__std_lbfgs"])
            g.append(d["groups"]), s.append(np.full(len(d["truth"]), fold))
        res = paired_group_bootstrap_difference(np.concatenate(ys), np.concatenate(a), np.concatenate(b),
                                                np.concatenate(g), 20, n_bootstrap=2000, seed=345,
                                                strata=np.concatenate(s))
        boot[name] = {k: round(float(v), 4) for k, v in res.items()}
    geo = {n: json.loads((OUT / f"geometry_{n}.json").read_text(encoding="utf-8")) for n in MODELS}
    (OUT / "summary.json").write_text(json.dumps({"bootstrap_std_lbfgs_minus_tfidf_lbfgs_100": boot,
                                                  "geometry": geo}, indent=2), encoding="utf-8")
    for r in out:
        print(r)
    print(json.dumps(boot, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["embed", "geometry", "probes", "summary"])
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()
    if args.step == "summary":
        summary()
        return
    if args.model is None:
        parser.error("--model is required for this step")
    if args.step == "embed":
        embed(args.model)
    elif args.step == "geometry":
        geometry(args.model)
    else:
        probes(args.model, args.fold)


if __name__ == "__main__":
    main()
