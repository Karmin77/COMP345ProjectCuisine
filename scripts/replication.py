"""Confirmatory replication of the post-hoc findings on a fresh, independent split.

The diagnostics were designed after seeing the preregistered results, so we
re-test their two central claims on a new group-aware split drawn with a seed
(2027) fixed before any replication result was seen:

  C1  converged, standardised Gemini vs converged TF-IDF at 100%: |diff| < 0.02
  C2  converged Gemini beats converged TF-IDF at 2% training
  C3  the preregistered Adam protocol under-fits Gemini (converged > Adam)

    python scripts/replication.py run --fold 0      # folds 0, 1, 2 (parallel-safe)
    python scripts/replication.py summary

TF-IDF's analyzer is chosen on validation among word unigrams and unigrams +
bigrams (whole-ingredient tokens were never selected in the original study).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import os
import time

import numpy as np
import torch

from why_common import PROJECT, load_context

from comp345.diagnostics import Standardizer, tune_lbfgs
from comp345.experiment import default_probe_candidates
from comp345.metrics import classification_metrics, paired_group_bootstrap_difference
from comp345.model import _macro_f1, tune_probe
from comp345.splits import SplitPlan, make_nested_subsets, make_outer_splits
from comp345.tfidf import fit_transform_pair

SEED = 2027
PROPORTIONS = (2, 20, 100)
OUT = PROJECT / "artifacts" / "replication"


def plan_for(ctx) -> SplitPlan:
    path = OUT / f"splits_seed{SEED}.json"
    if path.exists():
        return SplitPlan.load(path, ctx.dataset)
    plan = make_outer_splits(ctx.dataset, seed=SEED, proportions=PROPORTIONS)
    OUT.mkdir(parents=True, exist_ok=True)
    plan.save(path)
    return plan


def run(fold: int) -> None:
    torch.set_num_threads(6)
    os.environ["COMP345_DETERMINISTIC"] = "0"
    ctx = load_context()
    plan = plan_for(ctx)
    y, emb = ctx.dataset.labels, ctx.embeddings
    outer = plan.folds[fold]
    subsets = make_nested_subsets(outer.train_pool, y, ctx.dataset.groups, PROPORTIONS, seed=SEED + 10007 * (fold + 1))
    rows, keep = [], {}
    for p in PROPORTIONS:
        start = time.time()
        train, val, test = subsets[p], outer.validation, outer.test
        best = None
        for analyzer in ("word_unigram", "word_unigram_bigram"):
            _, a, (b, c) = fit_transform_pair(ctx.texts(train), ctx.texts(val), ctx.texts(test), option=analyzer)
            t = tune_lbfgs(a, y[train], b, y[val], n_classes=20)
            if best is None or t.validation_macro_f1 > best[0].validation_macro_f1:
                best = (t, c, analyzer)
        tf, te_x, analyzer = best
        scaler = Standardizer().fit(emb[train])
        em = tune_lbfgs(scaler.transform(emb[train]), y[train], scaler.transform(emb[val]), y[val], n_classes=20)
        base_seed = SEED + 100000 * (fold + 1) + p
        candidates = [replace(c, seed=base_seed + 7) for c in default_probe_candidates(base_seed)]
        adam = tune_probe(emb[train], y[train], emb[val], y[val], n_classes=20, candidates=candidates)
        preds = {"tfidf_lbfgs": tf.probe.predict(te_x),
                 "gemini_std_lbfgs": em.probe.predict(scaler.transform(emb[test])),
                 "gemini_raw_adam_prereg": adam.probe.predict(emb[test])}
        for arm, pred in preds.items():
            m = classification_metrics(y[test], pred, 20)
            rows.append(dict(fold=fold, proportion=p, arm=arm, macro_f1=m["macro_f1"], accuracy=m["accuracy"],
                             setting=analyzer if arm.startswith("tfidf") else ""))
            keep[f"pred__p{p}_{arm}"] = pred
        print(fold, p, {a: round(r["macro_f1"], 4) for a, r in zip(preds, rows[-3:])}, f"{time.time() - start:.0f}s",
              flush=True)
    keep["truth"] = y[outer.test]
    keep["groups"] = ctx.dataset.groups[outer.test].astype(str)
    np.savez_compressed(OUT / f"preds_fold{fold}.npz", **keep)
    with (OUT / f"replication_fold{fold}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary() -> None:
    rows = [r for f in range(3) for r in csv.DictReader((OUT / f"replication_fold{f}.csv").open(encoding="utf-8"))]
    out = []
    for p in PROPORTIONS:
        for arm in ("tfidf_lbfgs", "gemini_std_lbfgs", "gemini_raw_adam_prereg"):
            v = [float(r["macro_f1"]) for r in rows if r["proportion"] == str(p) and r["arm"] == arm]
            out.append(dict(proportion=p, arm=arm, mean_macro_f1=round(float(np.mean(v)), 6),
                            sd_macro_f1=round(float(np.std(v, ddof=1)), 6), folds=len(v)))
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    boot = {}
    for p in PROPORTIONS:
        ys, a, b, g, s = [], [], [], [], []
        for f in range(3):
            d = np.load(OUT / f"preds_fold{f}.npz")
            ys.append(d["truth"]), a.append(d[f"pred__p{p}_tfidf_lbfgs"]), b.append(d[f"pred__p{p}_gemini_std_lbfgs"])
            g.append(d["groups"]), s.append(np.full(len(d["truth"]), f))
        res = paired_group_bootstrap_difference(np.concatenate(ys), np.concatenate(a), np.concatenate(b),
                                                np.concatenate(g), 20, n_bootstrap=2000, seed=SEED,
                                                strata=np.concatenate(s))
        boot[str(p)] = {k: round(float(v), 4) for k, v in res.items()}
    mean = {(r["proportion"], r["arm"]): r["mean_macro_f1"] for r in out}
    claims = {
        "C1_converged_gap_100_within_0.02": abs(boot["100"]["difference"]) < 0.02
        and boot["100"]["ci_95_high"] < 0.02 and boot["100"]["ci_95_low"] > -0.02,
        "C2_gemini_beats_tfidf_at_2pct": boot["2"]["ci_95_low"] > 0,
        "C3_adam_underfits_gemini_at_all_sizes": all(
            mean[(p, "gemini_std_lbfgs")] > mean[(p, "gemini_raw_adam_prereg")] for p in PROPORTIONS),
    }
    result = {"seed": SEED, "bootstrap_gemini_std_minus_tfidf": boot, "claims_replicated": claims}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for r in out:
        print(r)
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["run", "summary"])
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()
    if args.step == "run":
        run(args.fold)
    else:
        summary()


if __name__ == "__main__":
    main()
