"""Diagnose the low-data collapse of probability fusion and rerun all four
methods with converged probes.

    python scripts/fusion_diagnosis.py stacker --fold 0     # replicate + fix stacker
    python scripts/fusion_diagnosis.py corrected --fold 0   # 4 methods, L-BFGS probes

``stacker`` rebuilds the preregistered out-of-fold (OOF) base probabilities
with the exact Adam configurations stored in results.json, then trains the
stacker twice on the *same* inputs: once with the original Adam grid and once
with a converged L-BFGS logistic regression on log-probabilities.

``corrected`` repeats the four-method study with every linear softmax model
fit to convergence (L-BFGS, L2 chosen on validation macro-F1) and the Gemini
block standardised on the training rows.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy import sparse
import torch

from why_common import OUT, Context, load_context

from comp345.diagnostics import LBFGSProbe, Standardizer, tune_lbfgs
from comp345.experiment import _inner_folds, _oof_base_probabilities, default_probe_candidates
from comp345.metrics import classification_metrics
from comp345.model import ProbeConfig, TorchLinearProbe, tune_probe
from comp345.tfidf import fit_transform_pair

N_CLASSES = 20
# The corrected study widens the L2 grid by one decade so no standardised fit sits on the grid edge.
GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def _config(row: dict) -> ProbeConfig:
    return ProbeConfig(**row["probe_config"])


def _log(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-6, 1.0)).astype(np.float32)


def stacker(ctx: Context, fold: int, proportions: tuple[int, ...]) -> None:
    y = ctx.dataset.labels
    emb = ctx.embeddings
    outer = ctx.plan.folds[fold]
    subsets = ctx.subsets(fold)
    rows = []
    for proportion in proportions:
        train, val, test = subsets[proportion], outer.validation, outer.test
        t_row, e_row = ctx.row(fold, proportion, "tfidf"), ctx.row(fold, proportion, "embedding")
        f_row = ctx.row(fold, proportion, "probability_fusion")
        analyzer = t_row["tfidf_analyzer"]
        base_seed = 345 + 100000 * (fold + 1) + proportion
        _, tr_x, (va_x, te_x) = fit_transform_pair(ctx.texts(train), ctx.texts(val), ctx.texts(test), option=analyzer)
        # Refit the selected outer base probes exactly as tune_probe's final refit does.
        tf_probe = TorchLinearProbe(tr_x.shape[1], N_CLASSES, _config(t_row)).fit(tr_x, y[train])
        em_probe = TorchLinearProbe(emb.shape[1], N_CLASSES, _config(e_row)).fit(emb[train], y[train])
        oof = _oof_base_probabilities(train, ctx.dataset, emb, analyzer=analyzer, tfidf_config=_config(t_row),
                                      embedding_config=_config(e_row), seed=base_seed + 31)
        val_base = np.concatenate((tf_probe.predict_proba(va_x), em_probe.predict_proba(emb[val])), axis=1)
        test_base = np.concatenate((tf_probe.predict_proba(te_x), em_probe.predict_proba(emb[test])), axis=1)
        candidates = [replace(c, seed=base_seed + 47) for c in default_probe_candidates(base_seed)]
        adam = tune_probe(oof, y[train], val_base, y[val], n_classes=N_CLASSES, candidates=candidates)
        adam_pred = adam.probe.predict(test_base)
        steps = adam.config.max_epochs * math.ceil(len(train) / adam.config.batch_size)
        # Training-set loss of the selected Adam stacker on its own OOF inputs.
        p = adam.probe.predict_proba(oof)
        adam_train_loss = float(-np.log(p[np.arange(len(train)), y[train]] + 1e-12).mean())
        lb = tune_lbfgs(_log(oof), y[train], _log(val_base), y[val], n_classes=N_CLASSES)
        lb_pred = lb.probe.predict(_log(test_base))
        lb_train_loss = float(lb.probe.final_loss)
        for name, pred, extra in (
            ("adam_stacker_replicated", adam_pred, dict(optimizer_steps=steps, train_loss=adam_train_loss, l2=adam.config.l2)),
            ("lbfgs_stacker_logprob", lb_pred, dict(optimizer_steps=lb.probe.n_iter, train_loss=lb_train_loss, l2=lb.l2)),
        ):
            m = classification_metrics(y[test], pred, N_CLASSES)
            rows.append(dict(fold=fold, proportion=proportion, n_train=len(train), stacker=name,
                             macro_f1=m["macro_f1"], accuracy=m["accuracy"],
                             original_macro_f1=f_row["macro_f1"], **extra))
            print(fold, proportion, name, round(m["macro_f1"], 4), "orig", round(f_row["macro_f1"], 4), extra, flush=True)
    _write(OUT / f"stacker_fold{fold}.csv", rows)


def _hstack(tfidf: sparse.csr_matrix, dense: np.ndarray, alpha: float) -> tuple[sparse.csr_matrix, np.ndarray]:
    """[TF-IDF | alpha * dense / sqrt(d)] kept as two blocks (same linear model, faster)."""

    return tfidf, (dense * np.float32(alpha / math.sqrt(dense.shape[1]))).astype(np.float32)


def _lbfgs_oof(train: np.ndarray, ctx: Context, analyzer: str, emb_std: np.ndarray, l2_tf: float, l2_em: float,
               seed: int) -> np.ndarray:
    y = ctx.dataset.labels
    oof = np.zeros((len(train), 2 * N_CLASSES), dtype=np.float32)
    position = {int(i): k for k, i in enumerate(train)}
    for held in _inner_folds(train, ctx.dataset, seed):
        held_set = set(int(i) for i in held)
        inner = np.asarray([i for i in train if int(i) not in held_set], dtype=np.int64)
        _, a, (b,) = fit_transform_pair(ctx.texts(inner), ctx.texts(held), option=analyzer)
        p_tf = LBFGSProbe(N_CLASSES, l2_tf).fit(a, y[inner]).predict_proba(b)
        p_em = LBFGSProbe(N_CLASSES, l2_em).fit(emb_std[inner], y[inner]).predict_proba(emb_std[held])
        for r, i in enumerate(held):
            oof[position[int(i)]] = np.concatenate((p_tf[r], p_em[r]))
    return oof


def corrected(ctx: Context, fold: int, proportions: tuple[int, ...]) -> None:
    y = ctx.dataset.labels
    emb = ctx.embeddings
    outer = ctx.plan.folds[fold]
    subsets = ctx.subsets(fold)
    rows = []
    store: dict[str, np.ndarray] = {}
    for proportion in proportions:
        start = time.time()
        train, val, test = subsets[proportion], outer.validation, outer.test
        analyzer = ctx.row(fold, proportion, "tfidf")["tfidf_analyzer"]
        _, tr_x, (va_x, te_x) = fit_transform_pair(ctx.texts(train), ctx.texts(val), ctx.texts(test), option=analyzer)
        scaler = Standardizer().fit(emb[train])
        emb_std = np.zeros_like(emb)
        emb_std[:] = scaler.transform(emb)  # statistics come from the training rows only
        tf = tune_lbfgs(tr_x, y[train], va_x, y[val], n_classes=N_CLASSES, grid=GRID)
        em = tune_lbfgs(emb_std[train], y[train], emb_std[val], y[val], n_classes=N_CLASSES, grid=GRID)
        preds = {"tfidf": tf.probe.predict(te_x), "embedding": em.probe.predict(emb_std[test])}
        probs = {"tfidf": tf.probe.predict_proba(te_x), "embedding": em.probe.predict_proba(emb_std[test])}
        settings = {"tfidf": f"l2={tf.l2:g}", "embedding": f"l2={em.l2:g}"}
        # Probability fusion: stacker on OOF log-probabilities.
        oof = _lbfgs_oof(train, ctx, analyzer, emb_std, tf.l2, em.l2, seed=345 + 100000 * (fold + 1) + proportion + 31)
        val_base = np.concatenate((tf.probe.predict_proba(va_x), em.probe.predict_proba(emb_std[val])), axis=1)
        test_base = np.concatenate((probs["tfidf"], probs["embedding"]), axis=1)
        st = tune_lbfgs(_log(oof), y[train], _log(val_base), y[val], n_classes=N_CLASSES, grid=GRID)
        preds["probability_fusion"] = st.probe.predict(_log(test_base))
        probs["probability_fusion"] = st.probe.predict_proba(_log(test_base))
        settings["probability_fusion"] = f"l2={st.l2:g}"
        # Feature fusion: [TF-IDF | alpha * standardised Gemini / sqrt(768)].
        best = None
        for alpha in (0.25, 1.0, 4.0):
            ff = tune_lbfgs(_hstack(tr_x, emb_std[train], alpha), y[train], _hstack(va_x, emb_std[val], alpha), y[val],
                            n_classes=N_CLASSES, grid=(1e-6, 1e-5, 1e-4))
            if best is None or ff.validation_macro_f1 > best[1].validation_macro_f1:
                best = (alpha, ff)
        alpha, ff = best
        preds["feature_fusion"] = ff.probe.predict(_hstack(te_x, emb_std[test], alpha))
        probs["feature_fusion"] = ff.probe.predict_proba(_hstack(te_x, emb_std[test], alpha))
        settings["feature_fusion"] = f"alpha={alpha:g},l2={ff.l2:g}"
        for method, pred in preds.items():
            m = classification_metrics(y[test], pred, N_CLASSES)
            rows.append(dict(fold=fold, proportion=proportion, method=method, macro_f1=m["macro_f1"],
                             accuracy=m["accuracy"], setting=settings[method]))
            store[f"pred__p{proportion}_{method}"] = pred
            if proportion == 100:
                store[f"prob__p{proportion}_{method}"] = probs[method].astype(np.float16)
                store[f"f1__p{proportion}_{method}"] = np.asarray(m["per_class_f1"])
        print(fold, proportion, {k: round(r["macro_f1"], 4) for k, r in zip(preds, rows[-4:])},
              f"{time.time() - start:.0f}s", flush=True)
    store["truth"] = y[outer.test]
    store["groups"] = ctx.dataset.groups[outer.test].astype(str)
    np.savez_compressed(OUT / f"corrected_preds_fold{fold}.npz", **store)
    _write(OUT / f"corrected_fold{fold}.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["stacker", "corrected"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--proportions", type=int, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    # The stacker replication keeps the original thread cap so Adam reproduces the run.
    os.environ["COMP345_DETERMINISTIC"] = "1" if args.mode == "stacker" else "0"
    ctx = load_context()
    default = (2, 5, 10, 20) if args.mode == "stacker" else tuple(ctx.plan.proportions)
    proportions = tuple(args.proportions or default)
    start = time.time()
    (stacker if args.mode == "stacker" else corrected)(ctx, args.fold, proportions)
    print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
