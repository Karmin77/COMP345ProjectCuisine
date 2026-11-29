"""Validation-loss curves of the preregistered Adam probes (fold 0), for the slides.

Re-trains the preregistered Adam probe with each arm's selected configuration on
outer fold 0 at 2% and 100% training and logs the validation cross-entropy after
every epoch (early stopping disabled so the whole 60-epoch budget is visible).
The dashed reference is the same linear model fit to convergence with L-BFGS
(L2 chosen on validation macro-F1, as in E1).  No Gemini API calls.

    python scripts/training_curves.py          # ~1-2 min on a CPU
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from why_common import OUT, PROJECT, load_context

from comp345.diagnostics import Standardizer, tune_lbfgs
from comp345.model import ProbeConfig, TorchLinearProbe
from comp345.tfidf import fit_transform_pair

N_CLASSES = 20
FOLD = 0
PROPORTIONS = (2, 100)
FIG = PROJECT / "report" / "figures"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def cross_entropy(proba: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, None))))


def main() -> None:
    ctx = load_context()
    y = ctx.dataset.labels
    outer = ctx.plan.folds[FOLD]
    val = outer.validation
    rows: list[dict] = []
    for proportion in PROPORTIONS:
        train = ctx.subsets(FOLD)[proportion]
        analyzer = ctx.row(FOLD, proportion, "tfidf")["tfidf_analyzer"]
        _, tr_x, (va_x,) = fit_transform_pair(ctx.texts(train), ctx.texts(val), option=analyzer)
        emb = ctx.embeddings
        scaler = Standardizer().fit(emb[train])
        arms = {
            "TF-IDF": ("tfidf", tr_x, va_x),
            "Gemini (raw)": ("embedding", emb[train], emb[val]),
            "Gemini (standardised)": ("embedding", scaler.transform(emb[train]), scaler.transform(emb[val])),
        }
        for name, (method, a, b) in arms.items():
            cfg = ProbeConfig(**ctx.row(FOLD, proportion, method)["probe_config"])
            cfg = replace(cfg, max_epochs=60, patience=60)
            probe = TorchLinearProbe(a.shape[1], N_CLASSES, cfg).fit(a, y[train], validation_features=b,
                                                                     validation_labels=y[val])
            for h in probe.history:
                rows.append(dict(proportion=proportion, arm=name, optimiser="adam", epoch=int(h["epoch"]),
                                 train_loss=h["train_loss"], validation_loss=h["validation_loss"]))
            print(proportion, name, "adam final val loss", round(probe.history[-1]["validation_loss"], 4), flush=True)
            if name == "Gemini (raw)":
                continue
            tuned = tune_lbfgs(a, y[train], b, y[val], n_classes=N_CLASSES)
            loss = cross_entropy(tuned.probe.predict_proba(b), y[val])
            rows.append(dict(proportion=proportion, arm=name, optimiser="lbfgs", epoch="", train_loss="",
                             validation_loss=loss))
            print(proportion, name, "L-BFGS val loss", round(loss, 4), "l2", tuned.l2, flush=True)
    out = OUT / "training_curves_fold0.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)
    print("wrote", out)


def plot(rows: list[dict]) -> None:
    """100% training only: the preregistered Adam probes vs. the converged fits.

    (The CSV also holds the 2% runs and a standardised-input Adam run; they are
    not plotted because the converged references there were selected on macro-F1,
    not loss, which makes a loss plot misleading.)
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def sel(arm: str, optimiser: str) -> list[dict]:
        return [r for r in rows if int(r["proportion"]) == 100 and r["arm"] == arm and r["optimiser"] == optimiser]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for arm, colour, label in (("TF-IDF", BLUE, "TF-IDF, preregistered Adam"),
                               ("Gemini (raw)", ORANGE, "Gemini, preregistered Adam")):
        pts = sel(arm, "adam")
        ax.plot([int(r["epoch"]) for r in pts], [float(r["validation_loss"]) for r in pts], color=colour, lw=2.4,
                label=label)
    for arm, colour, label in (("TF-IDF", BLUE, "TF-IDF, converged (L-BFGS)"),
                               ("Gemini (standardised)", ORANGE, "Gemini, converged (L-BFGS)")):
        ax.axhline(float(sel(arm, "lbfgs")[0]["validation_loss"]), color=colour, ls="--", lw=1.4, label=label)
    ax.set_xlabel("Epoch (preregistered cap: 60)")
    ax.set_ylabel("Validation cross-entropy")
    ax.set_title("Outer fold 0, 100% training")
    ax.set_xlim(0, 61)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"training_curves.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if "--plot-only" in sys.argv:
        with (OUT / "training_curves_fold0.csv").open(encoding="utf-8") as fh:
            plot(list(csv.DictReader(fh)))
    else:
        main()
