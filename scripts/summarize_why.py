"""Aggregate the post-hoc diagnostics into summary CSVs and report figures.

Reads the per-fold outputs of ``why_embeddings.py`` and ``fusion_diagnosis.py``
in ``artifacts/why/`` and writes ``artifacts/why/summary/*.csv`` (the inputs of
``results.py``) and ``report/figures/*.pdf``.  No model is trained here.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from comp345.metrics import paired_group_bootstrap_difference  # noqa: E402

WHY = PROJECT / "artifacts" / "why"
SUMMARY = WHY / "summary"
FIGURES = PROJECT / "report" / "figures"
RESULTS = PROJECT / "artifacts" / "results" / "results.json"

# Reference categorical palette (light mode), fixed order by entity.
COLOR = {"tfidf": "#2a78d6", "embedding": "#eb6834", "probability_fusion": "#1baf7a", "feature_fusion": "#eda100"}
MARKER = {"tfidf": "o", "embedding": "s", "probability_fusion": "^", "feature_fusion": "D"}
NAME = {"tfidf": "TF-IDF", "embedding": "Gemini", "probability_fusion": "Prob. fusion", "feature_fusion": "Feature fusion"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
METHODS = ("tfidf", "embedding", "probability_fusion", "feature_fusion")

plt.rcParams.update({
    "axes.axisbelow": True,
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 5,
})


def save(fig, name: str) -> None:
    """Save a figure as PDF (report) and PNG (slides)."""

    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=220)
    plt.close(fig)


def read(pattern: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(WHY.glob(pattern)):
        with path.open(encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def write(name: str, rows: list[dict]) -> None:
    SUMMARY.mkdir(parents=True, exist_ok=True)
    with (SUMMARY / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", SUMMARY / name)


def mean_sd(values: list[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def aggregate(rows: list[dict], keys: tuple[str, ...], value: str = "macro_f1") -> list[dict]:
    groups: dict[tuple, list[float]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(float(row[value]))
    out = []
    for key, values in groups.items():
        m, s = mean_sd(values)
        out.append({**dict(zip(keys, key)), f"mean_{value}": round(m, 6), f"sd_{value}": round(s, 6), "folds": len(values)})
    return out


def bootstrap(npz_pattern: str, ref: str, cmp: str) -> dict:
    ys, a, b, g, strata = [], [], [], [], []
    for fold, path in enumerate(sorted(WHY.glob(npz_pattern))):
        d = np.load(path, allow_pickle=False)
        ys.append(d["truth"]), a.append(d[ref]), b.append(d[cmp]), g.append(d["groups"])
        strata.append(np.full(len(d["truth"]), fold))
    res = paired_group_bootstrap_difference(np.concatenate(ys), np.concatenate(a), np.concatenate(b),
                                            np.concatenate(g), 20, n_bootstrap=2000, seed=345,
                                            strata=np.concatenate(strata))
    return {k: round(float(v), 4) for k, v in res.items()}


def original_curve() -> dict[str, dict[int, tuple[float, float]]]:
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))["rows"]
    out: dict[str, dict[int, tuple[float, float]]] = {}
    for m in METHODS:
        for p in sorted({r["proportion"] for r in rows}):
            out.setdefault(m, {})[p] = mean_sd([r["macro_f1"] for r in rows if r["method"] == m and r["proportion"] == p])
    return out


def curve_panel(ax, curve: dict[str, dict[int, tuple[float, float]]], title: str) -> None:
    for m in METHODS:
        ps = sorted(curve[m])
        means = [curve[m][p][0] for p in ps]
        sds = [curve[m][p][1] for p in ps]
        ax.errorbar(ps, means, yerr=sds, color=COLOR[m], marker=MARKER[m], capsize=2, label=NAME[m],
                    markeredgecolor="white", markeredgewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 40, 100])
    ax.set_xticklabels(["2", "5", "10", "20", "40", "100"])
    ax.set_xlabel("Training-pool proportion (%, log scale)")
    ax.set_ylim(0, 0.8)
    ax.set_title(title, color=INK, fontsize=9.5, loc="left")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, object] = {}

    # ---- small copy of the preregistered headline numbers (results.json is ~10 MB)
    full = json.loads(RESULTS.read_text(encoding="utf-8"))
    pre = {"primary_bootstrap_embedding_minus_tfidf": full["primary_bootstrap_embedding_minus_tfidf"],
           "dataset_summary": full["dataset_summary"], "accuracy_100": {}, "macro_f1_100_by_fold": {}}
    for m in METHODS:
        rows100 = sorted((r for r in full["rows"] if r["method"] == m and r["proportion"] == 100), key=lambda r: r["fold"])
        pre["accuracy_100"][m] = float(np.mean([r["accuracy"] for r in rows100]))
        pre["macro_f1_100_by_fold"][m] = [r["macro_f1"] for r in rows100]
    fa = json.loads((PROJECT / "artifacts/results/failure-analysis/failure_analysis.json").read_text(encoding="utf-8"))
    pre["fusion_bootstrap_vs_tfidf"] = fa["supplementary_paired_bootstrap_vs_tfidf"]
    pre["error_categories_100"] = fa["category_counts"]
    (PROJECT / "artifacts/results/summary/preregistered_headline.json").write_text(json.dumps(pre, indent=2), encoding="utf-8")

    # ---- E1 conditioning
    cond = read("conditioning_fold*.csv")  # also used by the E3 reference line
    if cond:
        write("conditioning_by_proportion.csv", sorted(aggregate(cond, ("proportion", "arm")),
                                                        key=lambda r: (int(r["proportion"]), r["arm"])))
        outputs["e1_bootstrap_emb_std_minus_tfidf_lbfgs"] = bootstrap(
            "conditioning_preds_fold*.npz", "pred__tfidf_lbfgs", "pred__emb_std_lbfgs")
        outputs["e1_bootstrap_emb_raw_minus_tfidf_lbfgs"] = bootstrap(
            "conditioning_preds_fold*.npz", "pred__tfidf_lbfgs", "pred__emb_raw_lbfgs")

    # ---- E3 dimensions
    dims = read("dims_fold*.csv")
    if dims:
        agg = sorted(aggregate(dims, ("representation", "dims")), key=lambda r: (r["representation"], int(r["dims"])))
        write("dims.csv", agg)
        fig, ax = plt.subplots(figsize=(3.4, 2.5))
        for rep, key, label in (("tfidf_svd", "tfidf", "TF-IDF → SVD-k"), ("gemini_prefix", "embedding", "Gemini first k dims")):
            pts = [r for r in agg if r["representation"] == rep]
            ax.plot([int(r["dims"]) for r in pts], [r["mean_macro_f1"] for r in pts], color=COLOR[key],
                    marker=MARKER[key], label=label, markeredgecolor="white", markeredgewidth=0.8)
        if cond:
            full = [float(r["macro_f1"]) for r in cond if r["arm"] == "tfidf_lbfgs" and r["proportion"] == "100"]
            ax.axhline(np.mean(full), color=COLOR["tfidf"], lw=1, ls="--")
            ax.text(17, np.mean(full) + 0.008, f"full TF-IDF ({len(full) and np.mean(full):.3f}, ~3k sparse dims)",
                    color=MUTED, fontsize=7.5)
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 32, 64, 128, 256, 512, 768])
        ax.set_xticklabels(["16", "32", "64", "128", "256", "512", "768"])
        ax.set_xlabel("Dimensions k")
        ax.set_ylabel("Test macro-F1 (100% training)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        save(fig, "why_dims")

    # ---- E4 nonlinear probes
    nl = read("nonlinear_fold*.csv")
    if nl:
        for row in nl:
            row["probe"] = row["probe"].split("_k")[0]
        write("nonlinear.csv", aggregate(nl, ("representation", "probe")))

    # ---- E5 ingredient recovery (already a summary)
    ing = WHY / "ingredient_recovery_by_frequency.csv"
    if ing.exists():
        rows = list(csv.DictReader(ing.open(encoding="utf-8")))
        fig, ax = plt.subplots(figsize=(3.4, 2.5))
        x = np.arange(len(rows))
        for off, key, col, label in ((-0.2, "mean_ap_tfidf", "tfidf", "TF-IDF"), (0.2, "mean_ap_gemini", "embedding", "Gemini")):
            ax.bar(x + off, [float(r[key]) for r in rows], width=0.38, color=COLOR[col], label=label)
        ax.set_xticks(x)
        ax.set_xticklabels([r["train_count_bin"].replace("-max", "+") for r in rows], rotation=0, fontsize=7.5)
        ax.set_xlabel("Ingredient frequency in training recipes")
        ax.set_ylabel("Avg. precision of presence read-out")
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper left")
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
        save(fig, "why_ingredients")

    # ---- stacker diagnosis
    st = read("stacker_fold*.csv")
    if st:
        write("stacker.csv", sorted(aggregate(st, ("proportion", "stacker")) +
                                    [dict(proportion=r["proportion"], stacker="steps_" + r["stacker"],
                                          mean_macro_f1=r["optimizer_steps"], sd_macro_f1="", folds=1)
                                     for r in st if r["fold"] == "0"],
                                    key=lambda r: (int(r["proportion"]), r["stacker"])))

    # ---- corrected four-method study
    cor = read("corrected_fold*.csv")
    if cor:
        agg = aggregate(cor, ("proportion", "method"))
        write("corrected_by_proportion.csv", sorted(agg, key=lambda r: (int(r["proportion"]), r["method"])))
        acc = aggregate([r for r in cor if r["proportion"] == "100"], ("method",), value="accuracy")
        write("corrected_accuracy_100.csv", acc)
        for m in ("embedding", "probability_fusion", "feature_fusion"):
            outputs[f"corrected_bootstrap_{m}_minus_tfidf"] = bootstrap(
                "corrected_preds_fold*.npz", "pred__p100_tfidf", f"pred__p100_{m}")
        corrected_curve: dict[str, dict[int, tuple[float, float]]] = {}
        for r in agg:
            corrected_curve.setdefault(r["method"], {})[int(r["proportion"])] = (r["mean_macro_f1"], r["sd_macro_f1"])
        # Per-class F1 at 100% for the corrected probes.
        f1 = {m: [] for m in METHODS}
        for path in sorted(WHY.glob("corrected_preds_fold*.npz")):
            d = np.load(path)
            for m in METHODS:
                if f"f1__p100_{m}" in d:
                    f1[m].append(d[f"f1__p100_{m}"])
        labels = json.loads(RESULTS.read_text(encoding="utf-8"))["label_space"]
        if all(f1.values()):
            write("corrected_per_class_100.csv", [
                {"cuisine": c, **{m: round(float(np.mean([v[k] for v in f1[m]])), 4) for m in METHODS}}
                for k, c in enumerate(labels)])
        if all(f1.values()):
            # Dumbbell: per-class Gemini - TF-IDF gap, preregistered (grey) -> corrected (orange).
            full = json.loads(RESULTS.read_text(encoding="utf-8"))
            pre = {m: np.mean([r["per_class_f1"] for r in full["rows"] if r["method"] == m and r["proportion"] == 100], axis=0)
                   for m in ("tfidf", "embedding")}
            support = np.sum([r["support"] for r in full["rows"] if r["method"] == "tfidf" and r["proportion"] == 100], axis=0)
            gap_pre = pre["embedding"] - pre["tfidf"]
            gap_cor = np.mean(f1["embedding"], axis=0) - np.mean(f1["tfidf"], axis=0)
            order = np.argsort(support)
            fig, ax = plt.subplots(figsize=(3.4, 3.6))
            ys = np.arange(len(order))
            for yv, k in zip(ys, order):
                ax.plot([gap_pre[k], gap_cor[k]], [yv, yv], color=GRID, lw=2, zorder=1)
            ax.scatter(gap_pre[order], ys, color="#8a8984", s=22, zorder=2, label="Preregistered (Adam, raw)")
            ax.scatter(gap_cor[order], ys, color=COLOR["embedding"], s=26, zorder=3, marker="s",
                       edgecolors="white", linewidths=0.6, label="Converged, standardised")
            ax.axvline(0, color=MUTED, lw=0.8)
            ax.set_yticks(ys)
            ax.set_yticklabels([f"{labels[k].replace('_', ' ').title().replace('Us', 'US')} ({support[k]:,})" for k in order],
                               fontsize=7)
            ax.set_xlabel("Per-class F1: Gemini − TF-IDF")
            ax.grid(axis="y", visible=False)
            ax.legend(loc="lower left", fontsize=7, bbox_to_anchor=(0.0, 1.0), ncol=1, borderaxespad=0.2)
            fig.tight_layout()
            save(fig, "per_class_gap")
        if len(corrected_curve) == 4 and all(len(v) == 8 for v in corrected_curve.values()):
            fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.7), sharey=True)
            curve_panel(axes[0], original_curve(), "(a) Preregistered probe (Adam, raw inputs)")
            curve_panel(axes[1], corrected_curve, "(b) Converged probe (L-BFGS, standardised)")
            axes[0].set_ylabel("Test macro-F1 (mean ± SD, 3 folds)")
            axes[1].legend(loc="lower right", ncol=1)
            fig.tight_layout()
            save(fig, "learning_curves_original_vs_corrected")

    # ---- E1 figure: ablation at 100% and 2%
    if cond:
        arms = [("tfidf_adam_original", "TF-IDF, Adam (prereg.)", "tfidf"),
                ("tfidf_lbfgs", "TF-IDF, L-BFGS", "tfidf"),
                ("embedding_adam_original", "Gemini raw, Adam (prereg.)", "embedding"),
                ("emb_raw_lbfgs", "Gemini raw, L-BFGS", "embedding"),
                ("emb_std_adam", "Gemini std., Adam", "embedding"),
                ("emb_std_lbfgs", "Gemini std., L-BFGS", "embedding")]
        agg = {(r["proportion"], r["arm"]): r for r in aggregate(cond, ("proportion", "arm"))}
        fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.3), sharey=True)
        for ax, p in zip(axes, ("2", "100")):
            ys = np.arange(len(arms))[::-1]
            for yv, (arm, label, col) in zip(ys, arms):
                r = agg[(p, arm)]
                ax.errorbar(r["mean_macro_f1"], yv, xerr=r["sd_macro_f1"], fmt=MARKER[col], color=COLOR[col],
                            markersize=6, capsize=2, markeredgecolor="white")
                span = 0.52 if p == "2" else 0.15
                ax.text(r["mean_macro_f1"] + r["sd_macro_f1"] + 0.02 * span, yv, f'{r["mean_macro_f1"]:.3f}',
                        va="center", fontsize=7.5, color=INK)
            ax.set_yticks(ys)
            ax.set_yticklabels([a[1] for a in arms])
            ax.set_title(f"{p}% training pool", color=INK, fontsize=9.5, loc="left")
            ax.set_xlabel("Test macro-F1")
            ax.grid(axis="y", visible=False)
        axes[0].set_xlim(0.1, 0.62)
        axes[1].set_xlim(0.6, 0.75)
        fig.tight_layout()
        save(fig, "why_conditioning")

    geo = WHY / "geometry.json"
    if geo.exists():
        outputs["geometry"] = json.loads(geo.read_text(encoding="utf-8"))
    SUMMARY.mkdir(parents=True, exist_ok=True)
    (SUMMARY / "headline.json").write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in outputs.items() if k != "geometry"}, indent=2))


if __name__ == "__main__":
    main()
