"""Print the core numerical results of the COMP 345 term project.

    python results.py

Ruoyu Gu (rg186) - "Frozen LLM Embeddings Need Not Beat TF-IDF for Cuisine
Classification from Ingredient Lists".

Everything printed here is read from small CSV/JSON files committed under
artifacts/ (standard library only, runs in about a second).  The files are
produced by the experiment scripts listed next to each table; no model is
trained and no API is called by this script.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PRE = ROOT / "artifacts" / "results" / "summary"
WHY = ROOT / "artifacts" / "why"
WHY_SUM = WHY / "summary"
DEEP = ROOT / "artifacts" / "deeper"
OTHER = ROOT / "artifacts" / "other_embeddings"
METHODS = ("tfidf", "embedding", "probability_fusion", "feature_fusion")
NAME = {"tfidf": "TF-IDF", "embedding": "Gemini embedding", "probability_fusion": "Probability fusion",
        "feature_fusion": "Feature fusion"}
PROPS = ("2", "5", "10", "20", "40", "60", "80", "100")


def rows(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"missing {path.relative_to(ROOT)} - see README 'Reproduce the results'")
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"missing {path.relative_to(ROOT)} - see README 'Reproduce the results'")
    return json.loads(path.read_text(encoding="utf-8"))


def title(text: str, source: str) -> None:
    print("\n" + "=" * 92)
    print(text)
    print(f"[source: {source}]")
    print("-" * 92)


def table(header: list[str], body: list[list[str]], widths: list[int] | None = None) -> None:
    widths = widths or [max(len(str(x)) for x in col) + 2 for col in zip(header, *body)]
    fmt = "".join(f"{{:<{w}}}" if i == 0 else f"{{:>{w}}}" for i, w in enumerate(widths))
    print(fmt.format(*header))
    for line in body:
        print(fmt.format(*line))


def ci(d: dict) -> str:
    return f"{d['difference']:+.4f}  [{d['ci_95_low']:+.4f}, {d['ci_95_high']:+.4f}]"


def main() -> None:
    print("COMP 345 term project - cuisine classification from ingredient lists")
    print("TF-IDF vs frozen gemini-embedding-001 (768-d) under the same linear softmax probe")

    # ------------------------------------------------------------------ 1
    head = load(PRE / "preregistered_headline.json")
    ds = head["dataset_summary"]
    curve = rows(PRE / "summary.csv")
    title("Table 1. Preregistered study: test results at 100% training (3 outer folds)",
          "scripts/run_project.py run-experiment -> artifacts/results/summary/summary.csv")
    print(f"Data: {ds['recipes']:,} labelled recipes, {ds['groups']:,} ingredient-list groups, 20 cuisines; "
          "group-aware 3-fold CV")
    body = []
    for m in METHODS:
        r = next(x for x in curve if x["method"] == m and x["proportion"] == "100")
        folds = ", ".join(f"{v:.4f}" for v in head["macro_f1_100_by_fold"][m])
        body.append([NAME[m], f"{float(r['mean_macro_f1']):.4f}", f"{float(r['std_macro_f1']):.4f}",
                     f"{head['accuracy_100'][m]:.4f}", folds])
    table(["Method", "Macro-F1", "Fold SD", "Accuracy", "Fold macro-F1"], body)
    print("\nPaired group bootstrap (2,000 replicates), macro-F1 difference [95% CI]:")
    print(f"  {'Gemini - TF-IDF (primary, preregistered):':<46}{ci(head['primary_bootstrap_embedding_minus_tfidf'])}")
    for m in ("probability_fusion", "feature_fusion"):
        print(f"  {NAME[m] + ' - TF-IDF (supplementary):':<46}{ci(head['fusion_bootstrap_vs_tfidf'][m])}")
    print("  -> hypothesis (Gemini does not beat TF-IDF by >= 0.02) is supported.")

    # ------------------------------------------------------------------ 2
    title("Table 2. Preregistered learning curve: mean test macro-F1 by training-pool proportion",
          "artifacts/results/summary/summary.csv")
    body = [[NAME[m]] + [f"{float(next(x for x in curve if x['method'] == m and x['proportion'] == p)['mean_macro_f1']):.3f}"
                         for p in PROPS] for m in METHODS]
    table(["Method"] + [f"{p}%" for p in PROPS], body, [22] + [8] * 8)

    # ------------------------------------------------------------------ 3
    cond = rows(WHY_SUM / "conditioning_by_proportion.csv")
    arms = [("tfidf_adam_original", "TF-IDF, Adam (prereg.)"), ("tfidf_lbfgs", "TF-IDF, L-BFGS"),
            ("embedding_adam_original", "Gemini raw, Adam (prereg.)"), ("emb_raw_lbfgs", "Gemini raw, L-BFGS"),
            ("emb_std_adam", "Gemini standardised, Adam"), ("emb_std_lbfgs", "Gemini standardised, L-BFGS")]
    title("Table 3. WHY (E1): same linear softmax model, vary input scaling and optimiser - mean macro-F1",
          "scripts/why_embeddings.py conditioning -> artifacts/why/summary/conditioning_by_proportion.csv")
    body = []
    for arm, label in arms:
        body.append([label] + [f"{float(next(x for x in cond if x['arm'] == arm and x['proportion'] == p)['mean_macro_f1']):.3f}"
                               for p in PROPS])
    table(["Probe"] + [f"{p}%" for p in PROPS], body, [30] + [8] * 8)
    why = load(WHY_SUM / "headline.json")
    print("\nPaired group bootstrap at 100%, both probes converged (L-BFGS):")
    print(f"  Gemini raw          - TF-IDF: {ci(why['e1_bootstrap_emb_raw_minus_tfidf_lbfgs'])}")
    print(f"  Gemini standardised - TF-IDF: {ci(why['e1_bootstrap_emb_std_minus_tfidf_lbfgs'])}")

    # ------------------------------------------------------------------ 4
    g = why["geometry"]
    title("Table 4. WHY (E2): geometry of the two representations (all 39,774 recipes)",
          "scripts/why_embeddings.py geometry -> artifacts/why/geometry.json")
    gr, gc, tf = g["gemini_raw"], g["gemini_centred"], g["tfidf_unigram"]
    table(["Statistic", "Gemini raw", "Gemini centred", "TF-IDF"], [
        ["Mean row norm", f"{gr['row_norm_mean']:.3f}", "-", "1.000"],
        ["Mean per-dimension SD", f"{gr['per_dim_std_mean']:.4f}", "-", "-"],
        ["Share of energy in the mean vector", f"{gr['mean_vector_energy_share']:.3f}", "0", "-"],
        ["Cosine, random pairs", f"{gr['mean_cos_random']:.3f}", f"{gc['mean_cos_random']:.3f}", f"{tf['mean_cos_random']:.3f}"],
        ["Cosine, same cuisine", f"{gr['mean_cos_same_class']:.3f}", f"{gc['mean_cos_same_class']:.3f}", f"{tf['mean_cos_same_class']:.3f}"],
        ["Cosine, different cuisine", f"{gr['mean_cos_diff_class']:.3f}", f"{gc['mean_cos_diff_class']:.3f}", f"{tf['mean_cos_diff_class']:.3f}"],
        ["Effective dimension (participation ratio)", f"{gr['participation_ratio']:.1f}", "-", f"{tf['participation_ratio_top768']:.1f}"],
    ], [44, 14, 16, 12])

    # ------------------------------------------------------------------ 5
    dims = rows(WHY_SUM / "dims.csv")
    title("Table 5. WHY (E3): compression - converged probe on k dimensions, 100% training, mean macro-F1",
          "scripts/why_embeddings.py dims -> artifacts/why/summary/dims.csv")
    ks = sorted({int(r["dims"]) for r in dims})
    body = [[label] + [f"{float(next(r for r in dims if r['representation'] == rep and int(r['dims']) == k)['mean_macro_f1']):.3f}"
                       for k in ks] for rep, label in (("gemini_prefix", "Gemini, first k dims"), ("tfidf_svd", "TF-IDF -> SVD k"))]
    table(["Representation"] + [f"k={k}" for k in ks], body, [22] + [8] * len(ks))

    # ------------------------------------------------------------------ 6
    nl = rows(WHY_SUM / "nonlinear.csv")
    title("Table 6. WHY (E4): non-linear read-outs at 100% training - mean macro-F1",
          "scripts/why_embeddings.py nonlinear -> artifacts/why/summary/nonlinear.csv")
    lin = {"gemini_std": float(next(x for x in cond if x["arm"] == "emb_std_lbfgs" and x["proportion"] == "100")["mean_macro_f1"]),
           "tfidf": float(next(x for x in cond if x["arm"] == "tfidf_lbfgs" and x["proportion"] == "100")["mean_macro_f1"])}
    body = []
    for rep, label in (("tfidf", "TF-IDF"), ("gemini_std", "Gemini (standardised)")):
        get = lambda probe: float(next(r for r in nl if r["representation"] == rep and r["probe"] == probe)["mean_macro_f1"])  # noqa: E731
        body.append([label, f"{get('knn_cosine'):.3f}", f"{lin[rep]:.3f}", f"{get('mlp_512'):.3f}"])
    table(["Representation", "kNN (cosine)", "Linear (L-BFGS)", "MLP (512 hidden)"], body, [24, 14, 17, 18])

    # ------------------------------------------------------------------ 7
    ing = rows(WHY / "ingredient_recovery_by_frequency.csv")
    title("Table 7. WHY (E5): can a linear read-out tell WHICH ingredients are present? (fold 0, test AP)",
          "scripts/why_embeddings.py ingredients -> artifacts/why/ingredient_recovery_by_frequency.csv")
    table(["Ingredient frequency (train)", "# ingredients", "AP Gemini", "AP TF-IDF"],
          [[r["train_count_bin"].replace("-max", "+"), r["ingredients"], f"{float(r['mean_ap_gemini']):.3f}",
            f"{float(r['mean_ap_tfidf']):.3f}"] for r in ing], [30, 15, 12, 12])
    diag = rows(WHY / "diagnostic_ingredients_by_class.csv")
    worst = sorted(diag, key=lambda r: float(r["mean_ap_gemini"]))[:5]
    print("\nCuisines whose signature ingredients Gemini recovers worst (mean AP of top-10 signature ingredients):")
    for r in worst:
        print(f"  {r['cuisine']:<13} AP Gemini {float(r['mean_ap_gemini']):.3f} vs TF-IDF {float(r['mean_ap_tfidf']):.3f}"
              f"   e.g. {r['diagnostic_ingredients']}")

    # ------------------------------------------------------------------ 8
    st = rows(WHY_SUM / "stacker.csv")
    title("Table 8. Probability-fusion low-data collapse: same OOF inputs, two stackers - mean macro-F1",
          "scripts/fusion_diagnosis.py stacker -> artifacts/why/summary/stacker.csv")
    body = []
    for p in ("2", "5", "10", "20"):
        get = lambda k: next(r for r in st if r["proportion"] == p and r["stacker"] == k)["mean_macro_f1"]  # noqa: E731
        body.append([f"{p}%", f"{float(get('adam_stacker_replicated')):.3f}", get("steps_adam_stacker_replicated"),
                     f"{float(get('lbfgs_stacker_logprob')):.3f}"])
    table(["Training pool", "Adam (prereg., replicated)", "Adam steps", "L-BFGS (converged)"], body, [16, 28, 12, 20])

    # ------------------------------------------------------------------ 9
    cor = rows(WHY_SUM / "corrected_by_proportion.csv")
    acc = {r["method"]: float(r["mean_accuracy"]) for r in rows(WHY_SUM / "corrected_accuracy_100.csv")}
    title("Table 9. Corrected study: all four methods with converged probes - mean test macro-F1",
          "scripts/fusion_diagnosis.py corrected -> artifacts/why/summary/corrected_by_proportion.csv")
    body = [[NAME[m]] + [f"{float(next(x for x in cor if x['method'] == m and x['proportion'] == p)['mean_macro_f1']):.3f}"
                         for p in PROPS] + [f"{acc[m]:.3f}"] for m in METHODS]
    table(["Method"] + [f"{p}%" for p in PROPS] + ["Acc@100"], body, [22] + [8] * 8 + [9])
    print("\nPaired group bootstrap at 100% (corrected), difference vs TF-IDF [95% CI]:")
    for m in ("embedding", "probability_fusion", "feature_fusion"):
        print(f"  {NAME[m]:<19} {ci(why[f'corrected_bootstrap_{m}_minus_tfidf'])}")

    # ------------------------------------------------------------------ 10
    exp = rows(DEEP / "oov_exposure.csv")
    rar = rows(DEEP / "rarity_accuracy.csv")
    title("Table 10. DEEPER (A1): Gemini's lead comes from ingredients the classifier has little evidence about",
          "scripts/deeper_analysis.py oov -> artifacts/deeper/oov_exposure.csv, rarity_accuracy.csv")
    print("Test recipes containing an ingredient never seen in the training subset (corrected study):")
    print("  " + "  ".join(f"{r['proportion']}%: {float(r['recipes_with_unseen_ingredient']):.0%}" for r in exp))
    print("\nAccuracy gap, Gemini - TF-IDF (points), by training count of the recipe's rarest ingredient:")
    bins = ["0 (unseen)", "1-4", "5-19", "20-99", ">= 100"]
    body = []
    for p in ("10", "20", "100"):
        line = [f"{p}% training"]
        for b in bins:
            r = next((x for x in rar if x["proportion"] == p and x["rarest_ingredient_train_count"] == b), None)
            line.append("-" if r is None or int(r["recipes"]) < 200 else f"{float(r['gemini_minus_tfidf']) * 100:+.1f}")
        body.append(line)
    table(["Training size", "unseen", "1-4", "5-19", "20-99", "100+"], body, [16, 10, 10, 10, 10, 10])

    # ------------------------------------------------------------------ 11
    deep = load(DEEP / "variance_about_cuisine.json")
    axes = rows(DEEP / "gemini_principal_axes.csv")
    title("Table 11. DEEPER (A2): what Gemini's geometry encodes - cuisine AND dish type",
          "scripts/deeper_analysis.py axes -> artifacts/deeper/*.csv, variance_about_cuisine.json")
    print("Top principal axes of the centred Gemini embedding (eta2 = share of the axis explained by cuisine):")
    for r in axes[:4]:
        print(f"  PC{r['axis']}  var {float(r['variance_share']):.1%}  eta2 {float(r['cuisine_eta2']):.2f}   "
              f"+ {r['positive_end_ingredients'].split('; ')[0]}, {r['positive_end_ingredients'].split('; ')[1]}  vs  "
              f"- {r['negative_end_ingredients'].split('; ')[0]}, {r['negative_end_ingredients'].split('; ')[1]}")
    t10 = deep["top10_axes"]
    print(f"  Top-10 axes: {t10['axes_with_cuisine_eta2_below_0.15']} of 10 have cuisine eta2 < 0.15 "
          f"(variance-weighted eta2 {t10['variance_weighted_cuisine_eta2']:.2f})")
    print(f"Variance explained by cuisine overall: Gemini {deep['gemini_centred']:.3f} vs TF-IDF (SVD-768) "
          f"{deep['tfidf_svd768']:.3f}")
    ca = deep["cluster_accuracy"]
    mixed = ca["mixed_clusters(>=5 cuisines over 5%)"]
    pure = ca["pure_clusters(<=2 cuisines over 5%)"]
    print("\n20 k-means clusters of Gemini vectors, accuracy of the corrected probes inside each cluster:")
    table(["Cluster type", "Clusters", "Recipes", "Acc TF-IDF", "Acc Gemini"], [
        ["cuisine-mixed (>= 5 cuisines)", str(mixed["clusters"]), f"{mixed['recipes']:,}",
         f"{mixed['acc_tfidf']:.3f}", f"{mixed['acc_gemini']:.3f}"],
        ["near-pure (<= 2 cuisines)", str(pure["clusters"]), f"{pure['recipes']:,}",
         f"{pure['acc_tfidf']:.3f}", f"{pure['acc_gemini']:.3f}"]], [32, 10, 10, 12, 12])
    rho = ca["spearman_majority_share_vs_acc_gemini"]
    print(f"  Spearman(cluster purity, Gemini accuracy) = {rho[0]:.2f} (p = {rho[1]:.4f})")

    # ------------------------------------------------------------------ 12
    oth = rows(OTHER / "summary.csv")
    osum = load(OTHER / "summary.json")
    title("Table 12. GENERALISATION: E1 repeated with three open-source embedders - mean macro-F1",
          "scripts/other_embeddings.py -> artifacts/other_embeddings/summary.csv, summary.json")
    print("Each cell: preregistered Adam protocol -> standardised + converged (L-BFGS).")
    names = [("tfidf", "TF-IDF"), ("gemini", "Gemini (768)"), ("e5", "E5-base (768)"), ("bge", "BGE-base (768)"),
             ("minilm", "MiniLM (384)")]
    body = []
    for key, label in names:
        cells = []
        for p in ("2", "20", "100"):
            get = lambda arm: float(next(r for r in oth if r["model"] == key and r["proportion"] == p  # noqa: E731
                                         and r["arm"] == arm)["mean_macro_f1"])
            after = get("raw_lbfgs") if key == "tfidf" else get("std_lbfgs")
            cells.append(f"{get('raw_adam_prereg'):.3f} -> {after:.3f}")
        share = "-" if key in ("tfidf",) else (
            f"{osum['geometry'][key]['mean_vector_energy_share']:.2f}" if key != "gemini"
            else f"{why['geometry']['gemini_raw']['mean_vector_energy_share']:.2f}")
        body.append([label, share] + cells)
    table(["Representation", "Mean-dir.", "2%", "20%", "100%"], body, [17, 11, 18, 18, 18])
    print("\nConverged embedding minus converged TF-IDF at 100% (paired group bootstrap):")
    print(f"  {'Gemini':<10}{ci(why['e1_bootstrap_emb_std_minus_tfidf_lbfgs'])}")
    for key, label in (("e5", "E5"), ("bge", "BGE"), ("minilm", "MiniLM")):
        print(f"  {label:<10}{ci(osum['bootstrap_std_lbfgs_minus_tfidf_lbfgs_100'][key])}")
    print("  -> the probing pitfall is general; rivalling TF-IDF after correction was seen only for Gemini.")

    # ------------------------------------------------------------------ 13
    rep = rows(ROOT / "artifacts" / "replication" / "summary.csv")
    rsum = load(ROOT / "artifacts" / "replication" / "summary.json")
    title("Table 13. REPLICATION on an independent split (seed 2027, fixed in advance) - mean macro-F1",
          "scripts/replication.py -> artifacts/replication/summary.csv, summary.json")
    get = lambda p, arm: float(next(r for r in rep if r["proportion"] == p and r["arm"] == arm)["mean_macro_f1"])  # noqa: E731
    body = []
    for arm, label in (("tfidf_lbfgs", "TF-IDF, converged"), ("gemini_raw_adam_prereg", "Gemini, preregistered Adam"),
                       ("gemini_std_lbfgs", "Gemini, standardised + converged")):
        body.append([label] + [f"{get(p, arm):.3f}" for p in ("2", "20", "100")])
    table(["Probe", "2%", "20%", "100%"], body, [34, 9, 9, 9])
    print("\nConverged Gemini minus converged TF-IDF (paired group bootstrap):")
    for p in ("2", "20", "100"):
        print(f"  {p + '%':<6}{ci(rsum['bootstrap_gemini_std_minus_tfidf'][p])}")
    for claim, ok in rsum["claims_replicated"].items():
        print(f"  {claim}: {'replicated' if ok else 'NOT replicated'}")
    print("\nDone. Figures: report/figures/; full report: report/final_report.pdf")


if __name__ == "__main__":
    main()
