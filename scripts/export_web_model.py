"""Export the TF-IDF probe and a few held-out examples for the static web app (web/).

Hugging Face hosts static Spaces for free, so the web app runs the TF-IDF model
in the browser (JavaScript) and shows precomputed predictions of all three models
on a handful of held-out fold-0 test recipes (the kind of examples already quoted
in the report).  The full Kaggle data and the Gemini cache are not redistributed.

    python scripts/export_web_model.py                 # writes web/model.json, web/examples.json
    python scripts/export_web_model.py --parity out.json   # also dumps Python TF-IDF probabilities
                                                           # for 1,500 test recipes (JS parity check)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from comp345.inference import CuisineModel, normalise, serialise  # noqa: E402

WEB = ROOT / "web"
SHOWCASE_ID = 12585  # the recipe used in the live demo


def r(x: np.ndarray, nd: int = 5) -> list:
    return np.round(x.astype(np.float64), nd).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parity", type=Path, default=None)
    args = parser.parse_args()

    model = CuisineModel.load(ROOT / "models" / "cuisine_linear_probes.npz")
    terms = sorted(model.vocabulary, key=model.vocabulary.get)
    w, b = model.weights["tfidf"]
    scores = model.meta["fold0_test_scores"]
    WEB.mkdir(exist_ok=True)
    (WEB / "model.json").write_text(json.dumps({
        "labels": model.labels,
        "vocab": terms,
        "idf": r(model.idf, 6),
        "W": r(w, 5),
        "b": r(b, 6),
        "scores": {m: {k: round(float(v), 4) for k, v in s.items()} for m, s in scores.items()},
    }, separators=(",", ":")), encoding="utf-8")

    cache = np.load(ROOT / "models" / "fold0_test_embeddings.npz")
    ids, vecs = cache["recipe_ids"], cache["vectors"].astype(np.float32)
    recipes = {int(x["id"]): x for x in json.loads((ROOT / "data" / "whats-cooking" / "train.json").read_text(encoding="utf-8"))}
    texts = [serialise(recipes[int(i)]["ingredients"]) for i in ids]
    truth = np.array([model.labels.index(recipes[int(i)]["cuisine"]) for i in ids])
    probs = model.predict_proba(texts, vecs)
    pred = {m: p.argmax(1) for m, p in probs.items()}
    n_ing = np.array([len(recipes[int(i)]["ingredients"]) for i in ids])
    ok = {m: pred[m] == truth for m in pred}
    short = (n_ing >= 4) & (n_ing <= 9)

    def pick(mask: np.ndarray, key: np.ndarray, k: int, used: set[int]) -> list[int]:
        chosen, seen = [], set()
        for j in np.argsort(-key):
            if not mask[j] or truth[j] in seen or int(ids[j]) in used:
                continue
            chosen.append(int(j)); seen.add(truth[j]); used.add(int(ids[j]))
            if len(chosen) == k:
                break
        return chosen

    used = {SHOWCASE_ID}
    showcase = [int(np.where(ids == SHOWCASE_ID)[0][0])]
    conf = {m: probs[m].max(1) for m in probs}
    groups = [
        ("Gemini right, TF-IDF wrong", showcase + pick(short & ok["embedding"] & ~ok["tfidf"], conf["embedding"], 3, used)),
        ("TF-IDF right, Gemini wrong", pick(short & ok["tfidf"] & ~ok["embedding"], conf["tfidf"], 2, used)),
        ("All three right", pick(short & ok["tfidf"] & ok["embedding"] & ok["feature_fusion"], conf["feature_fusion"], 2, used)),
        ("All three wrong", pick(short & ~ok["tfidf"] & ~ok["embedding"] & ~ok["feature_fusion"], conf["feature_fusion"], 1, used)),
    ]
    examples = []
    for group, rows in groups:
        for j in rows:
            top = model.labels[int(pred["tfidf"][j])]
            examples.append({
                "group": group,
                "id": int(ids[j]),
                "ingredients": normalise(recipes[int(ids[j])]["ingredients"]),
                "truth": model.labels[int(truth[j])],
                "probs": {m: r(probs[m][j], 4) for m in ("tfidf", "embedding", "feature_fusion")},
                "evidence": [[t, round(v, 3)] for t, v in model.explain_tfidf(texts[j], top, 4)],
            })
    (WEB / "examples.json").write_text(json.dumps(examples, indent=1), encoding="utf-8")

    # How often the TF-IDF model is right at each confidence level (fold-0 test set),
    # so the page can say what a given top probability means in practice.
    p_tf = probs["tfidf"]
    conf_tf, ok_tf = p_tf.max(1), p_tf.argmax(1) == truth
    edges = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0001]
    calibration = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf_tf >= lo) & (conf_tf < hi)
        calibration.append({"lo": lo, "hi": min(hi, 1.0), "share": round(float(s.mean()), 4),
                            "accuracy": round(float(ok_tf[s].mean()), 4)})
    data = json.loads((WEB / "model.json").read_text(encoding="utf-8"))
    data["calibration"] = calibration
    data["n_test"] = int(len(ids))
    (WEB / "model.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {WEB / 'model.json'} ({(WEB / 'model.json').stat().st_size / 1e3:.0f} kB) and {len(examples)} examples")

    if args.parity:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(ids), 1500, replace=False)
        args.parity.write_text(json.dumps([{"text": texts[j], "p": probs["tfidf"][j].tolist()} for j in sel]), encoding="utf-8")
        print(f"wrote parity set {args.parity}")


if __name__ == "__main__":
    main()
