"""Live inference demo: predict the cuisine of a recipe from its ingredients.

Examples (run from the repository root):

    python predict.py --ingredients "fish sauce, lime juice, rice vinegar, sugar, garlic, hot chili"
    python predict.py --recipe-id 2145          # a held-out fold-0 test recipe, all three models
    python predict.py --random 3                # three random held-out recipes

TF-IDF runs fully offline.  For a typed-in ingredient list the Gemini and
fusion models need the same Gemini embedding that training used; they are
shown when GEMINI_API_KEY is set and skipped otherwise.  ``--recipe-id`` and
``--random`` use the cached embeddings of fold-0 test recipes, which the
models never saw during training or model selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from comp345.inference import CuisineModel, embed_with_gemini, normalise, serialise  # noqa: E402

MODEL = ROOT / "models" / "cuisine_linear_probes.npz"
TEST_EMB = ROOT / "models" / "fold0_test_embeddings.npz"
DATA = ROOT / "data" / "whats-cooking" / "train.json"
NAMES = {"tfidf": "TF-IDF", "embedding": "Gemini embedding", "feature_fusion": "Feature fusion"}


def bar(p: float, width: int = 24) -> str:
    return "#" * round(p * width) + "." * (width - round(p * width))


def show(model: CuisineModel, ingredients: list[str], embedding: np.ndarray | None, truth: str | None = None) -> None:
    text = serialise(ingredients)
    print("\nIngredients:", ", ".join(normalise(ingredients)))
    if truth:
        print("True cuisine:", truth)
    probs = model.predict_proba([text], embedding)
    for method in ("tfidf", "embedding", "feature_fusion"):
        if method not in probs:
            print(f"  {NAMES[method]:<17} (needs a Gemini embedding: set GEMINI_API_KEY)")
            continue
        top = model.top_k(probs[method][0], 3)
        mark = "" if truth is None else ("  correct" if top[0][0] == truth else "  wrong")
        print(f"  {NAMES[method]:<17} -> {top[0][0]:<13} {top[0][1]:6.1%} {bar(top[0][1])}{mark}")
        for label, p in top[1:]:
            print(f"  {'':<17}    {label:<13} {p:6.1%} {bar(p)}")
    top_label = model.top_k(probs["tfidf"][0], 1)[0][0]
    evidence = ", ".join(f"{t} (+{v:.2f})" for t, v in model.explain_tfidf(text, top_label, 4))
    print(f"  TF-IDF evidence for '{top_label}': {evidence}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ingredients", help="comma-separated ingredient list")
    group.add_argument("--recipe-id", type=int, help="id of a held-out fold-0 test recipe")
    group.add_argument("--random", type=int, metavar="N", help="N random held-out recipes")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    model = CuisineModel.load(MODEL)
    print(f"Loaded {MODEL.name}: {len(model.labels)} cuisines, trained on {model.meta['trained_on']}")
    scores = model.meta["fold0_test_scores"]
    print("Held-out fold-0 macro-F1: " + ", ".join(f"{NAMES[m]} {s['macro_f1']:.3f}" for m, s in scores.items()))

    if args.ingredients:
        items = [s for s in args.ingredients.split(",") if s.strip()]
        embedding = embed_with_gemini([serialise(items)])
        show(model, items, embedding)
        return 0

    if not DATA.exists():
        print(f"\n{DATA.relative_to(ROOT)} is missing. Download train.json from "
              "https://www.kaggle.com/c/whats-cooking to use --recipe-id/--random, "
              "or try --ingredients, which works offline.")
        return 1
    cache = np.load(TEST_EMB)
    ids = cache["recipe_ids"]
    recipes = {int(r["id"]): r for r in json.loads(DATA.read_text(encoding="utf-8"))}
    if args.recipe_id is not None:
        hits = np.flatnonzero(ids == args.recipe_id)
        if not len(hits):
            print(f"Recipe {args.recipe_id} is not a fold-0 test recipe (it was used for training); "
                  "showing TF-IDF only to avoid an in-sample Gemini prediction.")
            r = recipes[args.recipe_id]
            show(model, r["ingredients"], None, r["cuisine"])
            return 0
        chosen = [int(hits[0])]
    else:
        chosen = list(np.random.default_rng(args.seed).choice(len(ids), size=args.random, replace=False))
    for k in chosen:
        r = recipes[int(ids[k])]
        print(f"\n--- recipe {int(ids[k])} (held out) ---", end="")
        show(model, r["ingredients"], cache["vectors"][k].astype(np.float32), r["cuisine"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
