"""What's Cooking? - interactive cuisine classifier (Gradio web app).

Run locally from the repository root:

    pip install -r app/requirements.txt
    python app/app.py                 # opens http://127.0.0.1:7860

The same file is the entry point of the Hugging Face Space.  TF-IDF runs
offline.  The Gemini and feature-fusion models need a Gemini embedding of the
typed-in list, so they appear only when a GEMINI_API_KEY secret is configured;
the "held-out recipe" tab works without a key because it uses cached
embeddings of outer-fold-0 test recipes that the models never saw.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import gradio as gr
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "src").exists() else HERE
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from comp345.inference import CuisineModel, embed_with_gemini, normalise, serialise  # noqa: E402

MODEL_PATH = next(p for p in (ROOT / "models" / "cuisine_linear_probes.npz", HERE / "cuisine_linear_probes.npz") if p.exists())
model = CuisineModel.load(MODEL_PATH)
NAMES = {"tfidf": "TF-IDF (offline)", "embedding": "Gemini embedding", "feature_fusion": "Feature fusion (best)"}
PRETTY = {c: c.replace("_", " ").title().replace("Us", "US") for c in model.labels}

held_out = None
for candidate in (ROOT / "models" / "fold0_test_embeddings.npz", HERE / "fold0_test_embeddings.npz"):
    if candidate.exists():
        held_out = np.load(candidate)
        break
recipes_path = next((p for p in (ROOT / "data" / "whats-cooking" / "train.json", HERE / "heldout_recipes.json") if p.exists()), None)
recipes = {int(r["id"]): r for r in json.loads(recipes_path.read_text(encoding="utf-8"))} if recipes_path else {}

EXAMPLES = [
    "fish sauce, lime juice, rice vinegar, sugar, garlic cloves, hot chili",
    "garam masala, ground turmeric, ginger, onions, tomatoes, cilantro, basmati rice",
    "tortillas, black beans, salsa, cheddar cheese, sour cream, avocado, cumin",
    "soy sauce, sesame oil, gochujang, kimchi, scallions, rice",
    "potatoes, cabbage, butter, milk, scallions, salt",
    "white vinegar, pearl onions, cucumber, ground ginger, flour, ground turmeric, cauliflower, mustard powder",
]


def _labels(p: np.ndarray) -> dict[str, float]:
    return {PRETTY[c]: float(v) for c, v in zip(model.labels, p)}


def _evidence(text: str, probs: np.ndarray) -> str:
    top = model.labels[int(np.argmax(probs))]
    items = model.explain_tfidf(text, top, 6)
    if not items:
        return "_No known ingredient words - try a longer list._"
    words = ", ".join(f"**{t}** (+{v:.2f})" for t, v in items)
    return f"TF-IDF evidence for **{PRETTY[top]}**: {words}"


def predict_text(ingredients: str):
    items = [s for s in ingredients.replace("\n", ",").split(",") if s.strip()]
    if not items:
        return {}, {}, {}, "Enter a comma-separated ingredient list."
    text = serialise(items)
    emb = None
    note = ""
    try:
        emb = embed_with_gemini([text])
    except Exception as exc:  # network/quota problems should not break the offline model
        note = f"\n\n_Gemini call failed ({type(exc).__name__}); showing TF-IDF only._"
    probs = model.predict_proba([text], emb)
    if emb is None and not note:
        note = "\n\n_Gemini and fusion need a GEMINI_API_KEY; use the held-out tab to see them offline._"
    return (_labels(probs["tfidf"][0]),
            _labels(probs["embedding"][0]) if "embedding" in probs else {},
            _labels(probs["feature_fusion"][0]) if "feature_fusion" in probs else {},
            _evidence(text, probs["tfidf"][0]) + note)


def predict_held_out(seed: float | None = None):
    if held_out is None or not recipes:
        return "Held-out cache not available.", {}, {}, {}, ""
    rng = np.random.default_rng(None if seed is None else int(seed))
    k = int(rng.integers(len(held_out["recipe_ids"])))
    rid = int(held_out["recipe_ids"][k])
    r = recipes[rid]
    text = serialise(r["ingredients"])
    probs = model.predict_proba([text], held_out["vectors"][k].astype(np.float32))
    verdict = []
    for m in ("tfidf", "embedding", "feature_fusion"):
        guess = model.labels[int(np.argmax(probs[m][0]))]
        verdict.append(f"{NAMES[m]}: {PRETTY[guess]} {'✅' if guess == r['cuisine'] else '❌'}")
    header = (f"### Recipe {rid} - true cuisine: **{PRETTY[r['cuisine']]}**\n"
              f"{', '.join(normalise(r['ingredients']))}\n\n" + " · ".join(verdict))
    return (header, _labels(probs["tfidf"][0]), _labels(probs["embedding"][0]),
            _labels(probs["feature_fusion"][0]), _evidence(text, probs["tfidf"][0]))


scores = model.meta["fold0_test_scores"]
INTRO = f"""
# 🍳 What's Cooking? Frozen Gemini embeddings vs TF-IDF
Predict one of **20 cuisines** from an ingredient list. Three linear softmax models share one
training set (22,703 recipes, fold 0 of the COMP 345 study): **TF-IDF**, a frozen
**gemini-embedding-001** vector, and their **feature fusion**.
Held-out macro-F1 - TF-IDF **{scores['tfidf']['macro_f1']:.3f}**, Gemini **{scores['embedding']['macro_f1']:.3f}**,
fusion **{scores['feature_fusion']['macro_f1']:.3f}**.
"""

with gr.Blocks(title="What's Cooking? Cuisine classifier", theme=gr.themes.Soft()) as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Type ingredients"):
        box = gr.Textbox(label="Ingredients (comma-separated)", lines=2, value=EXAMPLES[0])
        go = gr.Button("Predict cuisine", variant="primary")
        with gr.Row():
            out_tf = gr.Label(num_top_classes=3, label=NAMES["tfidf"])
            out_em = gr.Label(num_top_classes=3, label=NAMES["embedding"])
            out_ff = gr.Label(num_top_classes=3, label=NAMES["feature_fusion"])
        why = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=box)
        go.click(predict_text, inputs=box, outputs=[out_tf, out_em, out_ff, why])
        box.submit(predict_text, inputs=box, outputs=[out_tf, out_em, out_ff, why])
    # The held-out tab needs the Kaggle recipes, which are not redistributed with the Space.
    with gr.Tab("Random held-out recipe (all models, offline)", visible=held_out is not None and bool(recipes)):
        roll = gr.Button("🎲 Draw a held-out recipe", variant="primary")
        head = gr.Markdown()
        with gr.Row():
            h_tf = gr.Label(num_top_classes=3, label=NAMES["tfidf"])
            h_em = gr.Label(num_top_classes=3, label=NAMES["embedding"])
            h_ff = gr.Label(num_top_classes=3, label=NAMES["feature_fusion"])
        h_why = gr.Markdown()
        roll.click(lambda: predict_held_out(None), outputs=[head, h_tf, h_em, h_ff, h_why])
    gr.Markdown("Code, report and results: [github.com/Karmin77/COMP345ProjectCuisine]"
                "(https://github.com/Karmin77/COMP345ProjectCuisine) - COMP 345 term project (Ruoyu Gu). "
                "Models: cuisine_linear_probes.npz (NumPy arrays, no pickles).")

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"))
