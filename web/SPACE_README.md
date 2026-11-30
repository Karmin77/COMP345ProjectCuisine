---
title: What's Cooking - Cuisine Classifier
emoji: 🍳
colorFrom: blue
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: TF-IDF vs frozen Gemini embeddings for 20 cuisines
---

# What's Cooking? Cuisine classifier

Static web demo for the COMP 345 term project *Frozen LLM Embeddings Need Not
Beat TF-IDF for Cuisine Classification from Ingredient Lists* (Ruoyu Gu, Rice
University, Fall 2026).

* **Try it**: type an ingredient list; the TF-IDF linear softmax model runs in
  the browser (JavaScript port of `inference.py`, checked against the Python
  model on 1,500 test recipes: identical top-1 predictions).
* **Held-out recipes**: precomputed predictions of all three models (TF-IDF,
  frozen `gemini-embedding-001`, feature fusion) on nine fold-0 test recipes.
  New text cannot be embedded here because that needs a Gemini API call.

Model weights and model card: [Karmin77/comp345-cuisine-linear-probes](https://huggingface.co/Karmin77/comp345-cuisine-linear-probes).
Code, report and results: [github.com/Karmin77/COMP345ProjectCuisine](https://github.com/Karmin77/COMP345ProjectCuisine).
Rebuild `model.json` and `examples.json` with `python scripts/export_web_model.py`.
