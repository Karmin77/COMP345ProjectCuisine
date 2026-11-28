---
title: What's Cooking - Cuisine Classifier
emoji: 🍳
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: mit
short_description: TF-IDF vs frozen Gemini embeddings for 20 cuisines
---

# What's Cooking? Cuisine classifier

Type an ingredient list and three linear softmax models from the COMP 345 term
project predict one of 20 cuisines: TF-IDF, a frozen `gemini-embedding-001`
vector, and their feature fusion. TF-IDF runs offline; add a `GEMINI_API_KEY`
secret in the Space settings to enable the Gemini and fusion models for typed
input. See the model card for training data, metrics, and limitations.
