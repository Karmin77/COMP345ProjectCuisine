"""Portable inference bundle for the live demo, results card, and web app.

The bundle is a single ``.npz`` file holding plain arrays (no pickles), so it
loads with NumPy alone.  It contains three converged linear softmax models
trained on the outer-fold-0 training pool:

* ``tfidf``           - word-unigram TF-IDF -> linear softmax
* ``embedding``       - standardised Gemini embedding -> linear softmax
* ``feature_fusion``  - [TF-IDF | alpha * standardised Gemini / sqrt(768)] -> linear softmax

The TF-IDF transform is re-implemented here (raw term counts x smoothed IDF,
then L2 row normalisation, identical to scikit-learn's defaults) so inference
does not need scikit-learn.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from typing import Iterable, Sequence

import numpy as np

TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")
_WHITESPACE = re.compile(r"\s+")


def normalise(ingredients: Iterable[str]) -> list[str]:
    """The project's shared surface normalisation: lowercase, trim, collapse spaces, sort."""

    cleaned = [_WHITESPACE.sub(" ", item.strip().lower()) for item in ingredients]
    return sorted(item for item in cleaned if item)


def serialise(ingredients: Iterable[str]) -> str:
    return "\n".join(normalise(ingredients))


@dataclass
class CuisineModel:
    labels: list[str]
    vocabulary: dict[str, int]
    idf: np.ndarray
    emb_mean: np.ndarray
    emb_std: np.ndarray
    alpha: float
    weights: dict[str, tuple[np.ndarray, np.ndarray]]
    meta: dict

    # ------------------------------------------------------------ I/O
    @classmethod
    def load(cls, path: str | Path) -> "CuisineModel":
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta"].item()))
            vocab_terms = [str(t) for t in d["vocab_terms"]]
            weights = {m: (d[f"W_{m}"].astype(np.float32), d[f"b_{m}"].astype(np.float32))
                       for m in ("tfidf", "embedding", "feature_fusion")}
            return cls(
                labels=list(meta["labels"]),
                vocabulary={t: i for i, t in enumerate(vocab_terms)},
                idf=d["idf"].astype(np.float32),
                emb_mean=d["emb_mean"].astype(np.float32),
                emb_std=d["emb_std"].astype(np.float32),
                alpha=float(meta["alpha"]),
                weights=weights,
                meta=meta,
            )

    def save(self, path: str | Path) -> None:
        terms = sorted(self.vocabulary, key=self.vocabulary.get)
        arrays = {f"W_{m}": w for m, (w, _) in self.weights.items()}
        arrays.update({f"b_{m}": b for m, (_, b) in self.weights.items()})
        np.savez_compressed(path, meta=np.asarray(json.dumps(self.meta)), vocab_terms=np.asarray(terms),
                            idf=self.idf, emb_mean=self.emb_mean, emb_std=self.emb_std, **arrays)

    # ------------------------------------------------------------ features
    def tfidf(self, serialised: Sequence[str]) -> np.ndarray:
        x = np.zeros((len(serialised), len(self.vocabulary)), dtype=np.float32)
        for r, doc in enumerate(serialised):
            for ingredient in doc.split("\n"):
                for token in TOKEN_PATTERN.findall(ingredient):
                    k = self.vocabulary.get(token)
                    if k is not None:
                        x[r, k] += 1.0
        x *= self.idf
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(norms, 1e-12)

    def standardise(self, embeddings: np.ndarray) -> np.ndarray:
        return ((np.asarray(embeddings, dtype=np.float32) - self.emb_mean) / self.emb_std).astype(np.float32)

    def fused(self, tfidf: np.ndarray, emb_std: np.ndarray) -> np.ndarray:
        return np.concatenate((tfidf, emb_std * (self.alpha / math.sqrt(emb_std.shape[1]))), axis=1)

    # ------------------------------------------------------------ prediction
    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    def _proba(self, method: str, x: np.ndarray) -> np.ndarray:
        w, b = self.weights[method]
        return self._softmax(x @ w + b)

    def predict_proba(self, serialised: Sequence[str], embeddings: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Return class probabilities per method; Gemini methods need ``embeddings``."""

        tf = self.tfidf(serialised)
        out = {"tfidf": self._proba("tfidf", tf)}
        if embeddings is not None:
            es = self.standardise(np.atleast_2d(embeddings))
            out["embedding"] = self._proba("embedding", es)
            out["feature_fusion"] = self._proba("feature_fusion", self.fused(tf, es))
        return out

    def top_k(self, probabilities: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
        order = np.argsort(-probabilities)[:k]
        return [(self.labels[i], float(probabilities[i])) for i in order]

    def explain_tfidf(self, serialised: str, cuisine: str, k: int = 5) -> list[tuple[str, float]]:
        """Tokens with the largest contribution (x_j * W_jc) to one TF-IDF logit."""

        x = self.tfidf([serialised])[0]
        w, _ = self.weights["tfidf"]
        c = self.labels.index(cuisine)
        contrib = x * w[:, c]
        terms = sorted(self.vocabulary, key=self.vocabulary.get)
        order = np.argsort(-contrib)[:k]
        return [(terms[i], float(contrib[i])) for i in order if x[i] > 0]


def embed_with_gemini(serialised: Sequence[str]) -> np.ndarray | None:
    """Embed new inputs with the same Gemini configuration, or return None without a key."""

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=list(serialised),
        config=types.EmbedContentConfig(task_type="CLASSIFICATION", output_dimensionality=768),
    )
    return np.asarray([e.values for e in response.embeddings], dtype=np.float32)
