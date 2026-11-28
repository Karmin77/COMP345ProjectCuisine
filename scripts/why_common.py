"""Shared loading code for the post-hoc "why" diagnostics (no Gemini calls)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from comp345.data import load_recipes  # noqa: E402
from comp345.embeddings import load_embedding_cache  # noqa: E402
from comp345.splits import PreparedDataset, SplitPlan, make_nested_subsets  # noqa: E402

DATA = PROJECT / "data" / "whats-cooking" / "train.json"
SPLITS = PROJECT / "artifacts" / "splits.json"
EMBEDDINGS = PROJECT / "artifacts" / "gemini-embedding-001.npz"
RESULTS = PROJECT / "artifacts" / "results" / "results.json"
OUT = PROJECT / "artifacts" / "why"
SEED = 345


@dataclass
class Context:
    dataset: PreparedDataset
    plan: SplitPlan
    embeddings: np.ndarray
    rows: list[dict]

    def subsets(self, fold: int) -> dict[int, np.ndarray]:
        outer = self.plan.folds[fold]
        return make_nested_subsets(
            outer.train_pool,
            self.dataset.labels,
            self.dataset.groups,
            self.plan.proportions,
            seed=SEED + 10007 * (fold + 1),
        )

    def row(self, fold: int, proportion: int, method: str) -> dict:
        for row in self.rows:
            if row["fold"] == fold and row["proportion"] == proportion and row["method"] == method:
                return row
        raise KeyError((fold, proportion, method))

    def texts(self, indices: np.ndarray) -> list[str]:
        texts = self.dataset.texts
        return [texts[int(i)] for i in indices]


def load_context(*, need_embeddings: bool = True) -> Context:
    recipes = load_recipes(DATA)
    dataset = PreparedDataset.from_recipes(recipes)
    plan = SplitPlan.load(SPLITS, dataset)
    embeddings = load_embedding_cache(EMBEDDINGS, recipes) if need_embeddings else np.empty((0, 0))
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))["rows"]
    OUT.mkdir(parents=True, exist_ok=True)
    return Context(dataset, plan, np.asarray(embeddings, dtype=np.float32), rows)
