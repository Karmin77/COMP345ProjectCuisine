"""Post-hoc diagnostics for "why does the frozen embedding trail TF-IDF?".

These helpers are deliberately separate from the preregistered experiment in
``experiment.py``.  They reuse the same frozen splits and the same linear
softmax model class, but fit it to convergence with full-batch L-BFGS so that
optimisation budget is no longer a confound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence
import warnings

import numpy as np
from scipy import sparse
import torch
from torch import nn

from .model import _macro_f1

warnings.filterwarnings("ignore", message=".*[Ss]parse.*")


def _to_tensor(features: object):
    """Convert to a tensor; a (sparse, dense) tuple becomes a tuple of tensors (feature fusion)."""

    if isinstance(features, tuple):
        return tuple(_to_tensor(part) for part in features)
    if sparse.issparse(features):
        coo = features.tocoo()
        indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
        values = torch.from_numpy(coo.data.astype(np.float32))
        return torch.sparse_coo_tensor(indices, values, size=coo.shape, dtype=torch.float32).coalesce().to_sparse_csr()
    return torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))


@dataclass
class LBFGSProbe:
    """Multinomial logistic regression, mean CE + (l2 / 2) * ||W||^2, fit by L-BFGS."""

    n_classes: int
    l2: float
    max_iter: int = 1000
    seed: int = 345
    weights: np.ndarray | None = None
    bias: np.ndarray | None = None
    n_iter: int = 0
    final_loss: float = float("nan")

    def fit(self, features: object, labels: Sequence[int]) -> "LBFGSProbe":
        torch.manual_seed(self.seed)
        x = _to_tensor(features)
        y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
        parts = x if isinstance(x, tuple) else (x,)
        widths = [int(p.shape[1]) for p in parts]
        n_features = sum(widths)
        weight = torch.zeros(n_features, self.n_classes, requires_grad=True)
        bias = torch.zeros(self.n_classes, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [weight, bias],
            lr=1.0,
            max_iter=self.max_iter,
            tolerance_grad=1e-6,
            tolerance_change=1e-10,
            history_size=20,
            line_search_fn="strong_wolfe",
        )
        loss_fn = nn.CrossEntropyLoss()
        counter = {"n": 0}

        def forward() -> torch.Tensor:
            logits, offset = bias, 0
            for part, width in zip(parts, widths):
                logits = logits + part @ weight[offset : offset + width]
                offset += width
            return logits

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = loss_fn(forward(), y) + 0.5 * self.l2 * (weight * weight).sum()
            loss.backward()
            counter["n"] += 1
            return loss

        optimizer.step(closure)
        self.n_iter = counter["n"]
        with torch.no_grad():
            self.final_loss = float(loss_fn(forward(), y))
        self.weights = weight.detach().numpy().astype(np.float32)
        self.bias = bias.detach().numpy().astype(np.float32)
        return self

    def logits(self, features: object) -> np.ndarray:
        assert self.weights is not None and self.bias is not None
        if isinstance(features, tuple):
            out, offset = self.bias.copy(), 0
            for part in features:
                width = part.shape[1]
                block = self.weights[offset : offset + width]
                out = out + (np.asarray(part @ block) if sparse.issparse(part) else np.asarray(part, np.float32) @ block)
                offset += width
            return np.asarray(out, dtype=np.float32)
        if sparse.issparse(features):
            return np.asarray(features @ self.weights, dtype=np.float32) + self.bias
        return np.asarray(features, dtype=np.float32) @ self.weights + self.bias

    def predict_proba(self, features: object) -> np.ndarray:
        z = self.logits(features)
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, features: object) -> np.ndarray:
        return np.argmax(self.logits(features), axis=1).astype(np.int64)


L2_GRID: tuple[float, ...] = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


@dataclass
class TunedLBFGS:
    probe: LBFGSProbe
    l2: float
    validation_macro_f1: float


def tune_lbfgs(
    train_x: object,
    train_y: Sequence[int],
    val_x: object,
    val_y: Sequence[int],
    *,
    n_classes: int,
    grid: Iterable[float] = L2_GRID,
    max_iter: int = 1000,
) -> TunedLBFGS:
    """Pick the L2 strength by validation macro-F1 (the probe is refit only once)."""

    best: TunedLBFGS | None = None
    for l2 in grid:
        probe = LBFGSProbe(n_classes, l2, max_iter=max_iter).fit(train_x, train_y)
        score = _macro_f1(val_y, probe.predict(val_x), n_classes)
        if best is None or score > best.validation_macro_f1:
            best = TunedLBFGS(probe, l2, score)
    assert best is not None
    return best


class Standardizer:
    """Per-dimension z-scoring fitted on the training rows only."""

    def fit(self, x: np.ndarray) -> "Standardizer":
        self.mean = x.mean(axis=0, keepdims=True)
        self.std = x.std(axis=0, keepdims=True) + 1e-8
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


def participation_ratio(x: np.ndarray) -> float:
    """Effective dimensionality (sum lambda)^2 / sum lambda^2 of the covariance."""

    centred = x - x.mean(axis=0, keepdims=True)
    eig = np.linalg.svd(centred, compute_uv=False) ** 2
    return float(eig.sum() ** 2 / (eig**2).sum())
