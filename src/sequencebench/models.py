"""The models under comparison, behind a single interface.

Every model exposes ``fit(X, y)`` and ``predict(X)``, where X is the (n, 4, L)
one-hot tensor. The experiment runner never needs to know which is which, so
adding a fourth model is one entry in MODELS rather than a change to the loop.

The line-up is deliberately a ladder of capacity, because that is the variable
under test. Phase 3 found no drop under the gene split for ridge, and the
explanation was that a linear model has nowhere to memorise gene-specific
patterns -- it can only learn position-level rules that transfer everywhere.
That predicts the drop should grow with capacity:

ridge
    Linear on one-hot: "which base at which position helps?". 120 weights, no
    interactions. If this matches the others, the task has little non-linear
    structure to exploit -- a result, not a failure.
gbt
    Gradient-boosted trees, the family Azimuth itself settled on. Learns
    combinations of positions, so it has some room to memorise. Reimplemented
    rather than reused: the original package is archived and targets Python 2.
cnn
    Small 1-D convolutional net. Convolution is the natural prior here, since a
    motif matters wherever it appears, so weights are shared across positions.
    The most capacity of the three, hence the most room to overfit a gene.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

from .encoding import flatten


class Model(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Model": ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


class RidgeModel:
    """Linear baseline; the regularisation strength is chosen by inner CV."""

    name = "ridge"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._model = RidgeCV(alphas=np.logspace(-2, 4, 25))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeModel":
        self._model.fit(flatten(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(flatten(X))


class GBTModel:
    """Gradient-boosted trees, in the spirit of Azimuth's published model.

    Early stopping on an internal validation split, so the comparison is not
    decided by who happened to pick a good iteration count.
    """

    name = "gbt"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._model = HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.12,
            n_iter_no_change=25,
            random_state=seed,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GBTModel":
        self._model.fit(flatten(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(flatten(X))


class CNNModel:
    """Small 1-D CNN over the 4-channel sequence.

    Kept small on purpose: with a few thousand training rows, a large network
    would mostly be measuring our ability to regularise it. Early stopping runs
    on an inner validation split for the same reason as GBT.
    """

    name = "cnn"

    def __init__(
        self,
        seed: int = 0,
        channels: int = 64,
        epochs: int = 120,
        batch_size: int = 64,
        lr: float = 1e-3,
        patience: int = 12,
        val_fraction: float = 0.12,
    ):
        self.seed = seed
        self.channels = channels
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.val_fraction = val_fraction
        self._net = None

    def _build(self, n_bases: int):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        pooled = self.channels * 2  # max-pool and mean-pool concatenated
        return nn.ModuleDict(
            {
                "conv": nn.Sequential(
                    nn.Conv1d(n_bases, self.channels, kernel_size=5, padding=2),
                    nn.ReLU(),
                    nn.Conv1d(self.channels, self.channels, kernel_size=3, padding=1),
                    nn.ReLU(),
                ),
                "head": nn.Sequential(
                    nn.Linear(pooled, 64),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(64, 1),
                ),
            }
        )

    @staticmethod
    def _forward(net, x):
        import torch

        h = net["conv"](x)
        pooled = torch.cat([h.max(dim=2).values, h.mean(dim=2)], dim=1)
        return net["head"](pooled).squeeze(-1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CNNModel":
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        torch.set_num_threads(2)
        rng = np.random.default_rng(self.seed)

        order = rng.permutation(len(X))
        n_val = max(8, int(len(X) * self.val_fraction)) if len(X) > 40 else 0
        val_idx, train_idx = order[:n_val], order[n_val:]

        xt = torch.from_numpy(X[train_idx])
        yt = torch.from_numpy(y[train_idx].astype(np.float32))
        xv = torch.from_numpy(X[val_idx]) if n_val else None
        yv = torch.from_numpy(y[val_idx].astype(np.float32)) if n_val else None

        net = self._build(X.shape[1])
        optimiser = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        best_loss, best_state, waited = float("inf"), None, 0
        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(len(xt))
            for start in range(0, len(xt), self.batch_size):
                batch = perm[start : start + self.batch_size]
                optimiser.zero_grad()
                loss_fn(self._forward(net, xt[batch]), yt[batch]).backward()
                optimiser.step()

            if xv is None:
                continue
            net.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(self._forward(net, xv), yv))
            if val_loss < best_loss - 1e-5:
                best_loss, waited = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self._net = net
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        if self._net is None:
            raise RuntimeError("model is not fitted")
        with torch.no_grad():
            return self._forward(self._net, torch.from_numpy(X)).numpy()


MODELS: dict[str, Callable[[int], Model]] = {
    "ridge": lambda seed: RidgeModel(seed),
    "gbt": lambda seed: GBTModel(seed),
    "cnn": lambda seed: CNNModel(seed),
}


def build_model(name: str, seed: int) -> Model:
    try:
        return MODELS[name](seed)
    except KeyError:
        raise KeyError(f"unknown model '{name}'. Known: {sorted(MODELS)}") from None
