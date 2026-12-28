"""Choose a subset of a learned hidden layer with a fixed-width search vector."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import ClassifierMixin, RegressorMixin, MultiOutputMixin

from .base import _Network, _Probability, loss
from .ridge import ridge_weights
from .search import solve


def selected(vector):
    mask = vector >= 0.5
    mask[vector.argmax()] = True
    return mask


@dataclass(frozen=True)
class _MaskLoss:
    H: np.ndarray
    y: np.ndarray
    H_val: np.ndarray
    y_val: np.ndarray
    classifier: bool
    alpha: float
    penalty: float

    def __call__(self, vector):
        mask = selected(vector)
        weights = ridge_weights(self.H[:, mask], self.y, self.alpha)
        scores = self.H_val[:, mask] @ weights[:-1] + weights[-1]
        return float(loss(self.y_val, scores, self.classifier) + self.penalty * mask.mean())


def require_validation(X_val, penalty):
    if X_val is None:
        raise ValueError("Structure selection requires a validation_fraction")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("size_penalty must be finite and nonnegative")


class _Pruned(_Network):
    def __init__(
        self,
        encoder=None,
        optimizer="OriginalGWO",
        optimizer_params=None,
        alpha=1.0,
        size_penalty=0.01,
        validation_fraction=0.2,
        shuffle=True,
        mode="single",
        n_workers=None,
        random_state=None,
    ):
        self.encoder = encoder
        self.optimizer = optimizer
        self.optimizer_params = optimizer_params
        self.alpha = alpha
        self.size_penalty = size_penalty
        self.validation_fraction = validation_fraction
        self.shuffle = shuffle
        self.mode = mode
        self.n_workers = n_workers
        self.random_state = random_state

    def _train(self, X, y, X_val, y_val):
        require_validation(X_val, self.size_penalty)
        H, H_val = self._encode(X, X_val)
        objective = _MaskLoss(H, y, H_val, y_val, self._classification, self.alpha, self.size_penalty)
        vector = solve(self, objective, np.zeros(self.n_hidden_), np.ones(self.n_hidden_))
        self.support_ = selected(vector)
        self.n_hidden_ = int(self.support_.sum())
        # Keep the original encoder intact for inspection. Only selected columns
        # are connected to the output, including during prediction.
        self.weights_ = ridge_weights(H[:, self.support_], y, self.alpha)

    def _predict_features(self, X):
        return self._features(X)[:, self.support_]


class PrunedSoniaRegressor(RegressorMixin, MultiOutputMixin, _Pruned):
    """Select hidden units by penalized validation error and fit a ridge readout."""


class PrunedSoniaClassifier(ClassifierMixin, _Probability, _Pruned):
    """Select hidden units by penalized validation cross entropy with a ridge readout."""
