"""Choose a subset of a learned hidden layer with a fixed-width search vector."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import ClassifierMixin, RegressorMixin, MultiOutputMixin

from .base import _Network, _Probability, loss, readout
from .ridge import ridge_weights
from .search import solve


def _compact_hidden(model):
    """Slice the fitted clone and its column statistics in original unit order."""
    encoder, scaler, mask = model.encoder_, model.hidden_scaler_, model.support_
    # Boolean indexing allocates fresh arrays, so discarded units can be freed.
    # Counts describe the original training assignments. Reassignment would
    # require the training rows and would change their interpretation.
    encoder.n_constructed_ = int(mask[: encoder.n_constructed_].sum())
    encoder.n_hidden_ = model.n_hidden_
    for name in ("counts_", "grid_", "initial_centers_"):
        if hasattr(encoder, name):
            setattr(encoder, name, getattr(encoder, name)[mask])
    if hasattr(encoder, "triangles_"):
        encoder.triangles_ = encoder.triangles_[mask]
        encoder.centers_ = encoder.triangles_[:, :, 1]
    else:
        encoder.centers_ = encoder.centers_[mask]
    scaler.n_features_in_ = model.n_hidden_
    for name in ("mean_", "var_", "scale_", "n_samples_seen_"):
        values = getattr(scaler, name)
        if np.ndim(values):
            setattr(scaler, name, values[mask])
    if hasattr(scaler, "feature_names_in_"):
        scaler.feature_names_in_ = encoder.get_feature_names_out()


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
        scores = readout(self.H_val[:, mask], weights)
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
        self.n_hidden_before_pruning_ = self.n_hidden_
        self.support_ = selected(vector)
        self.n_hidden_ = int(self.support_.sum())
        self.weights_ = ridge_weights(H[:, self.support_], y, self.alpha)
        _compact_hidden(self)


class PrunedSoniaRegressor(RegressorMixin, MultiOutputMixin, _Pruned):
    """Select hidden units by penalized validation error and fit a ridge readout."""


class PrunedSoniaClassifier(ClassifierMixin, _Probability, _Pruned):
    """Select hidden units by penalized validation cross entropy with a ridge readout."""
