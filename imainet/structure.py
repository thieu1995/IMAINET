"""Search growth parameters independently of the resulting hidden width."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import ClassifierMixin, RegressorMixin, MultiOutputMixin, clone
from sklearn.preprocessing import StandardScaler

from .base import _Network, _Probability, loss
from .features import SoniaTransformer
from .pruning import require_validation
from .ridge import ridge_weights
from .search import solve


def decode(vector):
    return {"stimulation_level": float(vector[0]), "positive_number": float(vector[1])}


@dataclass(frozen=True)
class _GrowthLoss:
    encoder: SoniaTransformer
    X: np.ndarray
    y: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    classifier: bool
    penalty: float

    def __call__(self, vector):
        # Cloning also restarts the encoder RNG, so each candidate faces the
        # same initial prototype regardless of worker scheduling.
        layer = clone(self.encoder).set_params(**decode(vector))
        H = layer.fit_transform(self.X)
        scale = StandardScaler().fit(H)
        weights = ridge_weights(scale.transform(H), self.y, 10.0 ** vector[2])
        scores = scale.transform(layer.transform(self.X_val)) @ weights[:-1] + weights[-1]
        return float(
            loss(self.y_val, scores, self.classifier) + self.penalty * layer.n_hidden_ / layer.max_nodes
        )


class _Structure(_Network):
    def __init__(
        self,
        encoder=None,
        optimizer="OriginalGWO",
        optimizer_params=None,
        stimulation_bounds=(0.1, 1.0),
        adaptation_bounds=(0.01, 0.5),
        log_alpha_bounds=(-4.0, 2.0),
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
        self.stimulation_bounds = stimulation_bounds
        self.adaptation_bounds = adaptation_bounds
        self.log_alpha_bounds = log_alpha_bounds
        self.size_penalty = size_penalty
        self.validation_fraction = validation_fraction
        self.shuffle = shuffle
        self.mode = mode
        self.n_workers = n_workers
        self.random_state = random_state

    def _train(self, X, y, X_val, y_val):
        require_validation(X_val, self.size_penalty)
        bounds = np.array(
            [self.stimulation_bounds, self.adaptation_bounds, self.log_alpha_bounds], dtype=float
        )
        if (
            bounds.shape != (3, 2)
            or not np.isfinite(bounds).all()
            or (bounds[:, 0] >= bounds[:, 1]).any()
            or (bounds[:2, 0] <= 0).any()
        ):
            raise ValueError("Provide increasing finite bounds with positive stimulation and adaptation")
        objective = _GrowthLoss(
            super()._make_encoder(), X, y, X_val, y_val, self._classification, self.size_penalty
        )
        best = solve(self, objective, bounds[:, 0], bounds[:, 1])
        self.growth_params_ = decode(best)
        self.alpha_ = 10.0 ** best[2]
        H, _ = self._encode(X, None)
        self.weights_ = ridge_weights(H, y, self.alpha_)

    def _make_encoder(self):
        return super()._make_encoder().set_params(**self.growth_params_)


class StructureSsnnRegressor(RegressorMixin, MultiOutputMixin, _Structure):
    """Evolve immune growth and ridge regularization on a regression validation split."""


class StructureSsnnClassifier(ClassifierMixin, _Probability, _Structure):
    """Evolve immune growth and ridge regularization on a classification validation split."""
