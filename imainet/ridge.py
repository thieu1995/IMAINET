"""Closed-form regularized output fitting, also used during structure search."""

import numpy as np
from scipy.linalg import lstsq
from sklearn.base import ClassifierMixin, RegressorMixin, MultiOutputMixin

from .base import _Network, _Probability
from .features import positive


def ridge_weights(H, y, alpha):
    """Solve augmented least squares with an unpenalized intercept."""
    positive(alpha, "alpha")
    # Avoid squaring the condition number through the normal equations.
    center, offset = H.mean(axis=0), y.mean(axis=0)
    design = np.vstack((H - center, np.sqrt(alpha) * np.eye(H.shape[1])))
    targets = np.vstack((y - offset, np.zeros((H.shape[1], y.shape[1]))))
    coef = lstsq(design, targets, lapack_driver="gelsy")[0]
    return np.vstack((coef, offset - center.dot(coef)))


class _Ridge(_Network):
    def __init__(self, encoder=None, alpha=1.0, random_state=None):
        self.encoder = encoder
        self.alpha = alpha
        self.random_state = random_state

    def _train_output(self, H, y, H_val, y_val):
        self.weights_ = ridge_weights(H, y, self.alpha)


class RidgeSoniaRegressor(RegressorMixin, MultiOutputMixin, _Ridge):
    """Fit regularized least squares on SONIA activations."""


class RidgeSoniaClassifier(ClassifierMixin, _Probability, _Ridge):
    """Fit one-hot targets by ridge regression and softmax the resulting scores."""
