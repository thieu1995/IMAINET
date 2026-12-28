"""Closed-form regularized output fitting, also used during structure search."""

import numpy as np
from sklearn.base import ClassifierMixin, RegressorMixin, MultiOutputMixin
from sklearn.linear_model import Ridge

from .base import _Network, _Probability
from .features import positive


def ridge_weights(H, y, alpha):
    positive(alpha, "alpha")
    fitted = Ridge(alpha=alpha).fit(H, y)
    return np.vstack((np.atleast_2d(fitted.coef_).T, fitted.intercept_))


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
