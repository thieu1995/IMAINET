"""Sequence prediction inspired by the output feedback of DSMIA."""

import numpy as np
from sklearn.base import BaseEstimator, MultiOutputMixin, RegressorMixin, clone, is_regressor
from sklearn.utils.validation import check_is_fitted

from .features import validate_data
from .ridge import RidgeSoniaRegressor


class FeedbackSsnnRegressor(RegressorMixin, MultiOutputMixin, BaseEstimator):
    """Fit one chronological sequence with a one-step output context.

    Use predict for independent one-step scenarios from the last observation.
    Use forecast for ordered future covariates known at forecast time.
    Evaluate a sequence with expanding-window cross-validation and a scorer
    that calls forecast. Errors can accumulate recursively.
    """

    def __init__(self, regressor=None, random_state=None):
        self.regressor = regressor
        self.random_state = random_state

    def fit(self, X, y):
        """Use the preceding observed target as context for each training row."""
        X, y = validate_data(self, X, y, dtype=float, y_numeric=True, multi_output=True, ensure_min_samples=2)
        model = RidgeSoniaRegressor() if self.regressor is None else clone(self.regressor)
        if not is_regressor(model):
            raise ValueError("regressor must be a regression estimator")
        if getattr(model, "validation_fraction", None) is not None:
            raise ValueError(
                "Set validation_fraction=None and evaluate recursive forecasts with TimeSeriesSplit"
            )
        params = model.get_params(deep=False)
        if "random_state" in params and params["random_state"] is None:
            model.set_params(random_state=self.random_state)
        self._single_output = y.ndim == 1
        targets = np.asarray(y, dtype=float).reshape(len(X), -1)
        # Teacher forcing uses y[t-1], never the target y[t] of this row.
        inputs = np.column_stack((X[1:], targets[:-1]))
        self.regressor_ = model.fit(inputs, y[1:])
        self.last_output_ = targets[-1].copy()
        return self

    def predict(self, X):
        """Predict each row as an alternative next step with the same observed context."""
        check_is_fitted(self, "regressor_")
        X = validate_data(self, X, reset=False, dtype=float)
        context = np.broadcast_to(self.last_output_, (len(X), self.last_output_.size))
        pred = self.regressor_.predict(np.column_stack((X, context)))
        values = np.asarray(pred).reshape(len(X), -1)
        return values[:, 0] if self._single_output else values

    def forecast(self, X):
        """Roll forward without access to future labels or mutation of fitted state."""
        check_is_fitted(self, "regressor_")
        X = validate_data(self, X, reset=False, dtype=float)
        predictions = np.empty((len(X), self.last_output_.size))
        previous = self.last_output_
        for i, row in enumerate(X):
            inputs = np.concatenate((row, previous))[None, :]
            predictions[i] = self.regressor_.predict(inputs)[0]
            previous = predictions[i]
        return predictions.ravel() if self._single_output else predictions
