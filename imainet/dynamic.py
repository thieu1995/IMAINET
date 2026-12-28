"""Hidden-state feedback inspired by DSIA (Hussain et al., 2018)."""

import numpy as np
from scipy.special import softmax
from sklearn.base import ClassifierMixin, MultiOutputMixin, RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .base import _Network, _Probability, readout
from .features import SoniaTransformer, positive, validate_data
from .ridge import ridge_weights


class _Dynamic(_Network):
    def __init__(
        self,
        stimulation_level=0.25,
        positive_number=0.15,
        max_nodes=50,
        mutation="mean",
        distance_level=0.5,
        scaling="minmax",
        context_weight=0.5,
        context_epochs=3,
        alpha=1.0,
        random_state=None,
    ):
        self.stimulation_level = stimulation_level
        self.positive_number = positive_number
        self.max_nodes = max_nodes
        self.mutation = mutation
        self.distance_level = distance_level
        self.scaling = scaling
        self.context_weight = context_weight
        self.context_epochs = context_epochs
        self.alpha = alpha
        self.random_state = random_state

    def _roll(self, distances, initial, learn=False):
        states = np.empty_like(distances)
        previous = initial
        if learn:
            counts = np.zeros(self.n_hidden_)
            sums = np.zeros(self.n_hidden_)
        for t, distance in enumerate(distances):
            combined = distance + self.context_weight * np.abs(previous - self.context_centers_)
            states[t] = np.tanh(combined / 2)
            if learn:
                winner = combined.argmin()
                counts[winner] += 1
                sums[winner] += previous[winner]
            previous = states[t]
        if learn:
            # Empty units keep their previous context rather than dividing by zero.
            np.divide(sums, counts, out=self.context_centers_, where=counts > 0)
        return states

    def _train(self, X, y, X_val, y_val):
        positive(self.context_epochs, "context_epochs", integer=True)
        if not np.isfinite(self.context_weight) or self.context_weight < 0:
            raise ValueError("context_weight must be finite and nonnegative")
        self.encoder_ = SoniaTransformer(
            stimulation_level=self.stimulation_level,
            positive_number=self.positive_number,
            max_nodes=self.max_nodes,
            mutation=self.mutation,
            distance_level=self.distance_level,
            scaling=self.scaling,
            random_state=self._encoder_seed,
            activation="identity",
        )
        distances = self.encoder_.fit_transform(X)
        self.n_hidden_ = distances.shape[1]
        initial = np.zeros(self.n_hidden_)
        self.context_centers_ = initial.copy()
        for _ in range(self.context_epochs):
            self._roll(distances, initial, learn=True)
        # Recompute all training responses with the final frozen parameters.
        states = self._roll(distances, initial)
        self.last_state_ = states[-1].copy()
        self.hidden_scaler_ = StandardScaler().fit(states)
        self.weights_ = ridge_weights(self.hidden_scaler_.transform(states), y, self.alpha)

    def _predict_features(self, X):
        # Independent next-step scenarios must be invariant to row permutation.
        distance = self.encoder_.transform(X)
        context = self.context_weight * np.abs(self.last_state_ - self.context_centers_)
        return self.hidden_scaler_.transform(np.tanh((distance + context) / 2))

    def _sequence_scores(self, X, reset):
        check_is_fitted(self, "weights_")
        X = validate_data(self, X, reset=False, dtype=float)
        start = np.zeros_like(self.last_state_) if reset else self.last_state_
        states = self._roll(self.encoder_.transform(X), start)
        return readout(self.hidden_scaler_.transform(states), self.weights_)

    def predict_sequence(self, X, *, reset=False):
        """Process ordered rows from the training tail or zero when reset=True."""
        return self._decode_scores(self._sequence_scores(X, reset))


class DynamicSsnnRegressor(RegressorMixin, MultiOutputMixin, _Dynamic):
    """Fit one ordered sequence with hidden context and a ridge readout.

    Use predict for independent next steps and predict_sequence for a trajectory.
    """

    def forecast(self, X):
        """Forecast a contiguous block following the final training row."""
        return self.predict_sequence(X)


class DynamicSsnnClassifier(ClassifierMixin, _Probability, _Dynamic):
    """Predict per-step labels with recurrent hidden units and a ridge readout."""

    def predict_proba_sequence(self, X, *, reset=False):
        """Return ordered softmax rows with columns in fitted class order."""
        return softmax(self._sequence_scores(X, reset), axis=1)
