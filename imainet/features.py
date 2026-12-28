"""Learn hidden units from input vectors without using target labels."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, check_scalar
from numbers import Integral, Real

try:
    from sklearn.utils.validation import validate_data
except ImportError:  # scikit-learn 1.3–1.5

    def validate_data(estimator, *args, **kwargs):
        return estimator._validate_data(*args, **kwargs)


class DataTransformer(TransformerMixin, BaseEstimator):
    """Scale dense features using minmax, standard or robust scaling."""

    def __init__(self, method="minmax"):
        self.method = method

    def fit(self, X, y=None):
        """Learn per-column statistics on training rows."""
        X = validate_data(self, X, dtype=float)
        scalers = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
        if self.method not in scalers:
            raise ValueError(f"Unknown method. Choose from {list(scalers)}")
        self.scaler_ = scalers[self.method]().fit(X)
        return self

    def transform(self, X):
        """Scale new rows using the fitted statistics."""
        check_is_fitted(self, "scaler_")
        return self.scaler_.transform(validate_data(self, X, reset=False, dtype=float))

    def inverse_transform(self, X):
        """Return rows to the original units."""
        check_is_fitted(self, "scaler_")
        return self.scaler_.inverse_transform(X)


def positive(value, name, integer=False):
    check_scalar(value, name, Integral if integer else Real, min_val=0, include_boundaries="neither")
    if not np.isfinite(value) or isinstance(value, bool):
        raise ValueError(f"{name} must be finite and positive")


class SoniaTransformer(TransformerMixin, BaseEstimator):
    """Construct prototypes by immune stimulation, then mutate sparse gaps.

    Distances are Euclidean in the scaled input space. Set scaling=None for
    preprocessed inputs and mutation=None to disable boundary and gap units.
    """

    def __init__(
        self,
        stimulation_level=0.25,
        positive_number=0.15,
        distance_level=0.5,
        max_nodes=50,
        mutation="mean",
        activation="identity",
        scaling="minmax",
        random_state=None,
    ):
        self.stimulation_level = stimulation_level
        self.positive_number = positive_number
        self.distance_level = distance_level
        self.max_nodes = max_nodes
        self.mutation = mutation
        self.activation = activation
        self.scaling = scaling
        self.random_state = random_state

    def _adapt(self, centers, winner, distance, row):
        rate = min(1.0, self.positive_number * distance)
        centers[winner] += rate * (row - centers[winner])

    def _grow(self, X, rng):
        centers = X[[rng.randint(len(X))]].copy()
        i = 0
        while i < len(X):
            distances = cdist(X[i : i + 1], centers)[0]
            winner = distances.argmin()
            distance = distances[winner]
            if distance < self.stimulation_level:
                self._adapt(centers, winner, distance, X[i])
            elif len(centers) < self.max_nodes:
                centers = np.vstack((centers, X[i]))
                # A new unit changes all previous nearest-unit assignments.
                i = 0
                continue
            i += 1
        return centers

    def _mutate(self, X, centers, rng):
        counts = np.bincount(cdist(X, centers).argmin(axis=1), minlength=len(centers))
        threshold = len(X) // len(centers)
        units = list(centers)
        hits = list(counts)

        def insert(point):
            if len(units) < self.max_nodes and not np.any(np.all(point == np.asarray(units), axis=1)):
                units.append(point)
                hits.append(0)

        insert(X.min(axis=0))
        insert(X.max(axis=0))
        for dim in range(X.shape[1]):
            if len(units) >= self.max_nodes:
                break
            order = sorted(range(len(units)), key=lambda j: units[j][dim])
            for i, j in zip(order, order[1:]):
                if max(hits[i], hits[j]) >= threshold:
                    continue
                a, b = units[i], units[j]
                if np.linalg.norm(a - b) > self.distance_level:
                    ratio = 0.5 if self.mutation == "mean" else rng.random_sample(X.shape[1])
                    insert(a + ratio * (b - a))
        return np.asarray(units)

    def _refine(self, X, centers):
        return centers

    def fit(self, X, y=None):
        """Grow at most max_nodes prototypes, including mutations."""
        X = validate_data(self, X, dtype=float)
        positive(self.max_nodes, "max_nodes", integer=True)
        for name in ("positive_number", "stimulation_level", "distance_level"):
            positive(getattr(self, name), name)
        if self.mutation not in (None, "mean", "uniform"):
            raise ValueError("mutation must be None, 'mean' or 'uniform'")
        if self.activation not in ("gaussian", "tanh", "sigmoid", "identity", "elu"):
            raise ValueError("Unknown activation")
        self.scaler_ = None
        if self.scaling is not None:
            self.scaler_ = DataTransformer(self.scaling).fit(X)
            X = self.scaler_.transform(X)
        rng = np.random.RandomState() if self.random_state is None else check_random_state(self.random_state)
        centers = self._grow(X, rng)
        self.n_constructed_ = len(centers)
        if self.mutation is not None and len(centers) < self.max_nodes:
            centers = self._mutate(X, centers, rng)
        centers = self._refine(X, centers)
        self.centers_ = centers
        self.n_hidden_ = len(centers)
        self.counts_ = np.bincount(cdist(X, centers).argmin(axis=1), minlength=len(centers))
        return self

    def transform(self, X):
        """Return one activated distance per learned center."""
        check_is_fitted(self, "centers_")
        X = validate_data(self, X, reset=False, dtype=float)
        if self.scaler_ is not None:
            X = self.scaler_.transform(X)
        d = cdist(X, self.centers_)
        if self.activation == "gaussian":
            return np.exp(-0.5 * (d / self.stimulation_level) ** 2)
        if self.activation == "tanh":
            return np.tanh(d)
        if self.activation == "sigmoid":
            return expit(d)
        # ELU equals identity on nonnegative distances.
        return d

    def get_feature_names_out(self, input_features=None):
        """Name hidden units in transform order."""
        check_is_fitted(self, "centers_")
        return np.array([f"unit_{i}" for i in range(self.n_hidden_)], dtype=object)
