"""Triangular fuzzy similarity following Widyanto et al. (2006), section III."""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.validation import check_is_fitted

from .features import SoniaTransformer, positive, validate_data


def _overlap(inputs, prototypes):
    """Mean of the per-sensor heights of the max-min intersections."""
    # Accumulate one sensor at a time to avoid an n_samples x n_units x d array.
    total = np.zeros((len(inputs), len(prototypes)))
    for i in range(inputs.shape[1]):
        a, b, c = inputs[:, i, :].T[:, :, None]
        left, peak, right = prototypes[:, i, :].T
        delta = peak - b
        # Only the two slopes facing one another enter the intersection.
        span = np.where(delta > 0, (c - b) + (peak - left), (b - a) + (right - peak))
        gap = np.divide(np.abs(delta), span, out=np.ones_like(delta), where=span > 0)
        total += np.where(delta == 0, 1.0, np.maximum(0.0, 1.0 - gap))
    return total / inputs.shape[1]


class FuzzySoniaTransformer(TransformerMixin, BaseEstimator):
    """Map numeric observations or sensor triples to fuzzy hidden responses.

    With input_format='triangular', pack each sensor's minimum, mean and
    maximum consecutively in a flat row. With 'crisp', spread sets the
    half-width of a symmetric triangle in scaled feature units.
    """

    def __init__(
        self,
        stimulation_level=0.25,
        positive_number=0.15,
        distance_level=0.5,
        max_nodes=50,
        mutation=None,
        input_format="crisp",
        spread=0.15,
        scaling="minmax",
        random_state=None,
    ):
        self.stimulation_level = stimulation_level
        self.positive_number = positive_number
        self.distance_level = distance_level
        self.max_nodes = max_nodes
        self.mutation = mutation
        self.input_format = input_format
        self.spread = spread
        self.scaling = scaling
        self.random_state = random_state

    def _triangles(self, X, fit=False):
        if self.input_format == "triangular":
            if X.shape[1] % 3:
                raise ValueError("Expected three columns per sensor")
            triples = X.reshape(len(X), -1, 3)
            if np.any(np.diff(triples, axis=2) < 0):
                raise ValueError("Expected minimum <= mean <= maximum for each sensor")
        elif self.input_format == "crisp":
            triples = X[:, :, None]
        else:
            raise ValueError("input_format must be 'crisp' or 'triangular'")
        if fit:
            if self.scaling not in ("minmax", None):
                raise ValueError("scaling must be 'minmax' or None")
            # A single affine map per sensor preserves the ordering of its three vertices.
            values = triples.transpose(0, 2, 1).reshape(-1, triples.shape[1])
            self.scaler_ = MinMaxScaler().fit(values) if self.scaling else None
        if self.scaler_ is not None:
            triples = triples * self.scaler_.scale_[:, None] + self.scaler_.min_[:, None]
        if self.input_format == "crisp":
            triples = triples + np.array([-self.spread, 0.0, self.spread])
        return triples

    def fit(self, X, y=None):
        """Grow units on peaks, then average the triangles assigned to each unit."""
        X = validate_data(self, X, dtype=float)
        positive(self.spread, "spread")
        triangles = self._triangles(X, fit=True)
        peaks = triangles[:, :, 1]
        layer = SoniaTransformer(
            stimulation_level=self.stimulation_level,
            positive_number=self.positive_number,
            distance_level=self.distance_level,
            max_nodes=self.max_nodes,
            mutation=self.mutation,
            scaling=None,
            random_state=self.random_state,
        ).fit(peaks)
        self.n_hidden_ = layer.n_hidden_
        self.n_constructed_ = layer.n_constructed_
        self.counts_ = layer.counts_
        assignment = cdist(peaks, layer.centers_).argmin(axis=1)
        # Empty artificial units need a support even without assigned samples.
        fallback = layer.centers_[:, :, None] + np.array([-self.spread, 0.0, self.spread])
        sums = np.zeros_like(fallback)
        np.add.at(sums, assignment, triangles)
        counts = self.counts_[:, None, None]
        self.triangles_ = np.divide(sums, counts, out=fallback, where=counts > 0)
        self.centers_ = self.triangles_[:, :, 1]
        return self

    def transform(self, X):
        """Return one similarity in [0, 1] per unit, larger for stronger matches."""
        check_is_fitted(self, "triangles_")
        X = validate_data(self, X, reset=False, dtype=float)
        return _overlap(self._triangles(X), self.triangles_)

    def get_feature_names_out(self, input_features=None):
        """Return column names in hidden-unit order."""
        check_is_fitted(self, "triangles_")
        return np.array([f"fuzzy_{i}" for i in range(self.n_hidden_)], dtype=object)
