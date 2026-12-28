"""Self-Structure Neural Network variants from the master's thesis."""

import numpy as np
from scipy.spatial.distance import cdist

from .features import SoniaTransformer, positive


class ImmuneSsnnTransformer(SoniaTransformer):
    """Grow units by immune stimulation alone, without artificial boundary or gap units."""

    def __init__(
        self,
        stimulation_level=0.25,
        positive_number=0.15,
        max_nodes=50,
        activation="identity",
        scaling="minmax",
        random_state=None,
    ):
        super().__init__(
            stimulation_level=stimulation_level,
            positive_number=positive_number,
            max_nodes=max_nodes,
            activation=activation,
            scaling=scaling,
            mutation=None,
            random_state=random_state,
        )


class SomSsnnTransformer(ImmuneSsnnTransformer):
    """Adapt a winning unit and its nearest neighbors using a Gaussian kernel."""

    def __init__(
        self,
        stimulation_level=0.25,
        positive_number=0.15,
        max_nodes=50,
        activation="identity",
        scaling="minmax",
        random_state=None,
        neighbourhood_density=0.2,
        gauss_width=1.0,
    ):
        super().__init__(stimulation_level, positive_number, max_nodes, activation, scaling, random_state)
        self.neighbourhood_density = neighbourhood_density
        self.gauss_width = gauss_width

    def fit(self, X, y=None):
        """Validate neighborhood parameters and construct the layer."""
        positive(self.gauss_width, "gauss_width")
        positive(self.neighbourhood_density, "neighbourhood_density")
        if self.neighbourhood_density > 1:
            raise ValueError("neighbourhood_density must be at most one")
        return super().fit(X, y)

    def _adapt(self, centers, winner, distance, row):
        d = cdist(centers[winner : winner + 1], centers)[0]
        d[winner] = np.inf
        size = len(d) - 1 if len(d) < 5 else int(np.ceil((len(d) - 1) * self.neighbourhood_density))
        neighbors = np.argsort(d)[:size]
        rates = np.minimum(1.0, self.positive_number * np.exp(-d[neighbors] ** 2 / self.gauss_width))
        centers[neighbors] += rates[:, None] * (row - centers[neighbors])
        centers[winner] += min(distance, 1.0) * (row - centers[winner])
