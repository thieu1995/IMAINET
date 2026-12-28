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


class GridSoniaTransformer(SoniaTransformer):
    """Grow a SONIA layer, then refine prototypes with a batch Kohonen map.

    Each unit has a fixed grid position after growth. The neighborhood radius
    in grid steps decreases geometrically from radius to final_radius over
    map_epochs. This hybrid is an IMAINET extension of SONIA.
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
        map_epochs=10,
        radius=1.5,
        final_radius=0.3,
    ):
        super().__init__(
            stimulation_level,
            positive_number,
            distance_level,
            max_nodes,
            mutation,
            activation,
            scaling,
            random_state,
        )
        self.map_epochs = map_epochs
        self.radius = radius
        self.final_radius = final_radius

    def _refine(self, X, centers):
        positive(self.map_epochs, "map_epochs", integer=True)
        positive(self.radius, "radius")
        positive(self.final_radius, "final_radius")
        if self.final_radius > self.radius:
            raise ValueError("final_radius must be no larger than radius")
        self.initial_centers_ = centers.copy()
        n = len(centers)
        side = int(np.ceil(np.sqrt(n)))
        self.grid_ = np.column_stack(np.divmod(np.arange(n), side))
        grid_d2 = cdist(self.grid_, self.grid_, metric="sqeuclidean")
        for radius in np.geomspace(self.radius, self.final_radius, self.map_epochs):
            # Competition takes place in feature space. Cooperation takes
            # place in the fixed grid, even after the prototypes move.
            winners = cdist(X, centers).argmin(axis=1)
            counts = np.bincount(winners, minlength=n)
            sums = np.zeros_like(centers)
            np.add.at(sums, winners, X)
            neighborhood = np.exp(-0.5 * (np.sqrt(grid_d2) / radius) ** 2)
            mass = neighborhood.dot(counts)[:, None]
            # With a tiny radius, an empty cell may have no numerical support.
            centers = np.divide(
                neighborhood.dot(sums), mass, out=centers.copy(), where=mass > np.finfo(float).tiny
            )
        return centers
