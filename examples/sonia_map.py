"""Which units cooperate? Compare three ways to train the same type of readout.

Run python examples/sonia_map.py --plot map.png to see a learned grid.
The grid refinement is an IMAINET experiment inspired by two separate papers.

* Widyanto et al. (2005), immune construction and mutation
  https://doi.org/10.1016/j.asoc.2004.10.008
* Kohonen (1982), topologically organized feature maps
  https://doi.org/10.1007/BF00337288
"""

import argparse

import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from imainet import GridSoniaTransformer, RidgeSoniaClassifier, SomSsnnTransformer, SoniaTransformer


def plot_map(layer, X, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    # A line connects adjacent grid positions. It is not a classification boundary.
    edges = np.abs(layer.grid_[:, None] - layer.grid_[None, :]).sum(axis=2) == 1
    for ax, centers, title in zip(
        axes, [layer.initial_centers_, layer.centers_], ["After immune growth", "After batch SOM refinement"]
    ):
        ax.scatter(X[:, 0], X[:, 1], s=10, color="#93aabd", alpha=0.55)
        for i, j in zip(*np.where(np.triu(edges))):
            ax.plot(*centers[[i, j]].T, color="#007c83", lw=1.2)
        ax.scatter(*centers.T, color="#c34a21", s=32, zorder=3)
        ax.set(title=title, xlabel="Input 1", aspect="equal")
    axes[0].set_ylabel("Input 2")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", help="Save a before/after figure, e.g. map.png")
    args = parser.parse_args()
    X, y = make_moons(n_samples=400, noise=0.09, random_state=8)
    X, X_test, y, y_test = train_test_split(X, y, stratify=y, random_state=8)

    # The two axes already share units. Turn scaling off so centers and data
    # can be plotted together. Keep the same activation and ridge penalty.
    opts = dict(max_nodes=30, stimulation_level=0.29, activation="gaussian", scaling=None, random_state=8)
    layers = [
        SoniaTransformer(**opts),  # Only the winning unit adapts during growth.
        SomSsnnTransformer(**opts),  # Also move nearby prototypes in input space.
        GridSoniaTransformer(**opts),  # After growth, cooperate across grid edges.
    ]
    for layer in layers:
        net = RidgeSoniaClassifier(encoder=layer, alpha=0.5).fit(X, y)
        print(type(layer).__name__, "units", net.n_hidden_, "test accuracy", net.score(X_test, y_test))
        # The estimator clones its encoder. Read learned attributes on encoder_.
        if args.plot and isinstance(net.encoder_, GridSoniaTransformer):
            plot_map(net.encoder_, X, args.plot)


if __name__ == "__main__":
    main()
