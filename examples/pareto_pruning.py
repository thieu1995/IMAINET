"""Measure what physical pruning saves for the SAME fitted Pareto solution.

Run python examples/pareto_pruning.py --budget 6 from the repository root.
SONIA construction follows Widyanto et al. (2005), doi:10.1016/j.asoc.2004.10.008.
NSGA-II follows Deb et al. (2002), doi:10.1109/4235.996017. Selecting ridge
columns and compacting the fitted encoder are IMAINET implementation choices.
"""

import argparse
import pickle
from statistics import median
from timeit import repeat

import numpy as np
from sklearn.datasets import make_regression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from imainet import ParetoSsnnRegressor, SoniaTransformer


def measure(model, X):
    """Time one warm batch, excluding fitting, serialization and disk I/O."""
    prediction = model.predict(X)  # Warm up both paths before timing.
    elapsed = repeat(lambda: model.predict(X), number=5, repeat=7)
    size = len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
    return prediction, size, 1000 * median(elapsed) / 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=6, help="Maximum number of deployed units")
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget must be positive")

    # Simulate a wide layer. The held-out rows play no role in choosing the
    # mask. Validation is split from the training partition by the estimator.
    X, y = make_regression(n_samples=3072, n_features=12, noise=5, random_state=21)
    X, X_test, y, y_test = train_test_split(X, y, test_size=1024, random_state=21)
    net = ParetoSsnnRegressor(
        encoder=SoniaTransformer(max_nodes=96),
        keep_archive=True,
        validation_fraction=0.25,
        generations=12,
        pop_size=20,
        random_state=21,
    ).fit(X, y)

    # The front is sorted by increasing width and decreasing validation loss.
    # Preview the best affordable row. The encoder still computes ALL distances
    # and the readout uses only the selected columns. Record this baseline.
    index = np.flatnonzero(net.pareto_front_[:, 1] <= args.budget)[-1]
    net.select_solution(index, keep_archive=True)
    before, old_size, old_ms = measure(net, X_test)
    print("Selected original indices", np.flatnonzero(net.support_))

    # Finalize the current row in place, without another search or ridge fit.
    # This discards the other readouts, masks and unused prototype statistics.
    net.select_solution()
    after, new_size, new_ms = measure(net, X_test)
    np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-10)
    assert net.encoder_.n_hidden_ == net.hidden_scaler_.n_features_in_ == net.n_hidden_

    print("                              Before       After")
    print(f"Units computed          {net.n_hidden_before_pruning_:12d}{net.n_hidden_:12d}")
    print(f"Pickle bytes            {old_size:12d}{new_size:12d}")
    print(f"Median ms per batch     {old_ms:12.3f}{new_ms:12.3f}")
    print(
        f"Test MAE                {mean_absolute_error(y_test, before):12.6f}"
        f"{mean_absolute_error(y_test, after):12.6f}"
    )
    print("Largest prediction difference", np.max(np.abs(after - before)))
    # Pickle size includes the archive in the baseline. Timings depend on the
    # batch, hardware and BLAS. Vary --budget before trying real test data.


if __name__ == "__main__":
    main()
