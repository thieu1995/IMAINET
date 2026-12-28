"""Check synchronous Grey Wolf Optimization on two CPU workers.

This is an execution check. Use classification.py to estimate test accuracy.
The SOM-inspired encoder uses feature-space neighbors. For a Kohonen grid,
see sonia_map.py and https://doi.org/10.1007/BF00337288
"""

import os

import numpy as np
from sklearn.datasets import load_iris
from imainet import MhaSoniaClassifier, SomSsnnTransformer


def main():
    X, y = load_iris(return_X_y=True)
    model = MhaSoniaClassifier(
        encoder=SomSsnnTransformer(max_nodes=15),
        optimizer="OriginalGWO",
        optimizer_params={"epoch": 3, "pop_size": 8},
        random_state=7,
        mode="swarm",
    )
    # Swarm batches the evaluations on one worker. The single mode may
    # update immediately, so it is not a universal reference for parallelism.
    reference = model.fit(X, y).best_solution_.copy()
    for mode in ("thread", "process"):
        # MEALPY 3.1 restricts explicit process workers to CPU count minus one.
        if mode == "process" and (os.cpu_count() or 1) < 3:
            print("Process example requires three logical CPUs")
            continue
        model.set_params(mode=mode, n_workers=2).fit(X, y)
        np.testing.assert_allclose(reference, model.best_solution_)
        print(mode, model.best_fitness_)


# Spawned processes import this file. The guard prevents recursive launches.
if __name__ == "__main__":
    main()
