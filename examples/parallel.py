"""Check synchronous Grey Wolf Optimization on two CPU workers."""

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
    reference = model.fit(X, y).best_solution_.copy()
    for mode in ("thread", "process"):
        model.set_params(mode=mode, n_workers=2).fit(X, y)
        np.testing.assert_allclose(reference, model.best_solution_)
        print(mode, model.best_fitness_)


if __name__ == "__main__":
    main()
