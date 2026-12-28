"""Measure how much of the error comes from optimization versus the bounds.

Run python examples/benchmark_mha.py --full for the study in the documentation.
The short run uses only GWO and one seed. Neither run selects on the test set.

Background
    SONIA construction: https://doi.org/10.1016/j.asoc.2004.10.008
    Grey Wolf Optimizer: https://doi.org/10.1016/j.advengsoft.2013.12.007
"""

import argparse
import csv
from itertools import product

import numpy as np
from scipy.optimize import lsq_linear
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, train_test_split

from imainet import MhaSoniaRegressor, SoniaTransformer


def measure(X, y, splits, algorithm, epochs, population, bound, seed, objective="half_mse"):
    rows = []
    for fold, (train, valid) in enumerate(splits):
        # Freeze the hidden layer across optimizers, even when changing their seeds.
        # This is the encoder seed used by random_state=5 in the original comparison.
        encoder_seed = int(np.random.SeedSequence(5).generate_state(4)[1])
        model = MhaSoniaRegressor(
            encoder=SoniaTransformer(random_state=encoder_seed),
            optimizer=algorithm,
            optimizer_params={"epoch": epochs, "pop_size": population},
            weight_bound=bound,
            random_state=seed,
            objective=objective,
        ).fit(X[train], y[train])

        # Reconstruct the training objective independently, including the bias.
        # The target scaler is fitted only on this fold's training rows.
        def design(indices):
            hidden = model.encoder_.transform(X[indices])
            features = model.hidden_scaler_.transform(hidden)
            return np.column_stack((features, np.ones(len(indices))))

        A = design(train)
        z = model.target_scaler_.transform(y[train, None]).ravel()
        residual = A.dot(model.best_solution_) - z
        half_mse = np.mean(residual**2) / 2
        fitness = half_mse if objective == "half_mse" else np.mean(np.abs(residual))
        np.testing.assert_allclose(fitness, model.best_fitness_, atol=1e-10)
        assert np.all(np.abs(model.best_solution_) <= model.weight_bound_ + 1e-10)
        pred = model.predict(X[valid])
        np.testing.assert_allclose(
            model.target_scaler_.inverse_transform(design(valid).dot(model.best_solution_)[:, None]).ravel(),
            pred,
            atol=1e-10,
        )

        # A linear readout with squared loss admits a bounded least-squares
        # reference. Never use these reference weights to initialize MEALPY.
        reference = lsq_linear(A, z, bounds=(-model.weight_bound_, model.weight_bound_), method="bvls")
        if not reference.success:
            raise RuntimeError(reference.message)
        optimum = reference.cost / len(train)
        assert half_mse >= optimum - 1e-9
        rows.append(
            dict(
                algorithm=algorithm,
                epochs=epochs,
                population=population,
                bound=bound,
                objective=objective,
                seed=seed,
                fold=fold,
                width=model.n_hidden_,
                half_mse=half_mse,
                optimum=optimum,
                gap=half_mse - optimum,
                mae=mean_absolute_error(y[valid], pred),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--csv", help="Optional path for individual fold results")
    args = parser.parse_args()
    X, y = load_diabetes(return_X_y=True, scaled=False)
    X, _, y, _ = train_test_split(X, y, test_size=0.2, random_state=5)
    splits = list(KFold(3, shuffle=True, random_state=5).split(X))
    algorithms = ["OriginalGWO", "OriginalPSO", "OriginalDE"] if args.full else ["OriginalGWO"]
    seeds = [5, 17, 42] if args.full else [5]
    budgets = [(3, 6), (30, 20), (150, 50)]
    settings = [(e, p, 1.0) for e, p in budgets]
    # Vary just the box constraint at the largest budget.
    settings += [(150, 50, b) for b in (0.15, 0.3, 2.0)] if args.full else [(150, 50, 0.3)]
    # Match the validation metric by changing only the objective at auto bounds.
    # The reported gap always measures squared loss, even for MAE-trained models.
    settings += [(30, 20, "auto"), (150, 50, "auto")]
    results = []
    print("Algorithm    epoch pop bound objective   CV MAE ± SD    loss   optimum   gap")
    for algorithm, (epochs, population, bound) in product(algorithms, settings):
        objectives = ("half_mse", "mae") if bound == "auto" and epochs == 150 else ("half_mse",)
        for objective in objectives:
            rows = []
            for seed in seeds:
                rows.extend(measure(X, y, splits, algorithm, epochs, population, bound, seed, objective))
            results.extend(rows)
            mae = np.array([r["mae"] for r in rows])
            means = [np.mean([r[key] for r in rows]) for key in ("half_mse", "optimum", "gap")]
            print(
                f"{algorithm:12s} {epochs:4d} {population:3d} {str(bound):>5s} {objective:8s} {mae.mean():7.2f} ± {mae.std():5.2f}",
                *(f"{v:8.4f}" for v in means),
                flush=True,
            )
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=results[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
