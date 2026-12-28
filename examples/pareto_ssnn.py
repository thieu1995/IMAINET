"""Pick a compact SSNN without mixing validation loss and width into one score.

Deb et al. (2002), NSGA-II, section III. https://doi.org/10.1109/4235.996017
Widyanto et al. (2005), SONIA. https://doi.org/10.1016/j.asoc.2004.10.008
The mask representation, ridge readout and archive policy are IMAINET choices.
Run python examples/pareto_ssnn.py --plot front.png to save the trade-off.
"""

import argparse

import numpy as np
from sklearn.datasets import load_diabetes, load_iris
from sklearn.model_selection import train_test_split
from imainet import ParetoSsnnRegressor, ParetoSsnnClassifier, SoniaTransformer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", help="Output PNG for the regression front")
    args = parser.parse_args()
    X, y = load_diabetes(return_X_y=True, scaled=False)
    X, X_test, y, y_test = train_test_split(X, y, test_size=0.2, random_state=5)

    # Decide on a deployment budget before looking at test results.
    # Keep the full layer temporarily so we can inspect different budgets.
    budget = 8
    model = ParetoSsnnRegressor(
        encoder=SoniaTransformer(max_nodes=32),
        generations=25,
        pop_size=30,
        validation_fraction=0.25,
        selection="balanced",
        keep_archive=True,
        random_state=5,
        n_jobs=1,
    ).fit(X, y)
    # Every mask shares this training-only encoder. Ridge fits use training
    # rows and NSGA-II compares the resulting models on the same validation rows.
    print("Training and validation rows", model.n_train_, model.n_validation_)
    print("Unique masks evaluated", model.n_evaluations_)
    print("Balanced index", model.selected_index_)
    front = model.pareto_front_
    for i, (error, count) in enumerate(front):
        print(f"Solution {i:2d}   active units {int(count):2d}   validation half-MSE {error:.5f}")

    # Rows are ordered by increasing width and decreasing validation loss.
    # The last affordable row gives the lowest loss under our chosen budget.
    chosen = np.flatnonzero(front[:, 1] <= budget)[-1]
    # Finalize once. This releases unused prototypes and all alternative readouts.
    model.select_solution(chosen)
    print("Selected units", np.flatnonzero(model.support_))
    print("Final test metrics in original units", model.evaluate(y_test, model.predict(X_test)))

    if args.plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(front[:, 1], front[:, 0], color="#00736e", s=50, label="Nondominated masks")
        ax.scatter(*front[chosen, ::-1], color="#c34a21", s=95, label="Selected mask")
        ax.axvline(budget, color="#68768b", linestyle="--", label=f"{budget}-unit limit", zorder=0)
        ax.set(xlabel="Active hidden units", ylabel="Validation half-MSE (standardized)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        plt.close(fig)

    # Classification uses the same search with validation cross entropy.
    # Internal splitting is stratified by default. Keep the final test separate.
    X, y = load_iris(return_X_y=True)
    X, X_test, y, y_test = train_test_split(X, y, stratify=y, random_state=5)
    classifier = ParetoSsnnClassifier(selection="error", random_state=5).fit(X, y)
    print("Classifier validation front", classifier.pareto_front_)
    print("Test accuracy", classifier.score(X_test, y_test))


if __name__ == "__main__":
    main()
