"""When should the hidden layer remember the previous observation?

Hussain et al. (2018), Big Data Research 14, pp. 81–92.
https://doi.org/10.1016/j.bdr.2018.04.002
See the accepted manuscript, p. 21, equations (15)–(20), for DSIA.
IMAINET freezes the input centers, estimates context centers by averaging
and fits a ridge readout. The synthetic process below is a teaching example.
"""

import argparse

import numpy as np
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from imainet import DynamicSsnnClassifier, DynamicSsnnRegressor


def sequence_score(estimator, X, y):
    # sklearn calls predict() in its standard regression scorers. Here we want
    # a continuous rollout, so each row must see the previous hidden state.
    return -np.mean(np.abs(y - estimator.predict_sequence(X)))


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plot", help="Save the tutorial figure as a PNG file")
args = parser.parse_args()

# Our input is a planned actuator setting. Measurements depend on both the
# current and previous setting, so identical inputs need not give the same y.
rng = np.random.default_rng(42)
X = rng.uniform(-1, 1, (360, 1))
u = X[:, 0]
previous = np.r_[0.0, u[:-1]]
y = 0.5 * u + 0.5 * previous + rng.normal(0, 0.03, len(X))
cut = 300

# Leave the final 60 times untouched. Each fold fits on an expanding prefix.
# A context weight of zero is a memoryless control with the same activation.
search = GridSearchCV(
    DynamicSsnnRegressor(stimulation_level=0.09, random_state=8),
    {"context_weight": [0.0, 0.5, 1.0, 2.0], "alpha": [0.01, 1.0]},
    scoring=sequence_score,
    cv=TimeSeriesSplit(n_splits=4, test_size=40),
    error_score="raise",
)
search.fit(X[:cut], y[:cut])
for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
    print(params, "validation MAE", round(-score, 4))
best = search.best_estimator_
print("Selected parameters", search.best_params_)
print("Hidden units", best.n_hidden_)

# forecast uses the last training state and then advances through the block.
# predict would answer a different question about independent next steps.
block = X[cut:]
forecast = best.forecast(block)
np.testing.assert_allclose(forecast[:1], best.predict(block[:1]))
print("Test MAE", np.mean(np.abs(forecast - y[cut:])))
# Neither call mutates the fitted state. For a separate new trajectory starting
# from zero, use best.predict_sequence(other_inputs, reset=True).

# The classifier returns one label per time step. No test label enters its
# recurrence. Compare against labels only after forecasting the entire block.
labels = np.where(y >= 0, "positive", "negative")
clf = DynamicSsnnClassifier(stimulation_level=0.09, random_state=8)
clf.fit(X[:cut], labels[:cut])
pred = clf.predict_sequence(block)
probs = clf.predict_proba_sequence(block)
np.testing.assert_array_equal(clf.classes_[probs.argmax(axis=1)], pred)
print("Test accuracy", np.mean(pred == labels[cut:]))

# Plot only the validation results. No test score enters this comparison.
if args.plot:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.7))
    for alpha, color in [(0.01, "#00736e"), (1.0, "#bd501e")]:
        records = [
            (p["context_weight"], -score)
            for p, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])
            if p["alpha"] == alpha
        ]
        ax.plot(*zip(*records), marker="o", label=f"Ridge alpha {alpha}", color=color)
    ax.set(
        xlabel="Context weight",
        ylabel="Mean validation MAE",
        xticks=[0.0, 0.5, 1.0, 2.0],
        title="Four expanding validation folds",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.plot, dpi=145)
    plt.close(fig)
