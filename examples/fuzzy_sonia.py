"""How uncertain measurements change a SONIA response.

Widyanto et al. (2006), IEEE Transactions on Industrial Electronics 53, 313–321.
Read section III, especially equations (3) and (5)–(6).
https://doi.org/10.1109/TIE.2005.862212

We borrow the triangular matching rule. The simulated sensor readings,
SONIA construction on peaks and ridge readout are choices for this tutorial.
"""

import argparse

import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from imainet import FuzzySoniaTransformer, RidgeSoniaClassifier

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plot", help="Save the tutorial figure as a PNG file")
args = parser.parse_args()

# Step 1. A prototype with support [0, 4] and peak 2. Two incoming sensors
# report the same mean, 3. The second has a wider support toward the prototype.
layer = FuzzySoniaTransformer(input_format="triangular", scaling=None)
layer.fit([[0, 2, 4]])
matches = layer.transform([[2, 3, 4], [1, 3, 5]])
print("Narrow vs wide measurement", matches.ravel())
# For the first pair the facing slopes have widths 2 and 1, with peaks
# one unit apart. The intersection height is 1 - 1/(2+1) = 2/3.
np.testing.assert_allclose(matches.ravel(), [2 / 3, 3 / 4])

if args.plot:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, query, height in zip(axes, [[2, 3, 4], [1, 3, 5]], matches[:, 0]):
        # The shaded intersection peaks where the two facing slopes meet.
        x = np.linspace(0, 5, 601)
        prototype = np.interp(x, [0, 2, 4], [0, 1, 0])
        measurement = np.interp(x, query, [0, 1, 0])
        ax.fill_between(x, np.minimum(prototype, measurement), color="#c6dde8")
        ax.plot(x, prototype, color="#00736e", lw=2, label="Prototype")
        ax.plot(x, measurement, color="#bd501e", lw=2, label="Measurement")
        ax.scatter(4 - 2 * height, height, color="#223950", zorder=3)
        ax.set(title=f"Intersection height {height:.3f}", xlabel="Sensor reading")
    axes[0].set_ylabel("Membership")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.plot, dpi=145)
    plt.close(fig)

# Step 2. Simulate 240 independent events, two sensors per event and
# eight repeat readings per sensor. Keep all repeats from an event together.
rng = np.random.default_rng(42)
y = np.repeat(["A", "B", "C"], 80)
means = np.repeat([[0.2, 0.3], [0.45, 0.65], [0.7, 0.3]], 80, axis=0)
means += rng.normal(0, 0.10, means.shape)
readings = rng.normal(means[:, :, None], 0.09, size=(len(y), 2, 8))

# Pack each row as min1, mean1, max1, min2, mean2, max2.
# These summaries are local to an event. Scaling across events happens in fit.
triples = np.stack((readings.min(2), readings.mean(2), readings.max(2)), axis=2)
X = triples.reshape(len(y), -1)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=8)

# Step 3. Search the growth threshold within training folds. A larger value
# usually merges more events. The output classifier uses the fuzzy similarities
# as features. They do not need to sum to one like class probabilities.
model = RidgeSoniaClassifier(encoder=FuzzySoniaTransformer(input_format="triangular"), random_state=8)
search = GridSearchCV(model, {"encoder__stimulation_level": [0.12, 0.22, 0.35]}, cv=3)
search.fit(X_train, y_train)
best = search.best_estimator_
print("Selected growth threshold", search.best_params_)
print("First unit's two fuzzy prototypes", best.encoder_.triangles_[0])
print("Held-out accuracy", best.score(X_test, y_test))

# Step 4. With only point measurements, use the IMAINET shortcut below.
# Spread is an assumed half-width after scaling, not measured uncertainty.
points = X_train[:, 1::3]
approximation = FuzzySoniaTransformer(spread=0.12, random_state=8).fit(points)
print("First point's responses", approximation.transform(points[:1]).round(2))
