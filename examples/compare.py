"""Compare six methods with identical outer folds and a final untouched test set.

Read Widyanto et al. (2005) for the architecture shared by these trainers
https://doi.org/10.1016/j.asoc.2004.10.008
See benchmark_mha.py to isolate search budget, bounds and objective.
"""

from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.base import clone

from imainet import (
    SoniaRegressor,
    RidgeSoniaRegressor,
    MhaSoniaRegressor,
    HybridSoniaRegressor,
    PrunedSoniaRegressor,
    StructureSsnnRegressor,
    ImmuneSsnnTransformer,
)

# Keep test labels out of the model comparison. Each estimator handles
# scaling inside fit, so no statistics are shared across validation folds.
X, y = load_diabetes(return_X_y=True, scaled=False)
X, X_test, y, y_test = train_test_split(X, y, test_size=0.2, random_state=5)
folds = KFold(3, shuffle=True, random_state=5)
# Three epochs with six candidates severely undertrained the direct weight
# search in the original demo. Use 30 x 20 here. Structure search costs more
# per candidate because it rebuilds a layer each time. This compares complete
# recipes with common outer folds, not equal training time.
options = dict(optimizer_params={"epoch": 30, "pop_size": 20}, random_state=5)
models = [
    # Establish two baselines before spending time on a population search.
    SoniaRegressor(random_state=5),
    RidgeSoniaRegressor(random_state=5),
    # Learn a full weight vector, then try local refinement in the next model.
    MhaSoniaRegressor(weight_bound="auto", **options),
    HybridSoniaRegressor(**options),
    # Choose which columns survive, or evolve the growth rule itself.
    PrunedSoniaRegressor(**options),
    StructureSsnnRegressor(encoder=ImmuneSsnnTransformer(max_nodes=20), **options),
]
errors = []
for model in models:
    # sklearn maximizes scores. Negate the negative MAE to recover target units.
    mae = -cross_val_score(model, X, y, cv=folds, scoring="neg_mean_absolute_error", error_score="raise")
    errors.append(mae.mean())
    print(f"{type(model).__name__:28s} CV MAE {mae.mean():.2f} ± {mae.std():.2f}")
# Evaluate only the selected recipe on the held-out test set.
best = clone(models[errors.index(min(errors))]).fit(X, y)
print(type(best).__name__, best.evaluate(y_test, best.predict(X_test)))
