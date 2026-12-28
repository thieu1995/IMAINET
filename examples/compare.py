"""Compare six methods with identical outer folds and a final untouched test set."""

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

X, y = load_diabetes(return_X_y=True, scaled=False)
X, X_test, y, y_test = train_test_split(X, y, test_size=0.2, random_state=5)
folds = KFold(3, shuffle=True, random_state=5)
# Small budgets keep this demonstration short. Increase them for experiments.
options = dict(optimizer_params={"epoch": 3, "pop_size": 6}, random_state=5)
models = [
    SoniaRegressor(random_state=5),
    RidgeSoniaRegressor(random_state=5),
    MhaSoniaRegressor(**options),
    HybridSoniaRegressor(**options),
    PrunedSoniaRegressor(**options),
    StructureSsnnRegressor(encoder=ImmuneSsnnTransformer(max_nodes=20), **options),
]
errors = []
for model in models:
    mae = -cross_val_score(model, X, y, cv=folds, scoring="neg_mean_absolute_error", error_score="raise")
    errors.append(mae.mean())
    print(f"{type(model).__name__:28s} CV MAE {mae.mean():.2f} ± {mae.std():.2f}")
best = clone(models[errors.index(min(errors))]).fit(X, y)
print(type(best).__name__, best.evaluate(y_test, best.predict(X_test)))
