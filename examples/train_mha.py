"""Train an output layer with MEALPY and diagnose its convergence.

Background on the original architecture and Grey Wolf Optimizer
https://doi.org/10.1016/j.asoc.2004.10.008
https://doi.org/10.1016/j.advengsoft.2013.12.007
"""

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from imainet import MhaSoniaRegressor, SoniaTransformer

# Reserve test data before tuning anything. Raw features are scaled only when
# the encoder fits. All candidates below use exactly the same hidden units.
X, y = load_diabetes(return_X_y=True, scaled=False)
X, X_test, y, y_test = train_test_split(X, y, test_size=0.2, random_state=5)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=17)
encoder = SoniaTransformer(max_nodes=50, random_state=3)

# A candidate contains h weights plus one bias for this single target.
# Each output weight multiplies a standardized hidden feature. A fixed bound
# of 1 can give large initial predictions when h grows. Auto uses sqrt(3/h).
# Change just one setting at a time to see the effect on validation error.
settings = [
    (3, 6, 1.0, "half_mse"),
    (30, 20, 1.0, "half_mse"),
    (30, 20, "auto", "half_mse"),
    (150, 50, "auto", "half_mse"),
    (150, 50, "auto", "mae"),
]
best_error = np.inf
for epoch, population, bound, objective in settings:
    model = MhaSoniaRegressor(
        encoder=encoder,
        optimizer="OriginalGWO",
        optimizer_params={"epoch": epoch, "pop_size": population},
        objective=objective,
        weight_bound=bound,
        random_state=5,
    ).fit(X_train, y_train)
    # Fitness is measured on standardized training targets. Compare models
    # with a shared external metric in original units, especially across losses.
    error = np.mean(np.abs(y_val - model.predict(X_val)))
    print(
        f"{epoch:3} x {population:2}  {model.best_solution_.size} variables  "
        f"bound ±{model.weight_bound_:.3f}  {objective} "
        f"{model.fitness_curve_[0]:.4f} -> {model.best_fitness_:.4f}  validation MAE {error:.2f}"
    )
    if error < best_error:
        best_error, best = error, model

# Refit the selected configuration on training plus validation rows.
# The learned width can change, so the search dimension is computed again.
best.fit(X, y)
print("Selected configuration", best.optimizer_params, best.objective_, best.weight_bound_)
print("Final test", best.evaluate(y_test, best.predict(X_test)))

# For a multi-seed comparison with PSO, DE and a bounded least-squares
# reference, run python examples/benchmark_mha.py --full.
