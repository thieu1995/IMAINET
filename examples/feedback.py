"""Forecast a complete future block using known inputs and predicted outputs.

Hussain, Al-Jumeily and Al-Askar (2015) describe the Jordan feedback path
in DSMIA, section III. See https://researchonline.ljmu.ac.uk/id/eprint/1766/1/211.pdf
This example borrows that path and trains a SONIA readout by teacher forcing.
It is an IMAINET extension, not a replication of the paper's training algorithm.
"""

import numpy as np
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from imainet import FeedbackSsnnRegressor, MhaSoniaRegressor, RidgeSoniaRegressor, SoniaTransformer


def predict_block(model, X):
    # predict() on the feedback model compares independent next-step scenarios.
    # forecast() chains predictions so the context advances within this block.
    if isinstance(model, FeedbackSsnnRegressor):
        return model.forecast(X)
    return model.predict(X)


def negative_block_mae(model, X, y):
    return -np.mean(np.abs(y - predict_block(model, X)))


# A simple simulated system with inertia. The input is a scheduled control
# signal, known for the entire horizon. The future response is unknown.
rng = np.random.default_rng(42)
X = rng.uniform(-1, 1, (240, 1))
y = np.zeros(len(X))
for t in range(1, len(X)):
    y[t] = 0.8 * y[t - 1] + 0.4 * X[t, 0] + rng.normal(0, 0.02)

# Reserve the final 24 responses. Within each fold, the first prediction
# receives the final observed training output. Later steps receive predictions.
X_train, X_future = X[:-24], X[-24:]
y_train, y_future = y[:-24], y[-24:]
cv = TimeSeriesSplit(n_splits=4, test_size=24)
encoder = SoniaTransformer(stimulation_level=0.3, max_nodes=15)
ridge = RidgeSoniaRegressor(encoder=encoder, random_state=8)
search = MhaSoniaRegressor(
    encoder=encoder, optimizer_params={"epoch": 80, "pop_size": 25}, objective="mae", random_state=8
)
models = [ridge, FeedbackSsnnRegressor(ridge), FeedbackSsnnRegressor(search)]
errors = []
for model in models:
    mae = -cross_val_score(model, X_train, y_train, cv=cv, scoring=negative_block_mae, error_score="raise")
    print(type(model).__name__, type(getattr(model, "regressor", model)).__name__, mae.round(3))
    errors.append(mae.mean())

# Forecast all 24 steps in one call. Predicting each row separately would
# restart the context from the end of training every time.
best = models[int(np.argmin(errors))].fit(X_train, y_train)
forecast = predict_block(best, X_future)
print("24-step test MAE", np.mean(np.abs(forecast - y_future)))
