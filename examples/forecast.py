"""One-step forecasts with lagged observations and chronological validation.

For a financial forecasting application of immune-based hidden units see
Al-Jumeily and Hussain (2015), https://doi.org/10.1080/23311916.2014.985005
This tutorial uses generated measurements and PSO plus Adam.
"""

import numpy as np
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from imainet import HybridSoniaRegressor, SoniaTransformer

time = np.arange(240)
series = np.sin(time * 2 * np.pi / 24) + 0.05 * np.random.default_rng(42).normal(size=len(time))
# Six observed values predict the seventh. Each next window may use a newly
# observed value. For a full block without intermediate observations, see feedback.py.
windows = np.lib.stride_tricks.sliding_window_view(series, 7)
X, y = windows[:, :-1], windows[:, -1]
X_train, X_test, y_train, y_test = X[:-24], X[-24:], y[:-24], y[-24:]
# PSO finds an initial readout. Adam then refines it. shuffle=False keeps the
# newest 20% within each training fold exclusively for checkpoint selection.
model = HybridSoniaRegressor(
    encoder=SoniaTransformer(activation="elu", stimulation_level=0.4),
    shuffle=False,
    validation_fraction=0.2,
    patience=8,
    random_state=8,
    optimizer="OriginalPSO",
    optimizer_params={"epoch": 30, "pop_size": 20},
)
# Expanding folds simulate re-training as more history arrives.
scores = cross_val_score(model, X_train, y_train, cv=TimeSeriesSplit(3), scoring="neg_mean_absolute_error")
print("Rolling validation MAE", -scores)
model.fit(X_train, y_train)
# Epoch zero means the original PSO readout won on internal validation.
print("Best Adam checkpoint", model.best_epoch_)
print("Training and validation sizes", model.n_train_, model.n_validation_)
print("One-step test metrics", model.evaluate(y_test, model.predict(X_test)))
