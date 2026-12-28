import numpy as np
from sklearn.linear_model import LinearRegression
from imainet import FeedbackSsnnRegressor


def test_forecast_uses_previous_prediction_and_restarts():
    X = np.zeros((10, 1))
    y = np.arange(10.0)
    model = FeedbackSsnnRegressor(LinearRegression()).fit(X, y)
    np.testing.assert_allclose(model.predict(X[:3]), [10, 10, 10])
    for _ in range(2):
        np.testing.assert_allclose(model.forecast(X[:3]), [10, 11, 12])
