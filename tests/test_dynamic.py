import numpy as np
import pytest
from sklearn.base import clone
from imainet import DynamicSsnnRegressor, DynamicSsnnClassifier


def test_recurrence_and_restart():
    X = np.arange(30.0)[:, None]
    net = DynamicSsnnRegressor(random_state=7, context_weight=1.0).fit(X, X.ravel())
    original = net.last_state_.copy()
    query = np.array([[5.0], [7.0], [21.0]])
    forecast = net.forecast(query)
    np.testing.assert_allclose(forecast[:1], net.predict(query[:1]))
    np.testing.assert_allclose(forecast[:2], net.forecast(query[:2]))
    np.testing.assert_allclose(forecast, clone(net).fit(X, X.ravel()).forecast(query))
    np.testing.assert_array_equal(original, net.last_state_)
    assert not np.allclose(forecast[1:], net.predict(query)[1:])
    assert not np.allclose(forecast, net.predict_sequence(query, reset=True))
    with pytest.raises(ValueError, match="context_weight"):
        net.set_params(context_weight=-1).fit(X, X.ravel())


def test_no_feedback_matches_independent_probabilities():
    X = np.arange(25.0)[:, None]
    y = np.where(X[:, 0] > 10, "hi", "lo")
    net = DynamicSsnnClassifier(context_weight=0, random_state=4).fit(X, y)
    probs = net.predict_proba_sequence(X)
    np.testing.assert_allclose(probs, net.predict_proba(X))
    np.testing.assert_array_equal(net.predict_sequence(X), net.classes_[probs.argmax(axis=1)])
