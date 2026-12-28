"""Check shared behavior across all public estimators."""

import numpy as np
import pytest
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.datasets import load_iris

import imainet


@pytest.mark.parametrize("name", imainet.__all__)
def test_estimator_api(name):
    model = getattr(imainet, name)()
    if hasattr(model, "optimizer"):
        model.set_params(optimizer_params={"epoch": 2, "pop_size": 5})
    if hasattr(model, "random_state"):
        model.set_params(random_state=7)
    X, y = load_iris(return_X_y=True)
    order = np.random.RandomState(9).permutation(len(y))
    X, y = X[order], y[order]
    method = "transform" if name.endswith("Transformer") else "predict"
    with pytest.raises(NotFittedError):
        getattr(model, method)(X)
    assert model.fit(X, y) is model
    with pytest.raises(ValueError):
        getattr(model, method)(X[:, :2])
    if method == "transform":
        expected = model.transform(X)
        np.testing.assert_allclose(expected, clone(model).fit_transform(X))
        return
    if is_classifier(model):
        binary = np.where(y > 0, "yes", "no")
        proba = cross_val_predict(model, X, binary, cv=2, method="predict_proba")
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    else:
        multi = np.column_stack((y, X[:, 0]))
        if name == "FeedbackSsnnRegressor":
            # A sequence must be forecast in order from a preceding block.
            pred = model.fit(X[:100], multi[:100]).predict(X[100:])
            multi = multi[100:]
        else:
            pred = cross_val_predict(model, X, multi, cv=KFold(2))
        assert np.isfinite(pred).all() and pred.shape == multi.shape


def test_optimizer_isolation():
    from mealpy import PSO

    X, y = load_iris(return_X_y=True)
    optimizer = PSO.OriginalPSO(epoch=3, pop_size=8)
    net = imainet.MhaSoniaRegressor(optimizer=optimizer, random_state=8)
    state = np.random.get_state()
    expected = net.fit(X, y).weights_.copy()
    assert len(net.fitness_curve_) == 3 and optimizer.problem is None
    np.testing.assert_allclose(expected, net.fit(X, y).weights_)
    np.testing.assert_array_equal(np.random.get_state()[1], state[1])
    with pytest.raises(ValueError, match="parallel"):
        net.set_params(mode="thread").fit(X, y)


def test_validation_outliers_excluded():
    X = np.arange(60.0).reshape(-1, 1)
    y = X.ravel() ** 2
    params = dict(epoch=2, pop_size=6)
    model = imainet.HybridSoniaRegressor(shuffle=False, random_state=8, optimizer_params=params)
    original = model.fit(X, y).best_solution_.copy()
    X[-10:] = 1e5
    y[-10:] = 1e6
    model.fit(X, y)
    assert model.encoder_.scaler_.scaler_.data_max_[0] == 47
    np.testing.assert_allclose(original, model.best_solution_)
