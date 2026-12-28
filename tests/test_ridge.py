import numpy as np
from sklearn.datasets import load_iris
from sklearn.base import clone
from imainet import RidgeSoniaClassifier, RidgeSoniaRegressor


def test_ridge():
    X, y = load_iris(return_X_y=True)
    for cls in (RidgeSoniaClassifier, RidgeSoniaRegressor):
        model = cls(random_state=7).fit(X, y)
        assert model.score(X, y) > 0.9
        assert model.weights_.shape[0] == model.n_hidden_ + 1
        np.testing.assert_allclose(model.predict(X), clone(model).fit(X, y).predict(X))


def test_unpenalized_intercept_on_rank_deficient_features():
    from imainet.ridge import ridge_weights

    rng = np.random.default_rng(42)
    H = rng.normal(size=(8, 12))
    H[:, 0] = 1
    y = rng.normal(size=(8, 3)) + 15
    weights = ridge_weights(H, y, 0.4)
    residual = H.dot(weights[:-1]) + weights[-1] - y
    np.testing.assert_allclose(residual.sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(H.T.dot(residual) + 0.4 * weights[:-1], 0, atol=1e-12)
