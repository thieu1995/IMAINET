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
