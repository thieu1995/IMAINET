import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from imainet import SoniaRegressor, SoniaClassifier, DataTransformer, SoniaTransformer


def test_regression_validation_and_seed():
    X = np.linspace(0, 1, 100)[:, None]
    y = np.hstack([X, X**2])
    net = SoniaRegressor(validation_fraction=0.2, shuffle=False, random_state=0, patience=8)
    pred = net.fit(X, y).predict(X)
    assert pred.shape == y.shape
    assert net.encoder_.scaler_.scaler_.data_max_[0] == X[79, 0]
    np.testing.assert_allclose(net.target_scaler_.mean_[0], np.mean(y[:80, 0]))
    np.testing.assert_allclose(pred, net.fit(X, y).predict(X))
    assert net.score(X[:80], y[:80]) > 0.9
    net.set_params(validation_fraction=None).fit(X, y[:, 0])
    assert net.n_train_ == 100
    assert net.evaluate(y[:, 0], net.predict(X))["R2"] > 0.9


def test_classification_pipeline():
    X, y = load_iris(return_X_y=True)
    y = np.array(["a", "b", "c"])[y]
    net = SoniaClassifier(encoder=SoniaTransformer(scaling=None), random_state=13)
    pipe = make_pipeline(DataTransformer(), net)
    grid = GridSearchCV(pipe, {"soniaclassifier__encoder__stimulation_level": [0.25, 0.4]}, cv=3)
    grid.fit(X, y)
    assert grid.best_score_ > 0.85
    assert np.mean(cross_val_score(pipe, X, y, cv=3)) > 0.85
    np.testing.assert_allclose(grid.predict_proba(X).sum(axis=1), 1)
    assert net.evaluate(y, grid.predict(X))["AS"] > 0.9
