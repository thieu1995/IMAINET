import os
import pickle
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from imainet import MhaSoniaRegressor, MhaSoniaClassifier

X, y = load_iris(return_X_y=True)
PARAMS = dict(epoch=3, pop_size=6)


@pytest.mark.parametrize("cls", [MhaSoniaClassifier, MhaSoniaRegressor])
def test_weight_dimension_and_repeatability(cls):
    model = cls(optimizer_params=PARAMS, random_state=0)
    model.fit(X, y)
    assert model.best_solution_.size == (model.n_hidden_ + 1) * (3 if cls == MhaSoniaClassifier else 1)
    assert np.all(np.diff(model.fitness_curve_) <= 0)
    np.testing.assert_allclose(model.weights_, clone(model).fit(X, y).weights_)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).predict(X), model.predict(X))


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_parallel_matches_swarm(mode):
    if mode == "process" and (os.cpu_count() or 1) < 3:
        pytest.skip("MEALPY requires at least three CPUs for two explicit process workers")
    model = MhaSoniaRegressor(mode="swarm", optimizer_params=dict(epoch=1, pop_size=5), random_state=8)
    expected = model.fit(X, y).weights_.copy()
    model.set_params(mode=mode, n_workers=2).fit(X, y)
    assert model.mode_ == mode and model.n_workers_ == 2
    np.testing.assert_allclose(expected, model.weights_)


def test_invalid_mode():
    with pytest.raises(ValueError, match="n_workers"):
        MhaSoniaClassifier(n_workers=2).fit(X, y)


def test_regression_objectives_and_auto_bound():
    model = MhaSoniaRegressor(optimizer_params=PARAMS, random_state=5, objective="mae").fit(X, y)
    assert model.weight_bound_ == pytest.approx(np.sqrt(3 / model.n_hidden_))
    assert np.abs(model.weights_).max() <= model.weight_bound_
    assert model.best_fitness_ == pytest.approx(np.mean(np.abs(y - model.predict(X))) / y.std())
    with pytest.raises(ValueError, match="objective"):
        model.set_params(objective="invalid").fit(X, y)
