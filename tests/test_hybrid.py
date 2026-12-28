import numpy as np
import pytest
from sklearn.datasets import load_iris
from imainet import HybridSoniaClassifier, HybridSoniaRegressor


@pytest.mark.parametrize("cls", [HybridSoniaRegressor, HybridSoniaClassifier])
def test_local_refinement(cls):
    X, y = load_iris(return_X_y=True)
    net = cls(optimizer_params={"epoch": 2, "pop_size": 5}, random_state=5, validation_fraction=None)
    net.fit(X, y)
    assert min(net.loss_curve_) < net.best_fitness_
    assert net.best_epoch_ == np.argmin(net.loss_curve_) + 1
    assert not np.array_equal(net.best_solution_, net.weights_.ravel())
    net.set_params(validation_fraction=0.2).fit(X, y)
    assert (net.n_train_, net.n_validation_) == (120, 30)
