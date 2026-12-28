import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.base import clone
from imainet import StructureSsnnRegressor, StructureSsnnClassifier, ImmuneSsnnTransformer


@pytest.mark.parametrize("cls", [StructureSsnnRegressor, StructureSsnnClassifier])
def test_structure(cls):
    X, y = load_iris(return_X_y=True)
    net = cls(
        encoder=ImmuneSsnnTransformer(max_nodes=12),
        optimizer_params={"epoch": 2, "pop_size": 5},
        random_state=5,
        mode="swarm",
    ).fit(X, y)
    assert len(net.best_solution_) == 3
    assert net.encoder_.stimulation_level == net.growth_params_["stimulation_level"]
    assert net.encoder_.counts_.sum() == net.n_train_
    assert net.encoder.random_state is None
    other = clone(net).set_params(mode="thread", n_workers=2).fit(X, y)
    np.testing.assert_allclose(other.predict(X), net.predict(X))
    assert other.best_fitness_ == pytest.approx(net.best_fitness_)
    with pytest.raises(ValueError, match="bounds"):
        net.set_params(stimulation_bounds=(1.0, 0.1)).fit(X, y)
