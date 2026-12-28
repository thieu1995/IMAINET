import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.metrics import log_loss
from imainet import ParetoSsnnClassifier, ParetoSsnnRegressor, SoniaTransformer
from imainet.pareto import _front, _rank_and_crowding


def test_rank_crowding_and_archive_ties():
    costs = np.array([[0.4, 1], [0.25, 2], [0.1, 4], [0.25, 3], [0.25, 2], [0.4, 5]])
    ranks, crowding = _rank_and_crowding(costs)
    np.testing.assert_array_equal(ranks, [0, 0, 0, 1, 0, 2])
    assert np.isinf(crowding[[0, 2]]).all()
    np.testing.assert_array_equal(_front(costs), [0, 1, 2])


def test_archive_is_reproducible_and_matches_validation_predictions():
    X, y = load_iris(return_X_y=True)
    order = np.random.default_rng(42).permutation(len(X))
    X, y = X[order], y[order]
    net = ParetoSsnnClassifier(shuffle=False, random_state=8, generations=4, pop_size=10).fit(X, y)
    other = clone(net).set_params(n_jobs=2).fit(X, y)
    np.testing.assert_allclose(net.pareto_front_, other.pareto_front_)
    np.testing.assert_array_equal(net.pareto_masks_, other.pareto_masks_)
    assert net.encoder_.counts_.sum() == net.n_train_ == 120
    assert np.all(np.diff(net.pareto_front_[:, 0]) < 0)
    assert np.all(np.diff(net.pareto_front_[:, 1]) > 0)
    for i, (error, width) in enumerate(net.pareto_front_):
        net.select_solution(i)
        assert net.n_hidden_ == width
        assert log_loss(y[120:], net.predict_proba(X[120:])) == pytest.approx(error)
    with pytest.raises(ValueError, match="index"):
        net.select_solution(-1)


def test_one_node_and_multiple_targets():
    X = np.arange(20.0)[:, None]
    y = np.hstack([X, X**2])
    model = ParetoSsnnRegressor(
        encoder=SoniaTransformer(max_nodes=1), selection="balanced", random_state=1, shuffle=False
    ).fit(X, y)
    assert model.n_evaluations_ == 1 and model.pareto_front_.shape == (1, 2)
    err = (model.predict(X[16:]) - y[16:]) / model.target_scaler_.scale_
    assert model.pareto_front_[0, 0] == pytest.approx(np.mean(np.sum(err**2, axis=1)) / 2)
