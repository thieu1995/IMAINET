import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.metrics import log_loss
from imainet import (
    ParetoSsnnClassifier,
    ParetoSsnnRegressor,
    SoniaTransformer,
    GridSoniaTransformer,
    ImmuneSsnnTransformer,
    SomSsnnTransformer,
    FuzzySoniaTransformer,
)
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
    net = ParetoSsnnClassifier(
        keep_archive=True, shuffle=False, random_state=8, generations=4, pop_size=10
    ).fit(X, y)
    other = clone(net).set_params(n_jobs=2).fit(X, y)
    np.testing.assert_allclose(net.pareto_front_, other.pareto_front_)
    np.testing.assert_array_equal(net.pareto_masks_, other.pareto_masks_)
    assert net.encoder_.counts_.sum() == net.n_train_ == 120
    assert np.all(np.diff(net.pareto_front_[:, 0]) < 0)
    assert np.all(np.diff(net.pareto_front_[:, 1]) > 0)
    for i, (error, width) in enumerate(net.pareto_front_):
        net.select_solution(i, keep_archive=True)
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


@pytest.mark.parametrize(
    "encoder",
    [
        SoniaTransformer,
        GridSoniaTransformer,
        ImmuneSsnnTransformer,
        SomSsnnTransformer,
        FuzzySoniaTransformer,
    ],
)
def test_compaction_preserves_probabilities_and_releases_units(encoder):
    X, y = load_iris(return_X_y=True)
    net = ParetoSsnnClassifier(
        encoder=encoder(max_nodes=20), keep_archive=True, generations=3, random_state=4
    ).fit(X, y)
    net.select_solution(0, keep_archive=True)
    expected = net.predict_proba(X)
    original = pickle.dumps(net)
    active = net.encoder_.transform(X)[:, net.support_]
    assert net.select_solution() is net
    assert not net.archive_available_
    assert not hasattr(net, "pareto_masks_") and not hasattr(net, "pareto_weights_")
    assert net.encoder_.n_hidden_ == net.hidden_scaler_.n_features_in_ == net.n_hidden_ == 1
    assert net.n_hidden_before_pruning_ == len(net.support_) > 1
    assert len(net.encoder_.get_feature_names_out()) == 1
    for name in ("counts_", "centers_", "grid_", "initial_centers_", "triangles_"):
        if hasattr(net.encoder_, name):
            assert len(getattr(net.encoder_, name)) == 1
    np.testing.assert_allclose(net.encoder_.transform(X), active)
    compact = pickle.dumps(net)
    assert len(compact) < len(original)
    np.testing.assert_allclose(pickle.loads(compact).predict_proba(X), expected, atol=1e-12)
    assert net.select_solution(0) is net
    with pytest.raises(ValueError, match="Refit"):
        net.select_solution(0, keep_archive=True)


def test_automatic_pruning_matches_manual_selection_and_clears_previous_fit():
    X, y = load_iris(return_X_y=True)
    targets = np.column_stack([y, X[:, 0]])
    model = ParetoSsnnRegressor(keep_archive=True, random_state=11, selection="balanced").fit(X, targets)
    assert len(model.pareto_front_) > 1
    expected = model.predict(X)
    mask = model.support_.copy()
    model.set_params(keep_archive=False).fit(X, targets)
    assert not model.archive_available_ and not hasattr(model, "pareto_masks_")
    np.testing.assert_array_equal(model.support_, mask)
    np.testing.assert_allclose(model.predict(X), expected, atol=1e-12)
    with pytest.raises(ValueError, match="keep_archive"):
        model.select_solution((model.selected_index_ + 1) % len(model.pareto_front_))
