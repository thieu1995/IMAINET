import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from imainet import SoniaTransformer, DataTransformer


def test_stimulation_and_adaptation():
    layer = SoniaTransformer(
        scaling=None, random_state=0, mutation=None, positive_number=0.5, activation="identity"
    ).fit([[0], [0.2]])
    np.testing.assert_allclose(layer.centers_, [[0.02]])
    np.testing.assert_allclose(layer.transform([[1]]), [[0.98]])
    X = np.arange(10).reshape(-1, 1)
    layer.set_params(max_nodes=3).fit(X)
    assert layer.n_hidden_ == 3 and layer.counts_.sum() == 10


@pytest.mark.parametrize("method", ["minmax", "standard", "robust"])
def test_scaling(method):
    X = np.arange(12.0).reshape(-1, 2)
    scaler = DataTransformer(method)
    scaled = scaler.fit_transform(X)
    np.testing.assert_allclose(scaler.inverse_transform(scaled), X, atol=1e-12)


@pytest.mark.parametrize("mutation", ["mean", "uniform"])
def test_gap_mutation(mutation):
    X = np.array([0.0] * 10 + [0.3, 0.9, 1.0]).reshape(-1, 1)
    layer = SoniaTransformer(stimulation_level=0.05, mutation=mutation, random_state=1)
    z = layer.fit_transform(X)
    assert layer.n_hidden_ > layer.n_constructed_
    np.testing.assert_allclose(z, clone(layer).fit_transform(X))
    assert make_pipeline(layer, Ridge()).fit(X, X.ravel()).score(X, X.ravel()) > 0.75


def test_immune_only():
    from imainet import ImmuneSsnnTransformer

    X = np.array([0.0] * 10 + [0.3, 0.9, 1.0]).reshape(-1, 1)
    layer = ImmuneSsnnTransformer(stimulation_level=0.05, random_state=1).fit(X)
    assert layer.n_hidden_ == layer.n_constructed_ == 4
