import numpy as np
from sklearn.base import clone
from imainet import ImmuneSsnnTransformer, SomSsnnTransformer, MhaSoniaRegressor, SoniaRegressor


def test_ssnn():
    X = np.linspace(0, 1, 25)[:, None]
    immune = ImmuneSsnnTransformer(random_state=7, max_nodes=5)
    som = SomSsnnTransformer(random_state=7, max_nodes=5)
    for layer in (immune, som):
        layer.fit(X)
        assert layer.n_hidden_ == layer.n_constructed_
        assert layer.n_hidden_ <= 5
    assert not np.isclose(immune.centers_[0, 0], som.centers_[0, 0])
    for model in (
        SoniaRegressor(encoder=immune),
        MhaSoniaRegressor(encoder=som, optimizer_params={"epoch": 2, "pop_size": 5}),
    ):
        fitted = clone(model).fit(X, X.ravel())
        assert fitted.encoder_ is not model.encoder
        assert fitted.predict(X).shape == (25,)


def test_grid_cooperation():
    from imainet import GridSoniaTransformer

    # Two equal-sized groups. Each receives exp(-1/2) mass from the other.
    layer = GridSoniaTransformer(mutation=None, map_epochs=1, radius=1.0, random_state=0)
    layer.fit([[0], [1]])
    influence = np.exp(-0.5)
    np.testing.assert_allclose(layer.centers_.ravel(), np.array([influence, 1]) / (1 + influence))
    np.testing.assert_array_equal(layer.counts_, [1, 1])
