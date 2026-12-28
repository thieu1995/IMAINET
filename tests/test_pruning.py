import pytest
from sklearn.datasets import load_iris
from imainet import PrunedSoniaClassifier, PrunedSoniaRegressor, SoniaTransformer


@pytest.mark.parametrize("cls", [PrunedSoniaClassifier, PrunedSoniaRegressor])
def test_pruning(cls):
    X, y = load_iris(return_X_y=True)
    net = cls(optimizer_params={"epoch": 3, "pop_size": 6}, random_state=0, size_penalty=0.5)
    net.fit(X, y)
    assert 0 < net.n_hidden_ == net.support_.sum() < net.n_hidden_before_pruning_
    assert net.n_hidden_ == net.encoder_.n_hidden_
    assert net.weights_.shape[0] == net.n_hidden_ + 1
    assert net.predict(X).shape == y.shape
    net.set_params(encoder=SoniaTransformer(max_nodes=1)).fit(X, y)
    assert net.n_hidden_ == 1
    with pytest.raises(ValueError, match="validation"):
        net.set_params(validation_fraction=None).fit(X, y)
