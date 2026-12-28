import numpy as np
import pytest
from imainet import FuzzySoniaTransformer


def test_fuzzy_overlap_and_degenerate_triangles():
    enc = FuzzySoniaTransformer(input_format="triangular", scaling=None).fit([[0, 2, 4, 7, 7, 7]])
    matches = enc.transform([[2, 3, 4, 7, 7, 7], [4, 5, 6, 8, 8, 8], [2, 2, 2, 7, 7, 7]])
    np.testing.assert_allclose(matches.ravel(), [5 / 6, 0.0, 1.0])
    with pytest.raises(ValueError, match="minimum"):
        enc.transform([[0, 2, 1, 0, 1, 2]])


def test_fuzzy_cluster_mean_with_shared_scaling():
    enc = FuzzySoniaTransformer(input_format="triangular", max_nodes=1).fit([[0, 1, 3], [2, 3, 4]])
    np.testing.assert_allclose(enc.triangles_, [[[0.25, 0.5, 0.875]]])
