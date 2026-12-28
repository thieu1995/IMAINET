"""Learn SONIA by following a single input through both layers.

Start here. Run python examples/first_steps.py from the repository root.
Read Widyanto et al. (2005) for the B-cell construction and mutation idea
https://doi.org/10.1016/j.asoc.2004.10.008
For the author's SSNN adaptation see
https://github.com/thieu1995/code_master_thesis/blob/38eecb7c59888abed4fe0e54ec84d20e3232b966/utils/ClusterUtil/algorithm/immune.py
"""

import numpy as np
from imainet import RidgeSoniaRegressor, SoniaTransformer

# Imagine one sensor with a common reading of 0 and three rare readings.
# It already lies in [0, 1]. Each row is a sample, each column is a feature.
X = np.array([0.0] * 10 + [0.3, 0.9, 1.0])[:, None]
y = 2 * X[:, 0] + np.sin(3 * X[:, 0])

# 1. Construction. An input farther than the threshold from every prototype
# creates a new unit. Try raising 0.05 to 0.2. Which readings now share a unit?
layer = SoniaTransformer(
    scaling=None, stimulation_level=0.05, distance_level=0.5, activation="identity", random_state=1
)
layer.fit(X)
print("Units before mutation", layer.n_constructed_)
print("Centers after mutation", layer.centers_.ravel().round(3))
print("Training hits per center", layer.counts_)

# 2. Mutation. The rare centers .3 and .9 are more than .5 apart and have
# few hits. Mean mutation inserts .6. It can respond to a new reading even
# though no training example picked it. Compare mutation=None or "uniform".
query = np.array([[0.55]])
distances = layer.transform(query)[0]
winner = distances.argmin()
print("Distances from .55", distances.round(3))
print("Nearest center", layer.centers_[winner, 0])

# 3. Readout. The network clones and refits the layer and standardizes each
# distance column before fitting its output weights. All columns contribute.
model = RidgeSoniaRegressor(encoder=layer, alpha=0.1).fit(X, y)
H = model.encoder_.transform(query)
Z = model.hidden_scaler_.transform(H)
weights, bias = model.weights_[:-1], model.weights_[-1]
manual = model.target_scaler_.inverse_transform(Z.dot(weights) + bias)
np.testing.assert_allclose(manual.ravel(), model.predict(query))
print("Prediction in sensor target units", manual.item())

# This is an arithmetic walkthrough, not an estimate of test performance.
# See classification.py for an honest train/CV/test evaluation.
