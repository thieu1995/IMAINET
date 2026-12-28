How the network grows
=====================

Construction
------------

The default encoder scales each feature to the training range and selects
a random training row as the first prototype. It scans rows in order.
Let d be the Euclidean distance from x to the nearest prototype w.

* If d is smaller than ``stimulation_level``, move the winner toward x by
  ``min(1, positive_number * d) * (x - w)``.
* Otherwise, append x and restart the scan. At ``max_nodes``, skip unmatched
  rows and finish the scan. Existing matches can still adapt.

Each restart grows the layer by one unit, so there are at most
``max_nodes - 1`` restarts. A smaller threshold tends to grow more units.
If every fit hits the cap, increase the threshold or check feature scaling.
The scan is order sensitive.

Mutation
--------

SONIA counts nearest-center assignments, adds distinct lower and upper
training corners, and sorts the units along each input coordinate. For
each adjacent pair, both hit counts must be below the floor of samples
per constructed unit. If the distance also exceeds ``distance_level``,
insert the midpoint (mean) or a coordinate-wise random interpolation
(uniform). Each coordinate uses a snapshot of the current units.
The total cap applies throughout. Final counts include all training samples.

Compared with the thesis code, IMAINET clips adaptation to avoid overshoot,
uses observed training extrema in place of fixed zero and one corners,
recounts assignments before mutation, and prevents duplicate insertions.
These adaptations affect numerical reproduction of historical experiments.

Encoder choices
---------------

* ``SoniaTransformer`` performs both phases. Set ``mutation=None`` to skip
  all artificial units. Inspect ``n_constructed_``, ``n_hidden_``,
  ``centers_`` and ``counts_``. Centers are in scaled input coordinates.
* ``ImmuneSsnnTransformer`` exposes the construction-only design.
* ``SomSsnnTransformer`` moves the winner by a fraction min(d, 1).
  It also updates neighbors with a Gaussian weight based on squared
  center distance divided by ``gauss_width``. All neighbors participate
  below five units. Otherwise ``neighbourhood_density`` sets their fraction.

* ``GridSoniaTransformer`` refines a fixed set of grown units with
  batch map updates. See :doc:`research` for the grid illustration.
* ``FuzzySoniaTransformer`` uses triangular overlap in place of a
  distance activation. See :doc:`fuzzy` for sensor packing and matching.

The default identity response returns the distance itself. ELU has the
same value for nonnegative distances. Other choices are tanh, sigmoid
and Gaussian, with Gaussian response exp(-0.5 * (d / stimulation_level)^2).
Narrow Gaussian responses can vanish in high dimensions. Each network
standardizes hidden columns using training statistics. The standalone
transformers return the activated distances directly.

Output training
---------------

Output weights have shape (hidden units + 1, outputs). The last row is
the bias. Regression uses standardized targets and reverses the transformation
in predict. Classification uses one-hot targets and softmax scores in
``classes_`` order. Ridge classifiers fit one-hot targets by least squares.
Their probabilities are not calibrated.

**Sonia** uses mini-batch Adam. The loss is half the mean squared Euclidean
error per row or mean cross entropy. **RidgeSonia** fits a ridge model
with positive regularization ``alpha``. Start here to establish a baseline.

**MhaSonia** learns the layer once, then searches a flat vector of all
weights and biases within plus or minus ``weight_bound``. It minimizes
the training loss. MhaSoniaRegressor defaults to a width-dependent bound
and accepts half_mse or mae. See :doc:`benchmark` for the measured effect.
The dimension increases with the number of hidden
units and outputs. A small population can perform poorly in this space.

**HybridSonia** starts Adam at the best search vector. The initial solution
is checkpoint zero. The gradient phase may leave the original bounds.
Compare ``best_solution_`` with the final ``weights_``.

**PrunedSonia** uses one variable in [0, 1] per original unit. Values at
least 0.5 keep the unit. An empty mask keeps the highest value. Each
candidate fits ridge on training columns and minimizes validation loss
plus ``size_penalty`` times the retained fraction. Inspect ``support_`` and
``n_hidden_``. Only the retained units are evaluated at prediction time.
See :doc:`deployment` for the index mapping and scaling statistics.

**StructureSsnn** searches three continuous values in ``stimulation_bounds``,
``adaptation_bounds`` and ``log_alpha_bounds`` (base 10). Each evaluation
rebuilds the encoder from the same training rows and seed and solves
ridge. The validation loss receives a penalty of ``size_penalty`` times
the ratio of current width to maximum width. The best settings are
available as ``growth_params_`` and ``alpha_``. This search has the smallest
fixed dimension for large layers but incurs repeated construction costs.
