API reference
=============

Import all public classes directly from ``imainet``. Parameters are
available through ``get_params`` and ``set_params``. Supply an explicit
encoder instance to tune nested options with ``encoder__max_nodes`` on
trainers that accept one. Dynamic SSNN takes its growth parameters directly.
Use ``max_nodes`` on Dynamic SSNN and ``regressor__alpha`` on a feedback
model wrapping an explicit ridge regressor.

Parameters by stage
-------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Parameter
     - Effect and tuning advice
   * - ``stimulation_level``
     - Positive growth threshold in scaled feature space. Try a larger
       value when all folds reach the cap. Also controls Gaussian width.
   * - ``positive_number``
     - Positive adaptation factor. Higher values move a matched prototype
       faster. Hold the input order fixed when comparing values.
   * - ``max_nodes``, ``mutation``
     - The positive integer cap includes artificial units. Use ``None``
       to skip mutation or choose ``"mean"`` or ``"uniform"`` for the
       extra units. ``distance_level`` controls the gap threshold.
   * - ``alpha``
     - Positive penalty on ridge coefficients. The bias is unpenalized.
       Try a logarithmic grid, for example 0.01, 0.1, 1 and 10.
   * - ``epochs``, ``batch_size``, ``learning_rate``
     - Adam passes over the training rows, rows per update and step size.
       A positive ``patience`` stops after that many epochs without improvement.
   * - ``optimizer_params``
     - MEALPY dictionary with singular ``epoch`` and ``pop_size``. Optimizers
       accept different extra options. See :doc:`training` for execution modes.
   * - ``generations``, ``pop_size``, ``n_jobs``
     - Pareto offspring rounds, masks per population (at least two), and
       positive number of evaluation threads. The default uses one thread.
   * - ``selection``, ``keep_archive``
     - Pareto chooses ``"error"``, ``"balanced"`` or ``"smallest"``.
       By default the selected model is compact. See :doc:`deployment`
       for previewing a different row or imposing a hard budget.

Inspect a fitted static network
-------------------------------

For n rows, d input columns, h retained units and k outputs, inspect the
following attributes. For classification k is the number of classes.
For regression k is the number of targets, including one for a vector.

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Attribute
     - Interpretation
   * - ``n_features_in_``
     - d, the input width before encoding. A single sample still needs
       a two-dimensional array with shape (1, d).
   * - ``n_train_``, ``n_validation_``
     - Rows used for fitting and internal selection. Their sum is n.
   * - ``encoder_``, ``hidden_scaler_``
     - Fitted encoder and column standardizer. During Pareto preview the
       encoder may be wider than h. Apply the mask after standardization.
   * - ``weights_``
     - Shape (h + 1, k). Apply the first h rows to standardized responses,
       then add the last row as a bias.
   * - ``classes_`` or ``target_scaler_``
     - Probability column order for classifiers or fitted target
       standardization for regressors.
   * - ``loss_curve_``, ``best_epoch_``
     - Adam monitored losses and restored epoch. Epoch zero denotes the
       initial weights, which are outside the curve.
   * - ``best_solution_``, ``fitness_curve_``
     - MEALPY search vector and best objective per iteration. A hybrid
       fit can change the weights further in its Adam phase.

Troubleshooting
---------------

* **Unknown nested parameter** — pass an explicit encoder object when
  tuning ``encoder__...``. The default ``None`` has no nested parameters.
* **Too few examples per class** — check class counts in the smallest
  training fold and the size of its inner validation split. Reduce the
  number of folds or collect more samples for rare labels.
* **A zero or nearly constant response** — check units and scaling first.
  Compare identity distances with Gaussian activation in :doc:`methods`.
* **Cannot switch Pareto rows** — check ``archive_available_``. To explore
  after automatic pruning, refit with ``keep_archive=True``.
* **Poor sequential scores** — verify that the scorer uses the correct
  state transitions. See :doc:`dynamic` for contiguous blocks and
  :doc:`examples` for output feedback.

Classes and methods
-------------------

.. automodule:: imainet
   :members:
   :imported-members:
   :inherited-members: BaseEstimator
   :exclude-members: get_metadata_routing, set_score_request, set_output, fit_transform, score
