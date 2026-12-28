Pruning and saving a fitted network
===================================

The same output can be computed without evaluating inactive prototypes.
Each standard SONIA response depends on a single prototype, and each
fuzzy response on one triangle per sensor for that prototype. After
training, the hidden standardizer acts on each column independently.
Selecting prototypes **before** computing responses therefore preserves
the columns used by the fitted readout. The grid and neighborhood updates
have already finished. Running them again would change the model.

Choose a lifecycle
------------------

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Goal
     - Action
     - Stored state after the action
   * - Fit a compact Pareto model
     - Use the default ``keep_archive=False``. Choose ``selection`` before fit.
     - Only the chosen prototypes and readout, plus diagnostic metadata.
   * - Inspect alternatives
     - Fit with ``keep_archive=True``. Preview row i with
       ``select_solution(i, keep_archive=True)``.
     - All prototypes, masks and readouts. Prediction computes all responses
       and selects the active columns.
   * - Finalize the current preview
     - Call ``select_solution()``, or supply an index to finalize a different row.
     - The same estimator now contains a compact layer. Other solutions
       require another fit.
   * - Use one MEALPY objective
     - Fit ``PrunedSoniaClassifier`` or ``PrunedSoniaRegressor``.
     - Automatic compaction after the penalized search. No Pareto archive.

An example with a hard budget
-----------------------------

Choose the limit in advance. The front is ordered from smallest to largest
and validation loss strictly decreases. A one-unit candidate is always
evaluated. The last row within a positive limit therefore minimizes
observed loss under that limit. The limit need not be reached exactly.

.. doctest::

   >>> import numpy as np
   >>> from sklearn.datasets import load_iris
   >>> from sklearn.model_selection import train_test_split
   >>> from imainet import ParetoSsnnClassifier
   >>> X, y = load_iris(return_X_y=True)
   >>> train, test, labels, truth = train_test_split(X, y, stratify=y, random_state=5)
   >>> net = ParetoSsnnClassifier(keep_archive=True, random_state=5).fit(train, labels)
   >>> budget = 4
   >>> index = np.flatnonzero(net.pareto_front_[:, 1] <= budget)[-1]
   >>> preview = net.select_solution(index, keep_archive=True)
   >>> before = preview.predict_proba(test)
   >>> compact = net.select_solution()
   >>> compact is net and not net.archive_available_
   True
   >>> net.encoder_.n_hidden_ == net.hidden_scaler_.n_features_in_ <= budget
   True
   >>> np.testing.assert_allclose(before, net.predict_proba(test), atol=1e-12)

Selection mutates the estimator. Assigning the return value to another
variable does not preserve a copy. To compare several budgets, preview
them on validation data and finalize only once. The constructor parameter
``keep_archive`` controls the **next fit**. Read ``archive_available_``
for the current state. When using GridSearchCV, finalize the fitted
``best_estimator_`` or its fitted pipeline step.

Trace a deployed unit
---------------------

* ``n_hidden_before_pruning_`` gives the original width. The Boolean
  ``support_`` has this length. Original indices are
  ``np.flatnonzero(net.support_)``. For example, surviving indices
  [2, 5, 9] map to rows [0, 1, 2] in the compact encoder and readout.
  The final readout row remains the bias.
* ``n_hidden_`` gives the active width. The compact encoder, hidden means,
  variances and scales keep those columns in their original order. Input
  and target scaling are unchanged. Do not apply ``support_`` a second time.
* ``counts_`` keeps original training assignments for surviving centers.
  Its sum can be smaller than ``n_train_``. The grid keeps its original
  coordinates, so gaps are possible. Fuzzy encoders also retain the
  corresponding triangle endpoints.
* ``pareto_front_`` and ``selected_index_`` remain for auditing.
  ``pareto_masks_`` and ``pareto_weights_`` exist only during exploration.
  The retained numbers alone cannot reconstruct discarded prototypes.

Save and restore
----------------

Save the complete fitted pipeline if preprocessing lives outside the
estimator. Record Python and dependency versions alongside the artifact.
Only load trusted files in a matching environment. This round trip uses
an in-memory buffer so running the tutorial leaves no files behind.

.. doctest::

   >>> import io, joblib
   >>> buffer = io.BytesIO()
   >>> files = joblib.dump(net, buffer)
   >>> position = buffer.seek(0)
   >>> restored = joblib.load(buffer)
   >>> np.testing.assert_allclose(restored.predict_proba(test), before, atol=1e-12)

For a file, replace the buffer with a path such as ``"iris.joblib"``
in both calls. Loading a saved model restores learned parameters.
Cloning with scikit-learn creates an unfitted template.

Measure inference separately from search
-----------------------------------------

Run ``python examples/pareto_pruning.py --budget 6``. A local Python 3.11
run with 1,024 held-out rows produced these measurements.

.. list-table::
   :header-rows: 1

   * - Quantity
     - Preview
     - Finalized
   * - Computed units
     - 96
     - 6
   * - Uncompressed pickle bytes
     - 28,448
     - 3,826
   * - Median milliseconds per batch
     - 0.590
     - 0.306
   * - Test MAE
     - 54.188313
     - 54.188313

The largest prediction difference was about 1.71 × 10⁻¹³. Small numerical
differences can arise from floating-point matrix operations. The preview
size includes all alternative readouts. Pickle bytes measure serialized
size, not peak resident memory. Batch size, input width, BLAS and hardware
affect timing. With few removed nodes, fixed preprocessing costs can
dominate. Fit time still includes full-layer construction and search.

.. literalinclude:: ../../examples/pareto_pruning.py
   :language: python
