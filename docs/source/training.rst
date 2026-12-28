Validation and reproducibility
==============================

Data boundaries
---------------

1. Hold out the final test set before any preprocessing or tuning. Split
   by group or time when observations are dependent.
2. Run cross-validation on the remaining data. Pass an unfitted encoder
   into the estimator. Pipeline steps are learned within each outer fold.
3. For Adam, optionally reserve a fraction of each training fold with
   ``validation_fraction``. Hybrid training defaults to 0.2. Pruning, Pareto search and
   structure search require this internal split. Ridge and direct weight
   search use all rows passed to fit.
4. Evaluate the selected estimator once on the final test set. Repeated
   model selection on that test set would bias the reported score.

The internal split precedes input scaling, growth, hidden standardization
and target standardization. Earlier pipeline steps see the entire outer
training fold. For isolated internal scaling, set ``encoder.scaling`` to
minmax, standard or robust. If an external scaler is used, set
``scaling=None`` and consider using outer CV alone for model selection.

Shuffled classification splits are stratified. Each class must have enough
samples to split. With ``shuffle=False`` the latest rows are reserved and
Adam preserves sample order. Use this with TimeSeriesSplit for forecasts.
For grouped data, the built-in split does not respect group boundaries.
Use grouped outer folds and disable internal validation where possible.

Adam monitors validation loss if available and training loss otherwise.
It restores the best weights even if ``patience=None`` disables early
stopping. ``loss_curve_`` records one monitored loss per epoch.
``best_epoch_`` may be zero. Internal validation rows stay outside final
weight fitting. Inspect ``n_train_`` and ``n_validation_``.

For :doc:`dynamic`, use an expanding time split and a scorer that calls
``predict_sequence`` on each contiguous validation block. For :doc:`pareto`,
use ``n_jobs`` for concurrent mask evaluations and select one point using
validation only. MEALPY execution modes below apply to the single-objective
trainers.

Seed and execution mode
-----------------------

Use an integer ``random_state`` on the estimator and a separate explicit
seed on your CV splitter. Each fit derives distinct seeds for splitting,
construction, MEALPY and Adam. An explicit encoder seed overrides the
construction seed. None requests fresh entropy. A mutable RandomState
advances between fits. For reproducible comparisons, fix library versions,
sample order, optimizer settings, modes and thread counts.

Pass a MEALPY class name such as ``OriginalGWO``, a class or an instance
as ``optimizer``. A fresh optimizer is constructed per fit from the
instance's registered parameters, with ``optimizer_params`` taking priority.
The defaults are 30 epochs and a population of 20. Adjust these to the
search dimension. ``fitness_curve_`` contains the global best objective per
iteration. Lower values are better. Compare models on outer scores because
the search objectives differ between trainers.

* ``single`` runs sequentially. An optimizer may update its population
  during an iteration.
* ``swarm`` runs synchronous batches sequentially.
* ``thread`` and ``process`` evaluate batches concurrently. Supply at least
  two workers within MEALPY's CPU limits. Two explicit process workers
  require at least three logical CPUs in MEALPY 3.1. An unsupported optimizer raises
  ValueError. Leave ``n_workers=None`` in sequential modes.

Use a main guard for process workers. Each process may copy training arrays.
Avoid nested process pools. Use either parallel CV or parallel MEALPY.
Small objectives often run faster sequentially. Set ``TQDM_DISABLE=1`` before
starting Python to suppress MEALPY 3.1 progress bars.
The example checks equality across synchronous modes for OriginalGWO.
Different algorithms and single-update schedules may yield different results.

Inspection and scoring
----------------------

Use ``score(X, y)`` for accuracy or R². Call ``evaluate(y, predict(X))``
for Permetrics classification accuracy and macro F1 or regression MAE,
RMSE and R². Pass ``list_metrics=["MAE"]`` to select metric names for
regression. Save the complete fitted model or pipeline with joblib to
retain preprocessing. Load only trusted files in a matching Python environment.
