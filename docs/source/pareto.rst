Pareto optimization for SSNN
=============================

**Use this when** you want to compare several output widths before choosing
a model. ``ParetoSsnnRegressor`` and ``ParetoSsnnClassifier`` learn a set
of alternatives in a single fit. Each alternative connects a subset of
the original hidden units to a ridge readout.

What comes from NSGA-II
-----------------------

Deb, Pratap, Agarwal and Meyarivan, `A fast and elitist multiobjective
genetic algorithm: NSGA-II <https://doi.org/10.1109/4235.996017>`_,
IEEE Transactions on Evolutionary Computation 6(2), 182–197 (2002),
section III, describes the following selection rules.

* A dominates B if A is at least as good in every objective and strictly
  better in at least one. Rank the nondominated candidates first, remove
  them and repeat to obtain the subsequent fronts.
* Within a front, prefer solutions with more space between their neighbors
  in objective space. We sum normalized neighbor gaps. For each objective
  with nonzero range, boundary members receive infinite distance.
* Choose parents by binary tournament on rank and then crowding distance.
  Combine parents and offspring and retain the best population by the
  same ordering. The algorithm can keep solutions with very different
  trade-offs across generations.

This NSGA-II implementation is local to IMAINET. MEALPY 3.1's standard
Target reduces multiple values to a weighted scalar fitness. The Pareto
trainers compare both objectives directly. For a single penalized objective
with a user-selected MEALPY optimizer, use ``PrunedSonia`` instead.

How IMAINET formulates the problem
----------------------------------

1. Split off validation rows before learning any model statistics. Fit the
   chosen encoder once on training rows. The default comes from
   `SONIA <https://doi.org/10.1016/j.asoc.2004.10.008>`_. A binary mask
   says which standardized hidden columns feed the readout.
2. Fit ridge (penalty ``alpha``) for every distinct mask on training rows.
   Minimize validation loss and the count of active columns. Regression
   loss is half the mean over samples of the sum of squared errors across
   standardized targets. Classification loss is mean cross entropy of
   softmax scores. The fitted weights never use validation rows.
3. Initialize masks with sizes ranging from one to the full width. Use
   uniform crossover and flip each bit with probability 1/width. Repair
   an all-zero child by enabling one random unit. The initial population
   and each of ``generations`` offspring populations contain ``pop_size``
   masks. Repeated masks reuse a cached score. All random draws use the
   estimator's derived seed. Set ``n_jobs`` to a positive thread count
   for candidate evaluations. One thread is the default.
4. Keep an archive over all evaluated masks, including solutions that
   left the population. For equal objective pairs retain the first mask.
   The observed front is an approximation. An exhaustive search would
   need to compare up to two to the power of the width minus one masks.

Reading and choosing the front
-------------------------------

``pareto_front_`` stores pairs (validation loss, active units) in increasing
width order. With ``keep_archive=True``, ``pareto_masks_`` and
``pareto_weights_`` use the same row order. ``n_evaluations_`` counts distinct masks. The selected model exposes
``selected_index_``, ``support_``, ``n_hidden_`` and ``weights_``.

* ``selection="error"`` takes the lowest validation loss by default.
* ``selection="smallest"`` chooses the fewest active units.
* ``selection="balanced"`` scales each objective to [0,1] over this front
  and chooses the point nearest the ideal origin. A constant objective
  contributes zero. Ties favor smaller models.

By default, fit finalizes the selected row. To inspect alternatives, set
``keep_archive=True`` in the constructor, then call
``select_solution(i, keep_archive=True)`` to preview a row. Finalize with
``select_solution(i)`` to remove unused nodes and alternative readouts.
The next fit starts a new search. See :doc:`deployment` for a worked
comparison. Decide your budget
before inspecting test predictions. Repeatedly choosing among models on
the test set compromises the final estimate. For performance comparisons,
repeat the entire selection procedure inside each outer CV fold.

.. image:: pareto_front.png
   :alt: Observed validation losses for one to eight active units on Diabetes

In the example, the balanced solution uses three units. The eight-unit
budget admits a model with lower validation loss. The horizontal axis
counts the prototypes evaluated after finalization. Width is a proxy for
cost. Measure latency and memory separately on your own workload.

Run the tutorial
----------------

Run ``python examples/pareto_ssnn.py --plot front.png``. Try a lower
predefined budget and examine the validation front before evaluating
a final model on fresh data.

.. literalinclude:: ../../examples/pareto_ssnn.py
   :language: python
