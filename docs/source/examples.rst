Examples
========

Install the package and run each script from the repository root, starting
with ``python examples/first_steps.py``. All data are local or generated.

For uncertain sensors see :doc:`fuzzy`. For hidden-state memory and
chronological model selection see :doc:`dynamic`. For a multi-objective
search with a node budget see :doc:`pareto`. Measure its size and
prediction time with ``examples/pareto_pruning.py`` in :doc:`deployment`.

Trace a sensor reading
----------------------

Follow a prototype from construction through mutation to a ridge prediction.

.. literalinclude:: ../../examples/first_steps.py
   :language: python

Compare neighborhoods
---------------------

Pass --plot map.png to draw the before and after views in :doc:`research`.

.. literalinclude:: ../../examples/sonia_map.py
   :language: python

Tune a classification pipeline
------------------------------

Use nested parameters and isolate preprocessing within folds.

.. literalinclude:: ../../examples/classification.py
   :language: python

Train with MEALPY
-----------------

Change one search setting at a time and inspect the first and last fitness values.

.. literalinclude:: ../../examples/train_mha.py
   :language: python

Diagnose direct search
----------------------

See :doc:`benchmark` for 243 measurements and the interpretation of the loss gap.

.. literalinclude:: ../../examples/benchmark_mha.py
   :language: python

Plot the saved results
----------------------

Recreate both budget and bound comparisons without rerunning optimizers.

.. literalinclude:: ../../examples/plot_benchmark.py
   :language: python

Compare six regression recipes
------------------------------

Use the same splits to compare different training strategies.

.. literalinclude:: ../../examples/compare.py
   :language: python

Search the hidden layer
-----------------------

Compare a node mask with a variable-width construction rule.

.. literalinclude:: ../../examples/search_structure.py
   :language: python

Check parallel execution
------------------------

Run this as a script so process workers can import the main module.

.. literalinclude:: ../../examples/parallel.py
   :language: python

Predict one step at a time
--------------------------

Each new step can use the latest observed value.

.. literalinclude:: ../../examples/forecast.py
   :language: python

Predict an entire sequence
--------------------------

Use forecast for a sequence and predict for independent next-step scenarios.

.. literalinclude:: ../../examples/feedback.py
   :language: python
