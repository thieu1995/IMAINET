From data to a fitted network
=============================

Install IMAINET in a Python 3.8+ environment. The examples below use
scikit-learn datasets that require no separate download.

.. code-block:: bash

   python -m pip install imainet==1.0.0
   python -c "import imainet; print(imainet.__version__)"

To run all 15 scripts, download the source archive from the
`1.0.0 release <https://github.com/thieu1995/IMAINET/releases/tag/v1.0.0>`_,
extract it and run ``python -m pip install .`` in its root. Start with
``python examples/first_steps.py``. The :doc:`examples` page includes
the complete scripts. For an offline copy of this guide, extract the
documentation ZIP from the release and open ``index.html``.

Start with a fixed comparison
-----------------------------

A SONIA layer learns prototypes from a matrix with one sample per row.
Its output has one column per prototype. A second layer maps those
responses to the target. Begin with ridge regression so the cost of
optimizing the output weights does not obscure the effect of growth.

.. doctest::

   >>> from sklearn.datasets import load_iris
   >>> from sklearn.model_selection import train_test_split
   >>> from imainet import RidgeSoniaClassifier, SoniaTransformer
   >>> X, y = load_iris(return_X_y=True)
   >>> train, test, labels, truth = train_test_split(
   ...     X, y, test_size=0.2, stratify=y, random_state=7)
   >>> layer = SoniaTransformer(max_nodes=30, stimulation_level=0.3)
   >>> model = RidgeSoniaClassifier(encoder=layer, alpha=1.0, random_state=7)
   >>> fitted = model.fit(train, labels)
   >>> responses = fitted.encoder_.transform(train)
   >>> responses.shape == (120, fitted.n_hidden_)
   True
   >>> fitted.weights_.shape == (fitted.n_hidden_ + 1, 3)
   True

The constructor receives a template. Each fit clones it. Inspect
``fitted.encoder_`` for the learned layer. Its ``centers_`` are in scaled
input units. To inspect the prototypes in the original Iris units use
``fitted.encoder_.scaler_.inverse_transform(fitted.encoder_.centers_)``
when scaling is enabled. A prototype can lie between training examples.

Select settings without using the test rows
-------------------------------------------

The following grid fits four settings on each of three training folds.
The best setting is then fitted again on all 120 development samples.
Ridge has no internal validation split. For trainers with an internal
split, see :doc:`training` before adding an external scaler.

.. doctest::

   >>> from sklearn.model_selection import GridSearchCV, StratifiedKFold
   >>> folds = StratifiedKFold(3, shuffle=True, random_state=7)
   >>> grid = {"encoder__stimulation_level": [0.2, 0.4], "alpha": [0.1, 1.0]}
   >>> search = GridSearchCV(model, grid, cv=folds, scoring="accuracy", error_score="raise")
   >>> result = search.fit(train, labels)
   >>> winner = result.best_estimator_
   >>> predictions = winner.predict(test)
   >>> winner.predict_proba(test).shape
   (30, 3)
   >>> print(winner.evaluate(truth, predictions))  # doctest: +ELLIPSIS
   {...}

Column ``i`` of the probability matrix corresponds to
``winner.classes_[i]``. A high maximum probability does not guarantee
calibration. Inspect class-specific errors when the classes are imbalanced.
For a pipeline named ``net``, prefix each grid key with ``net__``.
See :doc:`examples` for the complete pipeline.

Move to regression
------------------

Use a vector for a single target or a matrix with one column per target.
The output retains the original target shape. Training uses standardized
targets, while ``predict`` returns values in the original units.

.. doctest::

   >>> from sklearn.datasets import load_diabetes
   >>> from imainet import RidgeSoniaRegressor
   >>> X, y = load_diabetes(return_X_y=True, scaled=False)
   >>> train, test, labels, truth = train_test_split(X, y, random_state=7)
   >>> reg = RidgeSoniaRegressor(random_state=7).fit(train, labels)
   >>> reg.predict(test).shape == truth.shape
   True
   >>> print(reg.evaluate(truth, reg.predict(test), list_metrics=["MAE"]))  # doctest: +ELLIPSIS
   {...}

For regression, higher ``score`` means better R². Lower MAE means
smaller absolute errors. To rank candidates by MAE in GridSearchCV use
``scoring="neg_mean_absolute_error"`` and negate ``best_score_`` to report
a positive error. Keep the final test partition outside the search.

Choose the next experiment
--------------------------

* Compare Adam and ridge on identical folds in :doc:`examples`. Check how
  training budget and width affect direct weight search in :doc:`benchmark`.
* For uncertainty in repeated sensor readings, see :doc:`fuzzy`. For
  sequence data that must preserve order, see :doc:`dynamic`.
* If inference cost matters, choose a budget in :doc:`pareto` and verify
  the resulting model in :doc:`deployment`.
