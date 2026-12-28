Why did direct weight search struggle?
======================================

Reproduce the comparison
------------------------

Run ``python examples/benchmark_mha.py`` for a short diagnostic or
``python examples/benchmark_mha.py --full --csv results.csv`` for all 243 fits.
Use ``TQDM_DISABLE=1`` before starting Python to hide progress bars.
Download the :download:`individual fold results <mha_folds.csv>`.

We used scikit-learn Diabetes with raw features, a 20% holdout (seed 5)
and three shuffled folds (seed 5) on the other 353 rows. Each fold fits
a fresh encoder on training rows. We held its seed fixed across runs
and varied optimizer seeds (5, 17, 42). Every fold reached 50 units before
mutation. Results use Python 3.11, NumPy 2.4.6, scikit-learn 1.9.1 and
MEALPY 3.1.0 in single mode. No test rows were scored in this experiment.

The original example used only seed 5 and a budget of three epochs with
six individuals. GWO gave fold MAEs of 92.62, 75.29 and 131.62, averaging
99.84. This was an example budget. The library default is 30 epochs and 20
individuals. GWO searches 50 weights plus one bias here. Its original
three-epoch run had only six initial candidates and 18 updates.

.. image:: mha_comparison.png
   :alt: Validation MAE by budget at bound one and by bound at 150 epochs and population 50

What changed?
-------------

Each cell gives mean validation MAE in original target units over nine
fold and seed combinations. Lower is better. The first three rows isolate
budget. The next four vary the symmetric bound at a fixed budget. The
last row changes only the training objective relative to the preceding row.

.. csv-table::
   :header: "Epochs", "Population", "Bound", "Objective", "GWO", "PSO", "DE"

   3, 6, 1, half_mse, 92.46, 91.19, 110.07
   30, 20, 1, half_mse, 49.24, 66.50, 54.76
   150, 50, 1, half_mse, 44.81, 51.39, 47.18
   150, 50, 2, half_mse, 47.12, 64.20, 53.77
   150, 50, 0.30, half_mse, 44.61, 44.93, 44.45
   150, 50, 0.15, half_mse, 44.50, 44.75, 44.95
   150, 50, auto, half_mse, 44.54, 45.43, 45.33
   150, 50, auto, mae, 44.40, 44.96, 44.82

At the default 30 by 20 budget, auto bounds gave 44.92 (GWO), 47.03
(PSO) and 46.19 (DE) with half_mse. For the last row, the standard
deviations across nine scores were 1.10, 1.41 and 1.17 respectively.
These are repeated scores on three shared splits, so small differences
do not establish a general ranking. Equal population and epoch counts
also need not mean equal runtime or function evaluations.

How to check the diagnosis
--------------------------

The script reconstructs predictions from the best vector and independently
checks fitness, scaling, bias placement and bounds. For each frozen hidden
layer it also solves the same box-constrained least-squares problem using
SciPy. With bound 1, the mean optimal standardized half-MSE is 0.1976.
GWO reached 1.1200 at 3 by 6, 0.3000 at 30 by 20 and 0.2386 at 150 by 50.
A constant training-mean prediction would score 0.5. The tiny search often
failed even to reach that baseline. This gap is optimization error.

For h standardized hidden columns, independent uniform weights sampled
in [-b, b] give expected training variance h times b squared divided by
three, assuming unit variance per column. At width 50 and b = 1 this is
16.67 against unit-variance targets. Auto uses sqrt(3/h), about 0.245
here. This narrows the initial range and the feasible set throughout
search. The constrained optimum rises to 0.2139 but GWO reaches 0.2305
at 150 by 50. Tighter bounds can exclude good solutions on other data.

Use ``weight_bound=1.0`` for the previous behavior. Inspect
``weight_bound_``, ``objective_`` and ``fitness_curve_``. The default
``half_mse`` is half the mean squared Euclidean error per sample.
``mae`` averages absolute errors over rows and standardized targets.
The CSV gap measures half-MSE even for MAE-trained models. It is not
an MAE optimality certificate. Classifiers still use cross entropy.
