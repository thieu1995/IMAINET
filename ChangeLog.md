# Change log

## 🧬 1.0.0 — First release candidate

### Research and usage

- Added 14 annotated examples, an illustrated walkthrough of prototype refinement and a reading guide separating SONIA, SOM and output feedback.
- Compared GWO, PSO and DE on 243 fold fits and published the fold results. Added a reproducible check against constrained least squares.
- Changed the default bound for `MhaSoniaRegressor` from 1.0 to sqrt(3 / hidden width). A fixed positive bound remains supported. Added MAE as an optional objective and exposed `weight_bound_` and `objective_`.
- Added `GridSoniaTransformer` for batch SOM refinement after immune growth and `FeedbackSsnnRegressor` for one-step scenarios and recursive forecasts.

### Fuzzy, dynamic and multi-objective models

- Added `FuzzySoniaTransformer` with triangle intersection heights, measurement triples, a point-data mode and sensor-wise scaling.
- Added `DynamicSsnnClassifier` and `DynamicSsnnRegressor` with fitted context prototypes. Use `predict_sequence` for ordered data, `predict` for independent next steps and `reset=True` to begin a new trajectory.
- Added `ParetoSsnnClassifier` and `ParetoSsnnRegressor` with binary NSGA-II, deterministic threaded evaluation, a nondominated archive and `select_solution` for switching readouts.
- Documented source equations, implementation choices and limitations. Included reproducible figures for all three tutorials.

### Hidden layers

- Implemented `SoniaTransformer` with distance-based stimulation, winner adaptation, restarts on growth, boundary units and sparse-gap mutation. Added mean and uniform mutation, optional construction-only mode and five activation names.
- Added `ImmuneSsnnTransformer` and `SomSsnnTransformer`. All five encoders can be cloned, tuned and placed before other scikit-learn estimators.
- Enforced a total node cap across both phases. Recomputed assignment counts from final centers and used observed training bounds for artificial units.
- Added `DataTransformer` for reversible min-max, standard and robust scaling.

### Training

- Added eight pairs of regressors and classifiers. Regression supports multiple targets. Classifiers preserve label types and expose probabilities in fitted class order.
- Implemented mini-batch Adam with optional patience and best-epoch restoration. Added regularized least squares for a deterministic output fit given a fixed hidden layer.
- Integrated MEALPY for output weight search, global initialization with Adam refinement, node-mask selection and continuous structure search.
- Added validation objectives with optional model-size penalties, plus independent random streams for splits, encoders, optimizers and mini-batches.
- Exposed fitted centers, unit counts, weights, validation sizes, loss curves and search histories. Added Permetrics evaluation on predictions in original units.

### Integration and testing

- Added Python 3.8+ packaging, scikit-learn multi-output tags and compatibility with cloning, pipelines, cross-validation, parameter grids and serialization.
- Added tests for sequential and synchronous execution, thread and process evaluation, unsupported parallel algorithms, seed isolation, target scaling and chronological validation.
- Added examples for classification, regression, forecasting and parallel execution. Added Sphinx documentation and release build checks.

### Scope

- Dense finite numeric inputs only. Impute missing values and encode categories before fitting.
- Pruning selects columns for the output and retains the original encoder for inspection. It does not reduce the cost of computing the full distance matrix.
- The previous 0.1.0 metadata described the repository scaffold. This is the first implemented public API.
