# 🧬 IMAINET

**An Immune Algorithm-Inspired Neural Network Framework for Machine Learning**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://github.com/thieu1995/IMAINET)
[![Tests](https://github.com/thieu1995/IMAINET/actions/workflows/publish-package.yaml/badge.svg?branch=main)](https://github.com/thieu1995/IMAINET/actions)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-estimators-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/thieu1995/IMAINET/blob/main/LICENSE)

IMAINET learns the width of a hidden layer from training examples. Each hidden unit represents a prototype. When an input is too far from every prototype, the network can grow a new unit. You can inspect the resulting centers and train a classifier or regressor on their responses.

**SONIA** names the immune construction and mutation algorithm. **SSNN** (Self-Structure Neural Network) names the broader family, including immune-only and self-organizing map variants. The static trainers accept five encoders. Dynamic SSNN learns its own recurrent layer.

## 📦 Install

Run `python -m pip install imainet==1.0.0` or install a checkout with `python -m pip install .`. For development, run `python -m pip install -e ".[dev]"`. Python 3.8+ is supported. Adam runs on NumPy and SciPy. [MEALPY](https://github.com/thieu1995/mealpy) supplies the search algorithms and [Permetrics](https://github.com/thieu1995/permetrics) supplies evaluation metrics.

Read the [getting started guide](docs/source/quickstart.rst) or download the [offline HTML manual](https://github.com/thieu1995/IMAINET/releases/download/v1.0.0/imainet-1.0.0-docs.zip) and open `index.html`.

## 🧭 Learn by example

Follow [15 annotated examples](examples/README.md), starting with [a single sensor reading](examples/first_steps.py). Trace the fifth hidden unit created by mutation, then reconstruct a prediction by hand. The [research guide](docs/source/research.rst) explains the connections to Kohonen maps and recurrent forecasting.

![SONIA prototypes connected by grid edges before and after batch SOM refinement](docs/source/sonia_map.png)

## 📚 Research and extensions

| Guide | Published idea | IMAINET extension | Run the example |
| --- | --- | --- | --- |
| [Fuzzy SONIA](docs/source/fuzzy.rst) | [Widyanto et al. (2006)](https://doi.org/10.1109/TIE.2005.862212) use triangular overlap for repeated measurements | `FuzzySoniaTransformer` also supports point data with assumed uncertainty | [Sensor matching](examples/fuzzy_sonia.py) |
| [Dynamic SSNN](docs/source/dynamic.rst) | [Hussain et al. (2018)](https://doi.org/10.1016/j.bdr.2018.04.002) feed back hidden responses | Batch context estimates on frozen SONIA prototypes with a ridge readout | [Sequential validation](examples/dynamic_ssnn.py) |
| [Pareto SSNN](docs/source/pareto.rst) | [Deb et al. (2002)](https://doi.org/10.1109/4235.996017) describe NSGA-II | Binary node selection with an archive of validation loss versus active width | [Choose a node budget](examples/pareto_ssnn.py) |

## 🚀 First classifier

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from imainet import SoniaClassifier, SoniaTransformer

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
net = SoniaClassifier(
    encoder=SoniaTransformer(stimulation_level=0.3, max_nodes=40),
    validation_fraction=0.2, patience=10, random_state=42,
)
net.fit(X_train, y_train)
print(net.n_hidden_, net.best_epoch_)
print(net.evaluate(y_test, net.predict(X_test)))
```

## 🔬 Choose a trainer

Each prefix below has two classes. Append `Classifier` for binary or multiclass labels and `Regressor` for single or multiple continuous targets.

| Prefix | What is learned | When to try it |
| --- | --- | --- |
| `Sonia` | Output weights and biases with mini-batch Adam | Gradient baseline with optional early stopping |
| `RidgeSonia` | Regularized least-squares readout | Fast reference for each encoder |
| `MhaSonia` | MEALPY search over every output weight and bias | Small hidden layers and gradient-free experiments |
| `HybridSonia` | MEALPY initialization followed by Adam | Compare global search with local refinement |
| `PrunedSonia` | MEALPY selection of active units, then ridge | Reduce the number of connected units |
| `StructureSsnn` | Growth threshold, update rate and ridge penalty | Explore different hidden widths with just three search variables |
| `DynamicSsnn` | Hidden feedback and ridge | Ordered sequences with memory |
| `ParetoSsnn` | NSGA-II selection of hidden units and ridge | Inspect several loss and width trade-offs after one fit |

For a first experiment, compare Adam and ridge on the same folds. A small search budget may be insufficient for direct weight optimization.

A direct weight search has **(hidden units + 1) × outputs** variables. Structure search trains a fresh encoder per candidate and solves its output weights analytically. This keeps the search dimension fixed even when different candidates grow different numbers of units.

```python
from imainet import ImmuneSsnnTransformer, StructureSsnnClassifier

search = StructureSsnnClassifier(
    encoder=ImmuneSsnnTransformer(max_nodes=30),
    optimizer="OriginalGWO", optimizer_params={"epoch": 10, "pop_size": 10},
    mode="thread", n_workers=2, random_state=42,
)
search.fit(X_train, y_train)
print(search.growth_params_, search.alpha_, search.n_hidden_)
print(search.score(X_test, y_test))
```

## ✂️ Deploy a smaller Pareto model

By default, `fit` removes unused prototypes after selecting a solution. To set a hard budget, keep the archive temporarily and choose a row using validation loss. The following example reuses the Iris split above.

```python
import numpy as np
from imainet import ParetoSsnnClassifier

net = ParetoSsnnClassifier(keep_archive=True, random_state=42).fit(X_train, y_train)
index = np.flatnonzero(net.pareto_front_[:, 1] <= 6)[-1]
net.select_solution(index)
print(net.n_hidden_before_pruning_, net.encoder_.n_hidden_)
print(net.score(X_test, y_test))
```

[Measure prediction time, serialized size and numerical agreement](examples/pareto_pruning.py) or read the [deployment guide](docs/source/deployment.rst) before saving a model. Finalizing frees the archive. Switching to another solution then requires refitting.

## 📊 Diagnose direct weight search

On Diabetes, the original three-epoch, six-individual GWO example gave CV MAE 99.84. With the same folds and seed, 30 epochs and 20 individuals gave 50.39 at fixed bounds and 45.16 with the new automatic bounds. The [full study](docs/source/benchmark.rst) compares three optimizers across seeds, checks each training objective and includes [raw results](docs/source/mha_folds.csv).

`MhaSoniaRegressor` now defaults to `weight_bound="auto"` and `objective="half_mse"`. Choose `objective="mae"` for absolute error on standardized targets. Set `weight_bound=1.0` to reproduce the previous bound. See [training with MEALPY](examples/train_mha.py).

## 🧪 Workflows

- [Tune a pipeline with GridSearchCV](examples/classification.py) using nested parameters such as `net__encoder__stimulation_level`.
- [Compare six training recipes](examples/compare.py) on identical folds and evaluate the winner on a held-out test set.
- [Compare prototype neighborhoods](examples/sonia_map.py) in input space and on a fixed grid with `GridSoniaTransformer`.
- [Compare pruning with structure search](examples/search_structure.py) and inspect selected nodes.
- [Forecast a block recursively](examples/feedback.py) with `FeedbackSsnnRegressor.forecast`.
- [Check synchronous and parallel runs](examples/parallel.py) with a SOM-based encoder.
- [Forecast one step ahead](examples/forecast.py) using chronological validation and `TimeSeriesSplit`.

Keep the test set outside `fit`. For strict isolation of internal validation rows, use the encoder's built-in scaling. A scaler earlier in an sklearn pipeline sees the whole outer training fold, including rows later reserved for internal validation.

Read the [algorithm guide](docs/source/methods.rst), [validation and parallelism guide](docs/source/training.rst) and [change log](ChangeLog.md). Run `python -m pytest` for tests. Build the documentation with `python -m pip install -r docs/requirements.txt` followed by `sphinx-build -W -b html docs/source docs/_build/html`.

## 📚 Research background

The implementation follows [Thieu Nguyen's thesis code](https://github.com/thieu1995/code_master_thesis/tree/38eecb7c59888abed4fe0e54ec84d20e3232b966) and the construction and mutation principles of [Widyanto et al., Applied Soft Computing (2005)](https://doi.org/10.1016/j.asoc.2004.10.008). See the algorithm guide for adaptations. Please use [CITATION.cff](CITATION.cff) when citing IMAINET.

Released under the [MIT License](LICENSE).
