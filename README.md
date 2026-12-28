# 🧬 IMAINET

**An Immune Algorithm-Inspired Neural Network Framework for Machine Learning**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://github.com/thieu1995/IMAINET)
[![Tests](https://github.com/thieu1995/IMAINET/actions/workflows/publish-package.yaml/badge.svg?branch=dev%2F1.0.0)](https://github.com/thieu1995/IMAINET/actions)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-estimators-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/license-GPLv3-blue)](https://github.com/thieu1995/IMAINET/blob/main/LICENSE)

IMAINET learns the width of a hidden layer from training examples. Each hidden unit represents a prototype. When an input is too far from every prototype, the network can grow a new unit. You can inspect the resulting centers and train a classifier or regressor on their responses.

**SONIA** names the immune construction and mutation algorithm. **SSNN** (Self-Structure Neural Network) names the broader family, including immune-only and self-organizing map variants. All trainers accept any of the three encoders.

## 📦 Install

From a checkout of version 1.0.0, run `python -m pip install .`. For development, run `python -m pip install -e ".[dev]"`. Python 3.8+ is supported. Adam runs on NumPy and SciPy. [MEALPY](https://github.com/thieu1995/mealpy) supplies the search algorithms and [Permetrics](https://github.com/thieu1995/permetrics) supplies evaluation metrics.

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

## 🧪 Workflows

- [Tune a pipeline with GridSearchCV](examples/classification.py) using nested parameters such as `net__encoder__stimulation_level`.
- [Compare all six trainers](examples/compare.py) on identical folds and evaluate the winner on a held-out test set.
- [Check synchronous and parallel runs](examples/parallel.py) with a SOM-based encoder.
- [Forecast one step ahead](examples/forecast.py) using chronological validation and `TimeSeriesSplit`.

Keep the test set outside `fit`. For strict isolation of internal validation rows, use the encoder's built-in scaling. A scaler earlier in an sklearn pipeline sees the whole outer training fold, including rows later reserved for internal validation.

Read the [algorithm guide](docs/source/methods.rst), [validation and parallelism guide](docs/source/training.rst) and [change log](ChangeLog.md). Run `python -m pytest` for tests. Build the documentation with `python -m pip install -r docs/requirements.txt` followed by `sphinx-build -W -b html docs/source docs/_build/html`.

## 📚 Research background

The implementation follows [Thieu Nguyen's thesis code](https://github.com/thieu1995/code_master_thesis/tree/38eecb7c59888abed4fe0e54ec84d20e3232b966) and the construction and mutation principles of [Widyanto et al., Applied Soft Computing (2005)](https://doi.org/10.1016/j.asoc.2004.10.008). See the algorithm guide for adaptations. Please use [CITATION.cff](CITATION.cff) when citing IMAINET.

Released under the [GNU General Public License v3](LICENSE).
