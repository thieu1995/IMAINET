"""Binary NSGA-II search for validation loss versus readout width."""

from concurrent.futures import ThreadPoolExecutor
from numbers import Integral

import numpy as np
from sklearn.base import ClassifierMixin, RegressorMixin, MultiOutputMixin
from sklearn.utils.validation import check_is_fitted

from .base import _Network, _Probability, loss, readout
from .features import positive
from .pruning import _compact_hidden
from .ridge import ridge_weights


def _rank_and_crowding(costs):
    """Minimize each column. Boundary points receive infinite crowding distance."""
    left, right = costs[:, None, :], costs[None, :, :]
    dominates = np.all(left <= right, axis=2) & np.any(left < right, axis=2)
    incoming = dominates.sum(axis=0)
    ranks = np.empty(len(costs), dtype=int)
    crowding = np.zeros(len(costs))
    level = 0
    while np.any(incoming == 0):
        ids = np.flatnonzero(incoming == 0)
        ranks[ids] = level
        for column in costs.T:
            order = ids[np.argsort(column[ids], kind="stable")]
            values = column[order]
            span = values[-1] - values[0]
            if span > 0:
                crowding[order[[0, -1]]] = np.inf
                crowding[order[1:-1]] += (values[2:] - values[:-2]) / span
        incoming[ids] = -1
        incoming -= dominates[ids].sum(axis=0)
        level += 1
    return ranks, crowding


def _offspring(pop, costs, rng):
    n, width = pop.shape
    ranks, crowding = _rank_and_crowding(costs)
    # Binary tournaments with random ties. Draw all random values in the parent.
    a, b = rng.integers(n, size=(2, 2, n))
    prefer_a = (ranks[a] < ranks[b]) | ((ranks[a] == ranks[b]) & (crowding[a] >= crowding[b]))
    first, second = pop[np.where(prefer_a, a, b)]
    children = np.where(rng.random(pop.shape) < 0.5, first, second)
    children ^= rng.random(pop.shape) < (1.0 / width)
    empty = np.flatnonzero(~children.any(axis=1))
    children[empty, rng.integers(width, size=len(empty))] = True
    return children


def _front(costs):
    """Keep strictly improving losses in width order, one mask per objective pair."""
    order = np.lexsort((costs[:, 0], costs[:, 1]))
    errors = costs[order, 0]
    return order[errors < np.r_[np.inf, np.minimum.accumulate(errors[:-1])]]


def _search(width, evaluate, rng, pop_size, generations, mapper):
    # Spread the initial masks across the full width range, including both ends.
    population = np.zeros((pop_size, width), dtype=bool)
    for mask, size in zip(population, np.linspace(1, width, pop_size, dtype=int)):
        mask[rng.choice(width, size, replace=False)] = True
    archive = {}

    def assess(masks):
        keys = [mask.tobytes() for mask in masks]
        unseen = {key: mask for key, mask in zip(keys, masks) if key not in archive}
        archive.update(zip(unseen, mapper(evaluate, unseen.values())))
        return np.array([archive[key] for key in keys])

    costs = assess(population)
    for _ in range(generations):
        children = _offspring(population, costs, rng)
        candidates = np.vstack((population, children))
        objectives = np.vstack((costs, assess(children)))
        ranks, crowding = _rank_and_crowding(objectives)
        survivors = np.lexsort((rng.random(len(ranks)), -crowding, ranks))[:pop_size]
        population, costs = candidates[survivors], objectives[survivors]

    all_costs = np.array(list(archive.values()))
    ids = _front(all_costs)
    keys = list(archive)
    masks = np.stack([np.frombuffer(keys[i], dtype=bool) for i in ids])
    return all_costs[ids], masks, len(archive)


class _Pareto(_Network):
    def __init__(
        self,
        encoder=None,
        alpha=1.0,
        generations=10,
        pop_size=20,
        selection="error",
        validation_fraction=0.2,
        shuffle=True,
        n_jobs=1,
        random_state=None,
        keep_archive=False,
    ):
        self.encoder = encoder
        self.alpha = alpha
        self.generations = generations
        self.pop_size = pop_size
        self.selection = selection
        self.validation_fraction = validation_fraction
        self.shuffle = shuffle
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.keep_archive = keep_archive

    def _train(self, X, y, X_val, y_val):
        for name in ("generations", "pop_size", "n_jobs"):
            positive(getattr(self, name), name, integer=True)
        if not isinstance(self.keep_archive, bool):
            raise ValueError("keep_archive must be a boolean")
        if self.pop_size < 2:
            raise ValueError("pop_size must be at least two")
        if X_val is None:
            raise ValueError("Pareto selection requires a validation_fraction")
        if self.selection not in ("error", "balanced", "smallest"):
            raise ValueError("selection must be 'error', 'balanced' or 'smallest'")
        H, H_val = self._encode(X, X_val)

        def evaluate(mask):
            weights = ridge_weights(H[:, mask], y, self.alpha)
            scores = readout(H_val[:, mask], weights)
            return float(loss(y_val, scores, self._classification)), int(mask.sum())

        args = (
            H.shape[1],
            evaluate,
            np.random.default_rng(self._optimizer_seed),
            self.pop_size,
            self.generations,
        )
        if self.n_jobs == 1:
            result = _search(*args, map)
        else:
            with ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
                result = _search(*args, pool.map)
        self.pareto_front_, masks, self.n_evaluations_ = result
        self.n_hidden_before_pruning_ = H.shape[1]
        front = self.pareto_front_
        if self.selection == "balanced":
            span = np.ptp(front, axis=0)
            normalized = (front - front.min(axis=0)) / np.where(span > 0, span, 1)
            index = np.argmin(np.linalg.norm(normalized, axis=1))
        else:
            index = 0 if self.selection == "smallest" else len(front) - 1
        self.pareto_masks_ = masks
        # The default path solves just one final readout. Exploratory fits
        # keep all readouts so switching never needs the training rows.
        self.pareto_weights_ = [
            ridge_weights(H[:, mask], y, self.alpha) if self.keep_archive or i == index else None
            for i, mask in enumerate(masks)
        ]
        self.archive_available_ = True
        self.select_solution(index, keep_archive=self.keep_archive)

    def _discard_archive(self):
        del self.pareto_masks_
        del self.pareto_weights_
        self.archive_available_ = False

    def select_solution(self, index=None, *, keep_archive=False):
        """Activate a front row in place, pruning unused prototypes by default.

        Fit with ``keep_archive=True`` to explore alternatives. Pass the same
        flag here to preview a row without pruning. Call ``select_solution()``
        to finalize the current row. Switching after pruning requires a refit.
        The validation front and original support mask remain available.
        """
        check_is_fitted(self, "pareto_front_")
        if not isinstance(keep_archive, bool):
            raise ValueError("keep_archive must be a boolean")
        if index is None:
            index = self.selected_index_
        if (
            not isinstance(index, Integral)
            or isinstance(index, bool)
            or not 0 <= index < len(self.pareto_front_)
        ):
            raise ValueError("index must refer to a row of pareto_front_")
        if not self.archive_available_:
            if index != self.selected_index_ or keep_archive:
                raise ValueError("Model already pruned. Refit with keep_archive=True to switch solutions.")
            return self
        self.selected_index_ = int(index)
        self.support_ = self.pareto_masks_[index].copy()
        self.n_hidden_ = int(self.support_.sum())
        self.weights_ = self.pareto_weights_[index].copy()
        if not keep_archive:
            _compact_hidden(self)
            self._discard_archive()
        return self

    def _predict_features(self, X):
        features = self._features(X)
        return features[:, self.support_] if self.archive_available_ else features


class ParetoSsnnRegressor(RegressorMixin, MultiOutputMixin, _Pareto):
    """Minimize standardized validation half squared error and active node count."""


class ParetoSsnnClassifier(ClassifierMixin, _Probability, _Pareto):
    """Minimize validation cross entropy and active node count with binary NSGA-II."""
