"""Seeded MEALPY searches with immutable candidate evaluation."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import ClassifierMixin, RegressorMixin, MultiOutputMixin

from .base import _Network, _Probability, loss, readout
from .features import positive


def solve(model, objective, lower, upper):
    """Run a fresh optimizer without retaining the objective's training data."""
    import mealpy

    algorithm = model.optimizer
    params = {"epoch": 30, "pop_size": 20}
    if isinstance(algorithm, str):
        algorithm = mealpy.get_all_optimizers(verbose=False).get(algorithm)
    elif isinstance(algorithm, mealpy.Optimizer):
        params.update(algorithm.get_parameters())
        algorithm = type(algorithm)
    if not isinstance(algorithm, type) or not issubclass(algorithm, mealpy.Optimizer):
        raise ValueError("optimizer must be a MEALPY optimizer class name, class or instance")
    params.update(model.optimizer_params or {})
    opt = algorithm(**params)
    if model.mode not in opt.SUPPORTED_MODES:
        raise ValueError(f"Unknown mode {model.mode}")
    if model.mode in opt.PARALLEL_MODES:
        if not opt.is_parallelizable:
            raise ValueError(f"{algorithm.__name__} does not support parallel evaluation")
        if model.n_workers is not None:
            positive(model.n_workers, "n_workers", integer=True)
            if model.n_workers < 2:
                raise ValueError("Parallel evaluation requires at least two workers")
    elif model.n_workers is not None:
        raise ValueError("n_workers applies only to thread and process modes")
    problem = {
        "bounds": mealpy.FloatVar(lb=lower, ub=upper),
        "minmax": "min",
        "obj_func": objective,
        "log_to": None,
    }
    agent = opt.solve(problem, seed=model._optimizer_seed, mode=model.mode, n_workers=model.n_workers)
    model.optimizer_name_ = algorithm.__name__
    model.mode_ = opt.mode
    model.n_workers_ = opt.n_workers
    model.best_fitness_ = float(agent.target.fitness)
    model.fitness_curve_ = list(opt.history.list_global_best_fit)
    model.best_solution_ = agent.solution.copy()
    return model.best_solution_


@dataclass(frozen=True)
class _OutputLoss:
    H: np.ndarray
    y: np.ndarray
    classifier: bool
    objective: str

    def __call__(self, vector):
        weights = vector.reshape(self.H.shape[1] + 1, self.y.shape[1])
        scores = readout(self.H, weights)
        if self.objective == "mae":
            return float(np.mean(np.abs(scores - self.y)))
        return float(loss(self.y, scores, self.classifier))


class _Mha(_Network):
    def __init__(
        self,
        encoder=None,
        optimizer="OriginalGWO",
        optimizer_params=None,
        weight_bound=1.0,
        mode="single",
        n_workers=None,
        random_state=None,
    ):
        self.encoder = encoder
        self.optimizer = optimizer
        self.optimizer_params = optimizer_params
        self.weight_bound = weight_bound
        self.mode = mode
        self.n_workers = n_workers
        self.random_state = random_state

    def _train_output(self, H, y, H_val, y_val):
        self.objective_ = getattr(self, "objective", "cross_entropy" if self._classification else "half_mse")
        if not self._classification and self.objective_ not in ("half_mse", "mae"):
            raise ValueError("objective must be 'half_mse' or 'mae'")
        # For independent uniform weights, the expected variance of a sum
        # of h standardized features is h * bound**2 / 3.
        bound = np.sqrt(3.0 / H.shape[1]) if self.weight_bound == "auto" else self.weight_bound
        positive(bound, "weight_bound")
        self.weight_bound_ = float(bound)
        size = (H.shape[1] + 1) * y.shape[1]
        bounds = np.full(size, self.weight_bound_, dtype=float)
        objective = _OutputLoss(H, y, self._classification, self.objective_)
        solution = solve(self, objective, -bounds, bounds)
        self.weights_ = solution.reshape(-1, y.shape[1]).copy()


class MhaSoniaRegressor(RegressorMixin, MultiOutputMixin, _Mha):
    """Optimize a linear readout on standardized targets.

    The default symmetric bound is sqrt(3 / hidden width). Use a positive
    number to specify a fixed bound. The objective can be half_mse or mae.
    """

    def __init__(
        self,
        encoder=None,
        optimizer="OriginalGWO",
        optimizer_params=None,
        weight_bound="auto",
        mode="single",
        n_workers=None,
        random_state=None,
        objective="half_mse",
    ):
        super().__init__(encoder, optimizer, optimizer_params, weight_bound, mode, n_workers, random_state)
        self.objective = objective


class MhaSoniaClassifier(ClassifierMixin, _Probability, _Mha):
    """Minimize softmax cross entropy with MEALPY on the learned hidden layer."""
