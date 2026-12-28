"""Mini-batch Adam training of the hidden-to-output connections."""

import numpy as np
from scipy.special import softmax
from sklearn.base import ClassifierMixin, RegressorMixin, MultiOutputMixin

from .base import _Network, _Probability, loss
from .features import positive


def adam(model, H, y, H_val, y_val, initial):
    """Optimize from a supplied matrix and restore the best monitored epoch."""
    positive(model.epochs, "epochs", integer=True)
    positive(model.batch_size, "batch_size", integer=True)
    positive(model.learning_rate, "learning_rate")
    if model.patience is not None:
        positive(model.patience, "patience", integer=True)
    rng = np.random.default_rng(model._gradient_seed)
    classification = model._classification
    X = np.column_stack((H, np.ones(len(H))))
    monitor, targets = (X, y) if H_val is None else (np.column_stack((H_val, np.ones(len(H_val)))), y_val)
    weights = initial.copy()
    best = loss(targets, monitor.dot(weights), classification)
    model.weights_ = weights.copy()
    model.best_epoch_ = 0
    model.loss_curve_ = []
    m, v, step = 0.0, 0.0, 0
    for epoch in range(1, model.epochs + 1):
        order = rng.permutation(len(X)) if model.shuffle else np.arange(len(X))
        for start in range(0, len(X), model.batch_size):
            ids = order[start : start + model.batch_size]
            scores = X[ids].dot(weights)
            predicted = softmax(scores, axis=1) if classification else scores
            gradient = X[ids].T.dot(predicted - y[ids]) / len(ids)
            step += 1
            m = 0.9 * m + 0.1 * gradient
            v = 0.999 * v + 0.001 * gradient**2
            weights -= model.learning_rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        current = loss(targets, monitor.dot(weights), classification)
        model.loss_curve_.append(current)
        if current < best:
            best, model.best_epoch_, model.weights_ = current, epoch, weights.copy()
        if model.patience is not None and epoch - model.best_epoch_ >= model.patience:
            break
    model.n_iter_ = len(model.loss_curve_)


class _Gradient(_Network):
    def __init__(
        self,
        encoder=None,
        epochs=100,
        learning_rate=0.01,
        batch_size=32,
        validation_fraction=None,
        patience=None,
        shuffle=True,
        random_state=None,
    ):
        self.encoder = encoder
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.shuffle = shuffle
        self.random_state = random_state

    def _train_output(self, H, y, H_val, y_val):
        adam(self, H, y, H_val, y_val, np.zeros((H.shape[1] + 1, y.shape[1])))


class SoniaRegressor(RegressorMixin, MultiOutputMixin, _Gradient):
    """SONIA with an Adam-trained linear output for one or more continuous targets."""


class SoniaClassifier(ClassifierMixin, _Probability, _Gradient):
    """SONIA with Adam training and a softmax output for binary or multiclass labels."""
