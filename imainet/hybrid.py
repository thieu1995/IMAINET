"""Global weight search followed by local gradient updates."""

from sklearn.base import ClassifierMixin, RegressorMixin, MultiOutputMixin

from .base import _Probability
from .gradient import adam
from .search import _Mha


class _Hybrid(_Mha):
    def __init__(
        self,
        encoder=None,
        optimizer="OriginalGWO",
        optimizer_params=None,
        weight_bound=1.0,
        mode="single",
        n_workers=None,
        epochs=50,
        learning_rate=0.01,
        batch_size=32,
        validation_fraction=0.2,
        patience=10,
        shuffle=True,
        random_state=None,
    ):
        super().__init__(encoder, optimizer, optimizer_params, weight_bound, mode, n_workers, random_state)
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.shuffle = shuffle

    def _train_output(self, H, y, H_val, y_val):
        super()._train_output(H, y, H_val, y_val)
        adam(self, H, y, H_val, y_val, self.weights_)


class HybridSoniaRegressor(RegressorMixin, MultiOutputMixin, _Hybrid):
    """Refine the best MEALPY output matrix by mini-batch Adam."""


class HybridSoniaClassifier(ClassifierMixin, _Probability, _Hybrid):
    """Combine MEALPY and Adam with validation-based checkpoint selection."""
