"""Shared fit lifecycle. All fitted preprocessing belongs to a single fold."""

import numpy as np
from scipy.special import softmax, log_softmax
from sklearn.base import BaseEstimator, clone, is_classifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from .features import SoniaTransformer, validate_data


def readout(H, weights):
    """Apply a 2D output matrix with the bias in its last row."""
    return H.dot(weights[:-1]) + weights[-1]


def loss(y, scores, classifier):
    """Mean cross entropy or half mean squared error (per sample)."""
    if classifier:
        return -np.mean(np.sum(y * log_softmax(scores, axis=1), axis=1))
    return np.mean(np.sum((scores - y) ** 2, axis=1)) / 2


class _Network(BaseEstimator):
    def _make_encoder(self):
        encoder = SoniaTransformer() if self.encoder is None else clone(self.encoder)
        if encoder.random_state is None:
            encoder.set_params(random_state=self._encoder_seed)
        return encoder

    def _encode(self, X, X_val):
        self.encoder_ = self._make_encoder()
        H = self.encoder_.fit_transform(X)
        self.n_hidden_ = H.shape[1]
        self.hidden_scaler_ = StandardScaler().fit(H)
        return self.hidden_scaler_.transform(H), None if X_val is None else self._features(X_val)

    def _features(self, X):
        return self.hidden_scaler_.transform(self.encoder_.transform(X))

    def fit(self, X, y):
        """Learn the hidden layer and output weights. Only pass training data."""
        classifier = is_classifier(self)
        X, y = validate_data(self, X, y, dtype=float, y_numeric=not classifier, multi_output=not classifier)
        self._classification = classifier
        if classifier:
            check_classification_targets(y)
            self.classes_, y = np.unique(y, return_inverse=True)
            if len(self.classes_) < 2:
                raise ValueError("Classification requires at least 2 classes. Only one class found.")
        else:
            self._single_output = y.ndim == 1
            y = np.asarray(y, dtype=float).reshape(len(X), -1)

        seed = self.random_state
        if isinstance(seed, np.random.RandomState):
            seed = seed.randint(2**32)
        seeds = np.random.SeedSequence(seed).generate_state(4).tolist()
        split_seed, self._encoder_seed, self._optimizer_seed, self._gradient_seed = seeds
        X_val = y_val = None
        fraction = getattr(self, "validation_fraction", None)
        if fraction is not None:
            if not 0 < fraction < 1:
                raise ValueError("validation_fraction must be between 0 and 1")
            X, X_val, y, y_val = train_test_split(
                X,
                y,
                test_size=fraction,
                random_state=split_seed if self.shuffle else None,
                shuffle=self.shuffle,
                stratify=y if classifier and self.shuffle else None,
            )
            if classifier and len(np.unique(y)) != len(self.classes_):
                raise ValueError("Every class must occur in the training partition.")
        self.n_train_ = len(X)
        self.n_validation_ = 0 if X_val is None else len(X_val)
        if classifier:
            eye = np.eye(len(self.classes_))
            y = eye[y]
            if y_val is not None:
                y_val = eye[y_val]
        else:
            self.target_scaler_ = StandardScaler().fit(y)
            y = self.target_scaler_.transform(y)
            if y_val is not None:
                y_val = self.target_scaler_.transform(y_val)
        self._train(X, y, X_val, y_val)
        return self

    def _train(self, X, y, X_val, y_val):
        H, H_val = self._encode(X, X_val)
        self._train_output(H, y, H_val, y_val)

    def _predict_features(self, X):
        return self._features(X)

    def _scores(self, X):
        check_is_fitted(self, "weights_")
        X = validate_data(self, X, reset=False, dtype=float)
        return readout(self._predict_features(X), self.weights_)

    def predict(self, X):
        """Return original class labels or predictions in the original target units."""
        return self._decode_scores(self._scores(X))

    def _decode_scores(self, scores):
        if self._classification:
            return self.classes_[scores.argmax(axis=1)]
        values = self.target_scaler_.inverse_transform(scores)
        return values.ravel() if self._single_output else values

    def evaluate(self, y_true, y_pred, list_metrics=None):
        """Compute named Permetrics metrics from true and predicted labels or values."""
        if is_classifier(self):
            from permetrics import ClassificationMetric

            labels = LabelEncoder().fit(np.concatenate([y_true, y_pred]))
            metric = ClassificationMetric(labels.transform(y_true), labels.transform(y_pred))
            names = ["AS", "F1S"]
        else:
            from permetrics import RegressionMetric

            metric = RegressionMetric(np.asarray(y_true), np.asarray(y_pred))
            names = ["MAE", "RMSE", "R2"]
        names = names if list_metrics is None else list_metrics
        params = [{"average": "macro"} for _ in names] if is_classifier(self) else None
        return metric.get_metrics_by_list_names(names, params)


class _Probability:
    def predict_proba(self, X):
        """Return softmax probabilities in ``classes_`` order."""
        return softmax(self._scores(X), axis=1)
