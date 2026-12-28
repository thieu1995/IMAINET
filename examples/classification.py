"""Tune a pipeline and evaluate the selected model once on unseen data.

Read about the two SONIA phases before tuning their parameters
https://doi.org/10.1016/j.asoc.2004.10.008
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from imainet import DataTransformer, SoniaClassifier, SoniaTransformer

X, y = load_iris(return_X_y=True)
# Stratification keeps all three Iris classes represented in both partitions.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
# Distances depend on the units of the inputs. Fit a new scaler in every
# CV fold, then turn off the encoder's internal scaler to avoid doing it twice.
# Here Adam uses the full training fold with no internal validation split.
model = Pipeline(
    [
        ("scale", DataTransformer()),
        ("net", SoniaClassifier(encoder=SoniaTransformer(scaling=None), random_state=42)),
    ]
)
cv = StratifiedKFold(4, shuffle=True, random_state=42)
# The double underscores traverse pipeline step -> encoder -> hyperparameter.
# A smaller threshold tends to grow more units. None disables mutation so
# we can check whether filling sparse regions helps on these data.
search = GridSearchCV(
    model,
    {
        "net__encoder__stimulation_level": [0.2, 0.4],
        "net__encoder__mutation": [None, "mean", "uniform"],
    },
    cv=cv,
    scoring="accuracy",
    error_score="raise",
)
search.fit(X_train, y_train)
# GridSearchCV refits the chosen settings on all training rows. The fitted
# object lives on best_estimator_, leaving the pipeline template unchanged.
net = search.best_estimator_.named_steps["net"]
print("Selected parameters", search.best_params_, "CV accuracy", search.best_score_)
print("Constructed / final units", net.encoder_.n_constructed_, net.n_hidden_)
# Column i of predict_proba belongs to classes_[i], even with string labels.
print("First prediction", dict(zip(net.classes_, search.predict_proba(X_test[:1])[0])))
print(net.evaluate(y_test, search.predict(X_test)))
