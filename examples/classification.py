"""Tune a pipeline and evaluate the selected model once on unseen data."""

from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from imainet import DataTransformer, SoniaClassifier, SoniaTransformer

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
model = Pipeline(
    [
        ("scale", DataTransformer()),
        ("net", SoniaClassifier(encoder=SoniaTransformer(scaling=None), random_state=42)),
    ]
)
cv = StratifiedKFold(4, shuffle=True, random_state=42)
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
net = search.best_estimator_.named_steps["net"]
print(search.best_params_, net.n_hidden_)
print(net.evaluate(y_test, search.predict(X_test)))
