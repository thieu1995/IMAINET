"""Prune existing nodes or change the rules that create them?

Both searches are IMAINET extensions. Read about the original immune
layer in Widyanto et al. (2005), https://doi.org/10.1016/j.asoc.2004.10.008
and compare the construction-only SSNN in the thesis implementation
https://github.com/thieu1995/code_master_thesis/blob/38eecb7c59888abed4fe0e54ec84d20e3232b966/models/main/traditional_ssnn.py
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from imainet import ImmuneSsnnTransformer, PrunedSoniaClassifier, StructureSsnnClassifier

X, y = load_iris(return_X_y=True)
X, X_test, y, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
# Each fit reserves a further 20% for candidate scoring. The encoder and
# ridge coefficients only see the other 80% of these 120 rows.
options = dict(
    encoder=ImmuneSsnnTransformer(max_nodes=25),
    optimizer="OriginalGWO",
    optimizer_params={"epoch": 12, "pop_size": 10},
    validation_fraction=0.2,
    size_penalty=0.03,
    random_state=42,
)

# Strategy A grows a layer once. Each search coordinate switches a column
# on or off. The highest coordinate stays on even if all are below 0.5.
pruned = PrunedSoniaClassifier(**options).fit(X, y)
print("Kept indices", pruned.support_.nonzero()[0])
print("Active / proposed units", pruned.n_hidden_, "/", pruned.n_hidden_before_pruning_)

# Strategy B rebuilds the layer for each three-number candidate. This costs
# more per evaluation, but the search dimension is independent of the width.
grown = StructureSsnnClassifier(
    stimulation_bounds=(0.12, 0.6),
    adaptation_bounds=(0.02, 0.4),
    log_alpha_bounds=(-3.0, 1.0),
    **options,
).fit(X, y)
print("Learned growth parameters", grown.growth_params_)
print("Ridge alpha", grown.alpha_, "units", grown.n_hidden_)

# The penalty uses a different denominator in each strategy. Compare the
# predeclared models by accuracy, not their penalized search objectives.
for model in (pruned, grown):
    print(
        type(model).__name__,
        "search variables",
        len(model.best_solution_),
        "train/validation",
        model.n_train_,
        model.n_validation_,
        "test accuracy",
        model.score(X_test, y_test),
    )
