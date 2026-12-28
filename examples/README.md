# Learn IMAINET by running 15 examples

From the checkout, install once with `python -m pip install -e .`. Run the commands from the repository root. All datasets are included in scikit-learn or generated locally. Set `TQDM_DISABLE=1` before starting Python if you prefer a quiet terminal.

## 1 · See how a network creates its own hidden units

Start with [first_steps.py](first_steps.py). Run `python examples/first_steps.py`.

Four distinct sensor readings give four prototypes. Two rarely visited prototypes at 0.3 and 0.9 leave a gap. Mean mutation fills it with a fifth unit at 0.6. A new input of 0.55 activates that unit even though its training hit count was zero. Change `mutation` to `None` and inspect the new distance vector. The example reconstructs the final prediction from the learned weights, bias and scalers.

Next, run `python examples/sonia_map.py --plot map.png`. [The code](sonia_map.py) compares winner-only adaptation, neighbors in feature space and neighbors on a fixed grid. Orange dots are prototypes. Green lines link grid neighbors. Compare the crossings before and after the batch updates.

![Learned prototype grid before and after refinement](../docs/source/sonia_map.png)

## 2 · Train and evaluate

| Script | What to look for | Try changing |
| --- | --- | --- |
| [classification.py](classification.py) | How the pipeline learns scaling per CV fold and maps probabilities to class labels | Raise the stimulation threshold and inspect the final width |
| [compare.py](compare.py) | Six training recipes on the same folds with one final test evaluation | Compare accuracy and runtime after increasing the search budget |
| [train_mha.py](train_mha.py) | Why training loss and validation MAE may disagree | Switch OriginalGWO to OriginalPSO and keep the seed fixed |
| [search_structure.py](search_structure.py) | One mask variable per proposed unit versus three growth and ridge variables | Increase the size penalty and inspect how many units remain |
| [parallel.py](parallel.py) | Why synchronous swarm mode is a useful reference for threads and processes | Compare wall time on larger data before adding workers |

## 3 · Diagnose the optimizer

Run `python examples/benchmark_mha.py` to reproduce the original 99.84 MAE and compare budgets. For the [complete study](../docs/source/benchmark.rst), use the commands below.

```bash
python examples/benchmark_mha.py --full --csv results.csv
python examples/plot_benchmark.py --csv results.csv --output comparison.png
```

[plot_benchmark.py](plot_benchmark.py) also works without arguments using the saved [243 fold results](../docs/source/mha_folds.csv). [benchmark_mha.py](benchmark_mha.py) checks every fitted loss and prediction, then compares it to bounded least squares.

![Effect of budget and bounds on cross-validation MAE](../docs/source/mha_comparison.png)

## 4 · Decide what is known at forecast time

- [forecast.py](forecast.py) predicts the next value when the previous six observations are available. Each new window can use a newly observed value.
- [feedback.py](feedback.py) forecasts a whole block from known future control inputs. Each forecast becomes the next input. Use `forecast(X_future)` for that sequence. Use `predict(X_scenarios)` to compare independent alternatives for the very next step.

## 5 · Reproduce three research adaptations

Run the following scripts from the checkout. The optional `--plot` flag saves each figure locally.

| Experiment | Read first | What to inspect |
| --- | --- | --- |
| [Fuzzy SONIA](fuzzy_sonia.py) | [Source equations and data format](../docs/source/fuzzy.rst) | Compare a narrow and a wide measurement with identical means. Switch between measured triangles and point estimates. |
| [Dynamic SSNN](dynamic_ssnn.py) | [Hidden feedback and batch context updates](../docs/source/dynamic.rst) | Compare memoryless and recurrent models across the same expanding time folds. |
| [Pareto SSNN](pareto_ssnn.py) | [NSGA-II and model selection](../docs/source/pareto.rst) | Inspect the validation front and choose a solution under a predetermined budget. |

```bash
python examples/fuzzy_sonia.py --plot overlap.png
python examples/dynamic_ssnn.py --plot context.png
python examples/pareto_ssnn.py --plot front.png
```

## 6 · Compare the same model before and after pruning

Run [pareto_pruning.py](pareto_pruning.py) with `python examples/pareto_pruning.py --budget 6`. The script previews one affordable solution and then permanently removes the unused units. Check the original indices, computed width, bytes, batch latency and prediction differences. Repeat with `--budget 12` to see how much of the cost depends on width. Read the [deployment guide](../docs/source/deployment.rst) for the distinction between preview and final selection.

## 7 · Follow the research

Read the [original SONIA paper](https://doi.org/10.1016/j.asoc.2004.10.008) for construction and mutation. Then follow the [annotated reading guide](../docs/source/research.rst) to the thesis implementation, Kohonen maps, fuzzy similarity, financial forecasting and recurrent output feedback.
