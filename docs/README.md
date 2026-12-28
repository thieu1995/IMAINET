# IMAINET 1.0.0 manual

[Download the offline HTML manual](https://github.com/thieu1995/IMAINET/releases/download/v1.0.0/imainet-1.0.0-docs.zip), extract it and open `index.html`. The HTML includes executable examples, plots, API signatures and a searchable index.

| Goal | Start here |
| --- | --- |
| Install and tune a first model | [Quickstart](source/quickstart.rst) and [15 annotated scripts](../examples/README.md) |
| Understand growth and mutation | [Algorithms](source/methods.rst) and [research lineage](source/research.rst) |
| Choose a validation split, random seed or execution mode | [Training](source/training.rst) and [search benchmarks](source/benchmark.rst) |
| Handle uncertain measurements | [Fuzzy SONIA](source/fuzzy.rst) |
| Model a sequence with hidden feedback | [Dynamic SSNN](source/dynamic.rst) |
| Fit a model under a node budget | [Pareto SSNN](source/pareto.rst) and [pruning and deployment](source/deployment.rst) |
| Look up a setting or debug a fitted model | [Parameters and troubleshooting](source/api.rst) |

## Build locally

From the repository root with Python 3.11 run

```bash
python -m pip install . -r docs/requirements.txt
sphinx-build -W -b html docs/source docs/_build/html
sphinx-build -W -b doctest docs/source docs/_build/doctest
```

Open `docs/_build/html/index.html`. The doctest run checks the quickstart and the deployment walkthrough.
