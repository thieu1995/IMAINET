"""Visualize the stored 243 fits without re-running optimizers.

Use python examples/plot_benchmark.py --csv results.csv to plot a new
full run of benchmark_mha.py. The experiment is described in
docs/source/benchmark.rst. All points below use the same three CV folds.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = Path(__file__).resolve().parents[1] / "docs/source/mha_folds.csv"
    parser.add_argument("--csv", default=data)
    parser.add_argument("--output", default="mha_comparison.png")
    args = parser.parse_args()
    with open(args.csv, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    # Each entry specifies epochs, population size and the symmetric bound.
    # First vary the budget, then hold the budget fixed while changing bounds.
    settings = [
        [(3, 6, "1.0"), (30, 20, "1.0"), (150, 50, "1.0")],
        [(150, 50, b) for b in ("0.15", "auto", "0.3", "1.0", "2.0")],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for panel, ax in enumerate(axes):
        x = np.arange(len(settings[panel]))
        for offset, name, color in zip(
            [-0.07, 0, 0.07], ["GWO", "PSO", "DE"], ["#00736e", "#bc471e", "#5053a0"]
        ):
            means = []
            for epochs, pop, bound in settings[panel]:
                scores = [
                    float(row["mae"])
                    for row in rows
                    if row["algorithm"] == "Original" + name
                    and row["objective"] == "half_mse"
                    and int(row["epochs"]) == epochs
                    and int(row["population"]) == pop
                    and row["bound"] == bound
                ]
                if len(scores) != 9:
                    raise ValueError("Expected three seeds × three folds. Run benchmark_mha.py --full.")
                means.append(np.mean(scores))
            ax.plot(x + offset, means, marker="o", color=color, label=name, lw=2)
        ax.set_xticks(
            x, ["3 × 6", "30 × 20", "150 × 50"] if panel == 0 else ["0.15", "auto", "0.30", "1", "2"]
        )
        ax.set_ylabel("Mean validation MAE")
        ax.set_xlabel(["Epochs × population", "Symmetric bound  (auto ≈ 0.245)"][panel])
        ax.set_title(["More search at fixed bounds (±1)", "Changing bounds at 150 × 50"][panel], loc="left")
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout(pad=1.6)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
