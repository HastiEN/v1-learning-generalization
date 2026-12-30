"""Plots for selectivity distributions, regional fractions and transfer metrics."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_results(neurons: pd.DataFrame, summary: pd.DataFrame, transfers: pd.DataFrame, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    original = neurons[(neurons.area == "V1") & (neurons.stimulus_1 == 2)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for ax, paradigm in zip(axes, ("sup", "unsup")):
        for phase in ("before", "after"):
            s = original.loc[original.session == f"{paradigm}_{phase}", "dprime"].dropna()
            if len(s):
                ax.hist(s, bins=60, density=True, alpha=.5, label=phase)
        ax.set(title={"sup": "Supervised", "unsup": "Unsupervised"}[paradigm], xlabel="d′ (leaf1 vs circle1)", ylabel="Density")
        if ax.has_data():
            ax.legend()
    fig.tight_layout()
    fig.savefig(output / "v1_selectivity_distributions.png", dpi=160)
    plt.close(fig)

    familiar = summary[(summary.stimulus_1 == 2) & summary.session.isin(["sup_before", "sup_after", "unsup_before", "unsup_after"])]
    if not familiar.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        table = familiar.pivot(index="area", columns="session", values="fraction_selective").reindex(["V1", "mHV", "lHV", "aHV"])
        table = table.reindex(columns=[x for x in ["sup_before", "sup_after", "unsup_before", "unsup_after"] if x in table])
        (100 * table).plot.bar(ax=ax, rot=0)
        ax.set(ylabel="Selective neurons (%)", title="Descriptive selectivity by region")
        fig.tight_layout()
        fig.savefig(output / "regional_selectivity.png", dpi=160)
        plt.close(fig)

    test = neurons[neurons.session.isin(["sup_test", "unsup_test"])]
    if not test.empty:
        fig, axes = plt.subplots(2, 2, figsize=(9, 7), squeeze=False)
        for col, session in enumerate(("sup_test", "unsup_test")):
            for row, stimulus_id in enumerate((2, 3)):
                ax = axes[row, col]
                vals = test[(test.session == session) & (test.stimulus_1 == stimulus_id)]
                ax.scatter(-vals.y, vals.x, s=.3, c="gray", alpha=.2, rasterized=True)
                dp = vals.dprime.to_numpy()
                chosen = np.isfinite(dp) & (np.abs(dp) >= float(summary.threshold.iloc[0]))
                ax.scatter(-vals.y[chosen], vals.x[chosen], s=3, c=np.where(dp[chosen] > 0, "#3b6fb6", "#d34b47"), alpha=.6, rasterized=True)
                ax.set(title=f"{session}: leaf{row+1} vs circle1", aspect="equal")
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(output / "novel_stimulus_selectivity_maps.png", dpi=160)
        plt.close(fig)

    if not transfers.empty:
        fig, ax = plt.subplots(figsize=(9, max(3, .46 * len(transfers))))
        labels = transfers.source + " → " + transfers.target
        ax.barh(labels, transfers.balanced_accuracy, color="#3b6fb6")
        ax.axvline(.5, linestyle="--", color="gray", label="Binary balanced chance")
        ax.set(xlim=(0, 1), xlabel="Balanced accuracy", title="Exploratory cross-session transfer")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "cross_session_transfer.png", dpi=160)
        plt.close(fig)
