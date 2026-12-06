"""Matplotlib charts for the demo."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "naive_latest": "Naive join\n(latest row)",
    "naive_nearest": "merge_asof\n(nearest)",
    "pit_event_time_only": "Point-in-time\n(event time only)",
    "point_in_time": "Point-in-time\n(event + arrival time)",
}


def plot_auc_inflation(summary: Mapping[str, Mapping[str, float]], path: Path) -> None:
    """Grouped bars: AUC the team sees offline vs AUC when scored on serving-time features."""
    names = list(summary)
    x = range(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.6))
    off = [summary[n]["offline_auc_mean"] for n in names]
    off_sd = [summary[n]["offline_auc_std"] for n in names]
    prod = [summary[n]["production_auc_mean"] for n in names]
    prod_sd = [summary[n]["production_auc_std"] for n in names]
    b1 = ax.bar(
        [i - width / 2 for i in x],
        off,
        width,
        yerr=off_sd,
        label="Offline (what you see)",
        color="#4c78a8",
        capsize=3,
    )
    b2 = ax.bar(
        [i + width / 2 for i in x],
        prod,
        width,
        yerr=prod_sd,
        label="Production (point-in-time features)",
        color="#e45756",
        capsize=3,
    )
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{bar.get_height():.3f}",
                ha="center",
                fontsize=8,
            )
    ax.axhline(0.5, color="grey", linestyle=":", linewidth=1)
    ax.set_xticks(list(x), [LABELS.get(n, n) for n in names], fontsize=8)
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("Holdout ROC AUC (mean of seeds)")
    ax.set_title("Same model, same data: how the training join changes the AUC you report")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
