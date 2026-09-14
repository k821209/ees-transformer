"""Figure 2: confusion matrix + MLM ceiling baselines for single-cell EES-Transformer V2.

Panels:
  (a) Row-normalized 31×31 confusion matrix from 181,660 PB classifications,
      ordered by biological group (root → vascular → leaf → meristem → shoot
      epidermis). Log color scale to reveal off-diagonal structure despite
      99.98% accuracy.
  (b) MLM ceiling baselines: trained model (10.21%) vs three principled
      baselines on the 63,121-token vocabulary (uniform random, marginal-
      frequency sampling, always-argmax). Log y-axis with fold-improvement
      annotations.

Inputs:
  pb_results/pb_predictions.csv  — per-PB true vs predicted (181,660 rows)
  Baseline numbers hard-coded from training_results_20260514.md / Methods.

Output:
  pb_results/Figure_2.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = Path(__file__).parent
CSV = HERE / "pb_results" / "pb_predictions.csv"
OUT = HERE / "pb_results" / "Figure_2.png"

# Biological group mapping (matches Fig 3)
GROUP = {
    "Root cortex": "root", "Root endodermis": "root", "Root hair": "root",
    "Root cap": "root", "Root stele": "root", "Root epidermis": "root",
    "Root procambium": "root", "Lateral root cap": "root",
    "Columella root cap": "root", "Non-hair": "root",
    "Phloem": "vascular", "Xylem": "vascular", "Protoxylem": "vascular",
    "Metaxylem": "vascular", "Companion cell": "vascular",
    "Sieve element": "vascular", "Phloem parenchyma": "vascular",
    "Phloem pole pericycle": "vascular", "Xylem pole pericycle": "vascular",
    "Pericycle": "vascular", "Vascular tissue": "vascular",
    "Mesophyll": "leaf", "Guard cell": "leaf", "Leaf epidermis": "leaf",
    "Leaf pavement cell": "leaf", "Bundle sheath": "leaf",
    "Hydathodes": "leaf",
    "Shoot apical meristem": "meristem", "Stem cell niche": "meristem",
    "Meristematic cell": "meristem",
    "Shoot system epidermis": "shoot",
}
GROUP_ORDER = ["root", "vascular", "leaf", "meristem", "shoot"]
GROUP_COLOR = {
    "root":     "#8B4513",
    "vascular": "#1E90FF",
    "leaf":     "#228B22",
    "meristem": "#9932CC",
    "shoot":    "#FF8C00",
}

# Baselines (from Methods §"MLM ceiling baseline computation")
BASELINES = [
    ("Uniform\nrandom", 1.58e-5, "#bbbbbb"),
    ("Marginal-\nfrequency",   7.0e-5, "#999999"),
    ("Always-\nargmax", 1.46e-4, "#666666"),
    ("Trained\nmodel",     0.1021, "#1f6feb"),
]


def confusion_matrix_panel(ax, df, fig):
    # Order cell types: group first, then alphabetical within group
    classes = sorted(set(df["true_cell_type"]) | set(df["predicted_cell_type"]),
                     key=lambda c: (GROUP_ORDER.index(GROUP[c]), c))
    idx = {c: i for i, c in enumerate(classes)}
    n = len(classes)

    M = np.zeros((n, n), dtype=np.float64)
    for t, p in zip(df["true_cell_type"], df["predicted_cell_type"]):
        M[idx[t], idx[p]] += 1
    row_sums = M.sum(axis=1, keepdims=True)
    P = M / np.maximum(row_sums, 1)  # row-normalized (recall per true class)

    # Plot with log color scale to reveal off-diagonal structure
    # Set near-zero floor for log scale
    floor = 1e-4
    P_for_plot = np.where(P > 0, P, floor)
    im = ax.imshow(
        P_for_plot,
        cmap="magma",
        norm=LogNorm(vmin=floor, vmax=1.0),
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=90, fontsize=6.5)
    ax.set_yticklabels(classes, fontsize=6.5)
    for tick in ax.get_xticklabels():
        tick.set_color(GROUP_COLOR[GROUP[tick.get_text()]])
        tick.set_fontweight("bold")
    for tick in ax.get_yticklabels():
        tick.set_color(GROUP_COLOR[GROUP[tick.get_text()]])
        tick.set_fontweight("bold")
    ax.set_xlabel("Predicted cell type", fontsize=10)
    ax.set_ylabel("True cell type", fontsize=10)

    # Group separators
    boundaries = []
    prev = None
    for i, c in enumerate(classes):
        g = GROUP[c]
        if g != prev:
            boundaries.append(i - 0.5)
            prev = g
    boundaries.append(n - 0.5)
    for b in boundaries[1:-1]:
        ax.axhline(b, color="white", lw=0.7, alpha=0.7)
        ax.axvline(b, color="white", lw=0.7, alpha=0.7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("Row-normalized rate (log scale)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    ax.set_title("a  Confusion matrix (181,660 PBs across 31 cell types, ordered by biological group)",
                 fontsize=11, fontweight="bold", loc="left")


def mlm_baseline_panel(ax):
    labels = [b[0] for b in BASELINES]
    values = [b[1] for b in BASELINES]
    colors = [b[2] for b in BASELINES]
    trained = values[-1]

    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, edgecolor="white", linewidth=0.6,
                  width=0.62, log=True)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, ha="center")
    # Sub-label row below each: the exact baseline definition
    sub_labels = ["1 / 63,121", "Σ p²", "most-frequent", "EES-Transformer V2"]
    for xi, sub in zip(x, sub_labels):
        ax.text(xi, -0.18, sub, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color="#666", style="italic")
    ax.set_yscale("log")
    ax.set_ylim(5e-6, 0.5)
    ax.set_ylabel("Masked-token accuracy (log scale)", fontsize=10)
    ax.set_title("b  MLM ceiling baselines on the 63,121-token vocabulary",
                 fontsize=11, fontweight="bold", loc="left")
    ax.grid(axis="y", which="major", color="#dddddd", lw=0.6, alpha=0.7, zorder=0)

    # Annotate accuracy value on each bar
    for xi, v, lbl in zip(x, values, labels):
        ax.text(xi, v * 1.5, f"{v*100:.4f}%", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color="#222")

    # Fold-improvement annotations (trained ÷ baseline) for the 3 baselines
    for xi, v in zip(x[:-1], values[:-1]):
        fold = trained / v
        ax.annotate(
            "", xy=(xi, trained * 0.93), xytext=(xi, v * 4),
            arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.0),
        )
        ax.text(xi, np.sqrt(v * trained), f"{fold:,.0f}×",
                ha="center", va="center", fontsize=9, color="#c62828",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c62828", lw=0.7))

    ax.spines[["top", "right"]].set_visible(False)


def main():
    print(f"Loading predictions from {CSV}...")
    df = pd.read_csv(CSV)
    print(f"  N = {len(df):,}")
    n_correct = int((df["true_cell_type"] == df["predicted_cell_type"]).sum())
    acc = n_correct / len(df)
    print(f"  Overall accuracy: {acc*100:.4f}%")

    fig = plt.figure(figsize=(16, 7.5), dpi=200)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.6, 1.0],
        wspace=0.30, left=0.07, right=0.97, top=0.91, bottom=0.20,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    confusion_matrix_panel(ax_a, df, fig)
    mlm_baseline_panel(ax_b)

    fig.suptitle(
        "Figure 2.  EES-Transformer V2 single-cell training results: 99.98% per-PB cell-type accuracy across "
        "31 Arabidopsis cell types, and an MLM information ceiling at 10.21% (≈700× over the always-argmax baseline)",
        fontsize=10.5, y=0.985,
    )

    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
