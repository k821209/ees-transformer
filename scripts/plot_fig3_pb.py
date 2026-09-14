"""Fig 3 v2: per-PB UMAP from real encoder embeddings (181,660 × 768).

Replaces the v1 figure (which used only the 31 × 768 cell-type embedding *parameter*
table — no data). This version runs UMAP on the actual tissue-branch mean-pool
output for every pseudo-bulk, then colors by cell type with biological-group hue
families.

Panels:
  (a) UMAP scatter of all 181,660 PBs, colored by cell type, hue family by group
  (b) UMAP scatter, points colored by per-PB classification confidence
  (c) Per-cell-type accuracy bar chart (31 bars sorted by accuracy, n annotated)

Input:  pb_results/pb_embeddings.npz
        keys: embeddings (N, 768), cell_types (N,), sample_ids (N,),
              cell_type_index (N,), pred_index (N,), pred_confidence (N,),
              tissue_vocab (31,)
Output: pb_results/Figure_3_pb.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgb
import umap

HERE = Path(__file__).parent
NPZ = HERE / "pb_results" / "pb_embeddings.npz"
OUT = HERE / "pb_results" / "Figure_3_pb.png"
UMAP_CACHE = HERE / "pb_results" / "pb_umap_xy.npz"

# Biological group mapping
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
GROUP_BASE = {
    "root":     "#8B4513",
    "vascular": "#1E90FF",
    "leaf":     "#228B22",
    "meristem": "#9932CC",
    "shoot":    "#FF8C00",
}
GROUP_LABEL = {
    "root":     "Root",
    "leaf":     "Leaf",
    "vascular": "Vascular",
    "meristem": "Meristem",
    "shoot":    "Shoot epidermis",
}


def generate_celltype_colors(cell_types, groups):
    """Each cell type gets a distinct hue within its group's color family."""
    base = {g: np.array(to_rgb(GROUP_BASE[g])) for g in GROUP_BASE}
    by_group = {}
    for ct, g in zip(cell_types, groups):
        by_group.setdefault(g, []).append(ct)
    color_map = {}
    for g, types in by_group.items():
        types = sorted(set(types))
        n = len(types)
        for i, t in enumerate(types):
            # Vary lightness around the base color: 0.55..1.15
            factor = 0.55 + (i / max(n - 1, 1)) * 0.60
            c = np.clip(base[g] * factor + (1 - factor) * np.array([0.85, 0.85, 0.85]) * 0.3, 0, 1)
            color_map[t] = tuple(c)
    return color_map


def main():
    print(f"Loading embeddings from {NPZ}...")
    data = np.load(NPZ, allow_pickle=True)
    emb = data["embeddings"].astype(np.float32)                   # (181660, 768)
    cell_types = np.array([str(x) for x in data["cell_types"]])
    pred_idx = data["pred_index"]
    cell_type_idx = data["cell_type_index"]
    conf = data["pred_confidence"]
    tissue_vocab = [str(x) for x in data["tissue_vocab"]]
    n_total = emb.shape[0]
    print(f"  N = {n_total}, dim = {emb.shape[1]}")
    print(f"  Unique cell types: {len(set(cell_types))}")

    # Group assignment per PB
    groups = np.array([GROUP[c] for c in cell_types])

    # --- UMAP (reduce 181k × 768 -> 181k × 2), cached ---
    if UMAP_CACHE.exists():
        print(f"Loading cached UMAP coords from {UMAP_CACHE}...")
        xy = np.load(UMAP_CACHE)["xy"]
        print(f"  UMAP shape: {xy.shape}")
    else:
        print("Running UMAP (this takes 2-5 min on 181k × 768)...")
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=30,
            min_dist=0.3,
            metric="cosine",
            random_state=42,
            verbose=True,
            low_memory=False,
        )
        xy = reducer.fit_transform(emb)
        print(f"  UMAP shape: {xy.shape}")
        np.savez_compressed(UMAP_CACHE, xy=xy)
        print(f"  Cached to {UMAP_CACHE}")

    # --- Color map per cell type ---
    color_map = generate_celltype_colors(cell_types, groups)
    colors = np.array([color_map[c] for c in cell_types])

    # --- Per-cell-type accuracy ---
    correct = (pred_idx == cell_type_idx).astype(int)
    df = pd.DataFrame({"cell_type": cell_types, "correct": correct})
    acc_df = df.groupby("cell_type").agg(
        n=("correct", "size"),
        acc=("correct", "mean"),
    ).reset_index()
    acc_df["group"] = acc_df["cell_type"].map(GROUP)
    acc_df = acc_df.sort_values(["group", "acc", "n"], ascending=[True, False, False])

    # --- Figure (2 panels: UMAP + per-cell-type accuracy) ---
    fig = plt.figure(figsize=(15, 7), dpi=150)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.5, 1.1],
        wspace=0.22, left=0.04, right=0.99, top=0.92, bottom=0.10,
    )

    # Panel (a): UMAP scatter colored by cell type (with group color families)
    ax_a = fig.add_subplot(gs[0, 0])
    # Plot small dots, alpha by confidence
    sizes = 2.0 + (conf - 0.5) * 3.0
    sizes = np.clip(sizes, 1, 6)
    # Draw in order of group: vascular, root, leaf, meristem, shoot (largest first for visibility)
    order = np.argsort([{"vascular": 0, "root": 1, "leaf": 2, "meristem": 3, "shoot": 4}[g] for g in groups])
    ax_a.scatter(
        xy[order, 0], xy[order, 1], c=colors[order],
        s=sizes[order], alpha=0.5, linewidths=0, rasterized=True,
    )
    # Annotate cell-type centroid labels
    for ct in sorted(set(cell_types)):
        mask = cell_types == ct
        if mask.sum() < 50:
            continue
        cx, cy = xy[mask, 0].mean(), xy[mask, 1].mean()
        ax_a.annotate(
            ct, (cx, cy), fontsize=7,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7),
        )
    ax_a.set_xlabel("UMAP 1", fontsize=10)
    ax_a.set_ylabel("UMAP 2", fontsize=10)
    ax_a.set_title(f"a  Per-PB UMAP of tissue-branch embeddings  (n = {n_total:,} PBs across 31 cell types)",
                   fontsize=11, fontweight="bold", loc="left")
    ax_a.spines[["top", "right"]].set_visible(False)
    # Legend by biological group
    legend_handles = [
        mpatches.Patch(color=GROUP_BASE[g], label=GROUP_LABEL[g])
        for g in ("root", "vascular", "leaf", "meristem", "shoot")
    ]
    ax_a.legend(handles=legend_handles, loc="upper right", frameon=False, fontsize=9, title="Biological group")

    # Panel (b): per-cell-type accuracy bar chart
    ax_c = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(len(acc_df))[::-1]
    bar_colors = [color_map[ct] for ct in acc_df["cell_type"]]
    bars = ax_c.barh(y_pos, acc_df["acc"], color=bar_colors, alpha=0.9, height=0.75, edgecolor="white", linewidth=0.4)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(acc_df["cell_type"], fontsize=7)
    for tick, g in zip(ax_c.get_yticklabels(), acc_df["group"]):
        tick.set_color(GROUP_BASE[g])
        tick.set_fontweight("bold")
    # Annotate with (n) on each bar
    for y, ct, n_, acc in zip(y_pos, acc_df["cell_type"], acc_df["n"], acc_df["acc"]):
        label = f"n={int(n_):>5,}  {acc*100:.2f}%"
        ax_c.text(min(acc + 0.005, 1.005), y, label, va="center", fontsize=6.5, color="#444444")
    ax_c.set_xlim(0.95, 1.025)
    ax_c.axvline(x=1.0, color="#aaa", lw=0.5, ls="--", alpha=0.6)
    ax_c.set_xlabel("Accuracy (range 0.95–1.00)", fontsize=10)
    ax_c.set_title(f"b  Per-cell-type accuracy  (overall 99.98%, sorted by group then accuracy)",
                   fontsize=11, fontweight="bold", loc="left")
    ax_c.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Figure 3.  EES-Transformer V2 tissue-branch embeddings cluster scPlantDB pseudo-bulks by cell type "
        "(n = 181,660 PBs, 31 cell types, 99.98% test accuracy)",
        fontsize=11, y=0.995,
    )

    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"Saved {OUT}")
    print(f"Overall accuracy: {correct.mean() * 100:.4f}% ({correct.sum()}/{n_total})")


if __name__ == "__main__":
    main()
