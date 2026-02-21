#!/usr/bin/env python3
"""
Publication-quality training curves visualization for EES-Transformer V2.

Usage:
    python scripts/plot_training_curves.py --log_file output/ees_v2_run_*/training_log.csv
    python scripts/plot_training_curves.py --log_file output/ees_v2_run_*/training_log.csv --output_dir figures/
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pathlib import Path

# Publication-quality settings
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Helvetica'],
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'axes.linewidth': 1.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'lines.linewidth': 1.5,
    'lines.markersize': 4,
})

# Color-blind friendly palette (IBM Design)
COLORS = {
    'train': '#648FFF',      # Blue
    'val': '#DC267F',        # Magenta
    'mlm': '#785EF0',        # Purple
    'tissue': '#FE6100',     # Orange
    'total': '#FFB000',      # Gold
}


def load_training_log(log_file: str) -> pd.DataFrame:
    """Load and validate training log CSV."""
    df = pd.read_csv(log_file)
    required_cols = ['epoch', 'train_loss', 'train_mlm_loss', 'train_tissue_loss',
                     'train_mlm_acc', 'train_tissue_acc', 'val_mlm_loss',
                     'val_tissue_loss', 'val_mlm_acc', 'val_tissue_acc']

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in log file: {missing}")

    return df


def plot_loss_curves(df: pd.DataFrame, ax: plt.Axes, title: str = "Training Loss"):
    """Plot training and validation loss curves."""
    epochs = df['epoch']

    # Total loss (train only, val is computed differently)
    ax.plot(epochs, df['train_loss'], color=COLORS['total'],
            label='Train (Total)', linestyle='-', marker='o', markevery=5)

    # Compute validation total loss for comparison
    val_total = df['val_mlm_loss'] * 0.6 + df['val_tissue_loss'] * 0.3
    ax.plot(epochs, val_total, color=COLORS['total'],
            label='Val (Total)', linestyle='--', marker='s', markevery=5)

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(title, fontweight='bold')
    ax.legend(loc='upper right', frameon=False)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(left=1)


def plot_component_losses(df: pd.DataFrame, ax: plt.Axes, title: str = "Component Losses"):
    """Plot MLM and Tissue classification losses separately."""
    epochs = df['epoch']

    # MLM loss
    ax.plot(epochs, df['train_mlm_loss'], color=COLORS['mlm'],
            label='Train MLM', linestyle='-', marker='o', markevery=5)
    ax.plot(epochs, df['val_mlm_loss'], color=COLORS['mlm'],
            label='Val MLM', linestyle='--', marker='s', markevery=5)

    # Tissue loss (secondary y-axis for better visualization)
    ax2 = ax.twinx()
    ax2.plot(epochs, df['train_tissue_loss'], color=COLORS['tissue'],
             label='Train Tissue', linestyle='-', marker='^', markevery=5)
    ax2.plot(epochs, df['val_tissue_loss'], color=COLORS['tissue'],
             label='Val Tissue', linestyle='--', marker='v', markevery=5)

    ax.set_xlabel('Epoch')
    ax.set_ylabel('MLM Loss', color=COLORS['mlm'])
    ax2.set_ylabel('Tissue Loss', color=COLORS['tissue'])
    ax.tick_params(axis='y', labelcolor=COLORS['mlm'])
    ax2.tick_params(axis='y', labelcolor=COLORS['tissue'])

    ax.set_title(title, fontweight='bold')

    # Combined legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right', frameon=False)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(left=1)


def plot_tissue_accuracy(df: pd.DataFrame, ax: plt.Axes, title: str = "Tissue Classification Accuracy"):
    """Plot tissue classification accuracy."""
    epochs = df['epoch']

    ax.plot(epochs, df['train_tissue_acc'] * 100, color=COLORS['train'],
            label='Train', linestyle='-', marker='o', markevery=5)
    ax.plot(epochs, df['val_tissue_acc'] * 100, color=COLORS['val'],
            label='Validation', linestyle='--', marker='s', markevery=5)

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(title, fontweight='bold')
    ax.legend(loc='lower right', frameon=False)
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(left=1)

    # Add final accuracy annotation
    final_train = df['train_tissue_acc'].iloc[-1] * 100
    final_val = df['val_tissue_acc'].iloc[-1] * 100
    ax.axhline(y=final_val, color=COLORS['val'], linestyle=':', alpha=0.5)
    ax.text(epochs.iloc[-1] * 0.98, final_val + 2, f'{final_val:.1f}%',
            color=COLORS['val'], ha='right', fontsize=9)


def plot_mlm_accuracy(df: pd.DataFrame, ax: plt.Axes, title: str = "MLM Accuracy"):
    """Plot MLM accuracy (note: starts very low, increases over training)."""
    epochs = df['epoch']

    ax.plot(epochs, df['train_mlm_acc'] * 100, color=COLORS['train'],
            label='Train', linestyle='-', marker='o', markevery=5)
    ax.plot(epochs, df['val_mlm_acc'] * 100, color=COLORS['val'],
            label='Validation', linestyle='--', marker='s', markevery=5)

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(title, fontweight='bold')
    ax.legend(loc='lower right', frameon=False)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(left=1)

    # Add final accuracy annotation
    final_train = df['train_mlm_acc'].iloc[-1] * 100
    final_val = df['val_mlm_acc'].iloc[-1] * 100
    ax.text(epochs.iloc[-1] * 0.98, final_val + 0.5, f'{final_val:.2f}%',
            color=COLORS['val'], ha='right', fontsize=9)


def plot_combined_figure(df: pd.DataFrame, output_path: Path):
    """Create a 2x2 combined figure."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    plot_loss_curves(df, axes[0, 0], title='A. Total Loss')
    plot_component_losses(df, axes[0, 1], title='B. Component Losses')
    plot_tissue_accuracy(df, axes[1, 0], title='C. Tissue Classification Accuracy')
    plot_mlm_accuracy(df, axes[1, 1], title='D. Masked Language Model Accuracy')

    plt.tight_layout()

    # Save in multiple formats
    fig.savefig(output_path / 'training_curves.pdf', format='pdf')
    fig.savefig(output_path / 'training_curves.png', format='png')
    print(f"Saved: {output_path / 'training_curves.pdf'}")
    print(f"Saved: {output_path / 'training_curves.png'}")

    return fig


def plot_single_panel_loss(df: pd.DataFrame, output_path: Path):
    """Create a single-panel loss figure."""
    fig, ax = plt.subplots(figsize=(5, 4))
    plot_loss_curves(df, ax, title='Training and Validation Loss')
    plt.tight_layout()

    fig.savefig(output_path / 'loss_curve.pdf', format='pdf')
    fig.savefig(output_path / 'loss_curve.png', format='png')
    print(f"Saved: {output_path / 'loss_curve.pdf'}")

    return fig


def plot_single_panel_tissue_acc(df: pd.DataFrame, output_path: Path):
    """Create a single-panel tissue accuracy figure."""
    fig, ax = plt.subplots(figsize=(5, 4))
    plot_tissue_accuracy(df, ax, title='Tissue Classification Accuracy')
    plt.tight_layout()

    fig.savefig(output_path / 'tissue_accuracy.pdf', format='pdf')
    fig.savefig(output_path / 'tissue_accuracy.png', format='png')
    print(f"Saved: {output_path / 'tissue_accuracy.pdf'}")

    return fig


def print_summary_statistics(df: pd.DataFrame):
    """Print summary statistics from training."""
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)

    print(f"\nTotal epochs: {len(df)}")

    # Best metrics
    best_tissue_epoch = df['val_tissue_acc'].idxmax() + 1
    best_tissue_acc = df['val_tissue_acc'].max() * 100

    best_mlm_epoch = df['val_mlm_loss'].idxmin() + 1
    best_mlm_loss = df['val_mlm_loss'].min()

    print(f"\nBest Tissue Classification:")
    print(f"  Epoch: {best_tissue_epoch}")
    print(f"  Validation Accuracy: {best_tissue_acc:.2f}%")
    print(f"  Training Accuracy: {df.loc[best_tissue_epoch-1, 'train_tissue_acc']*100:.2f}%")

    print(f"\nBest MLM Loss:")
    print(f"  Epoch: {best_mlm_epoch}")
    print(f"  Validation Loss: {best_mlm_loss:.4f}")
    print(f"  Validation Accuracy: {df.loc[best_mlm_epoch-1, 'val_mlm_acc']*100:.4f}%")

    print(f"\nFinal Epoch ({len(df)}):")
    print(f"  Train Loss: {df['train_loss'].iloc[-1]:.4f}")
    print(f"  Train Tissue Acc: {df['train_tissue_acc'].iloc[-1]*100:.2f}%")
    print(f"  Val Tissue Acc: {df['val_tissue_acc'].iloc[-1]*100:.2f}%")
    print(f"  Train MLM Acc: {df['train_mlm_acc'].iloc[-1]*100:.4f}%")
    print(f"  Val MLM Acc: {df['val_mlm_acc'].iloc[-1]*100:.4f}%")

    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Generate publication-quality training curves for EES-Transformer V2',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/plot_training_curves.py --log_file output/ees_v2_run_20251222_103918/training_log.csv
    python scripts/plot_training_curves.py --log_file output/*/training_log.csv --output_dir figures/
        """
    )

    parser.add_argument('--log_file', type=str, required=True,
                        help='Path to training_log.csv file')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for figures (default: same as log file)')
    parser.add_argument('--no_show', action='store_true',
                        help='Do not display figures (useful for batch processing)')
    parser.add_argument('--single_panels', action='store_true',
                        help='Also generate single-panel figures')

    args = parser.parse_args()

    # Resolve paths
    log_path = Path(args.log_file)
    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    output_path = Path(args.output_dir) if args.output_dir else log_path.parent
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading training log: {log_path}")
    df = load_training_log(log_path)

    # Print summary
    print_summary_statistics(df)

    # Generate figures
    print("Generating figures...")
    plot_combined_figure(df, output_path)

    if args.single_panels:
        plot_single_panel_loss(df, output_path)
        plot_single_panel_tissue_acc(df, output_path)

    if not args.no_show:
        plt.show()

    print("\nDone!")


if __name__ == '__main__':
    main()
