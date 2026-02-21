#!/usr/bin/env python3
"""
Generate publication-level sample status report for EES-Transformer dataset.

This script analyzes:
- Sample counts by tissue type
- Sample distribution by data source (SRA/ENA)
- Expression data coverage
- Publication-ready summary statistics and figures

Usage:
    python scripts/sample_status_report.py --data_dir data/ --output_dir reports/
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np

# Optional visualization imports
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def load_tissue_data(tissue_file: str) -> pd.DataFrame:
    """Load tissue annotation data."""
    df = pd.read_csv(tissue_file)

    # Standardize column names
    if 'Run' in df.columns:
        df = df.rename(columns={'Run': 'sample_id'})

    return df


def load_expression_data(tpm_file: str, nrows: int = None) -> pd.DataFrame:
    """Load expression data (header only for sample info, or full for stats)."""
    if nrows == 0:
        # Just get column names (sample IDs)
        df = pd.read_csv(tpm_file, nrows=0)
        return df
    return pd.read_csv(tpm_file, index_col=0, nrows=nrows)


def extract_study_prefix(sample_id: str) -> str:
    """
    Extract study prefix from sample ID.

    SRA/ENA run accessions follow pattern: [E|S|D]RR[0-9]+
    Samples from the same submission often share numeric prefixes.
    """
    # Get the database prefix (ERR, SRR, DRR)
    db_prefix = sample_id[:3]

    # Get first few digits as study grouping (submissions often sequential)
    numeric_part = sample_id[3:]
    if len(numeric_part) >= 4:
        study_prefix = f"{db_prefix}{numeric_part[:4]}"
    else:
        study_prefix = sample_id

    return study_prefix


def analyze_samples(tissue_df: pd.DataFrame, expression_samples: list) -> dict:
    """Comprehensive sample analysis."""
    results = {}

    # Basic counts
    results['total_samples_with_tissue'] = len(tissue_df)
    results['total_samples_with_expression'] = len(expression_samples)

    # Find overlap
    tissue_samples = set(tissue_df['sample_id'])
    expr_samples = set(expression_samples)
    overlap = tissue_samples & expr_samples

    results['samples_with_both'] = len(overlap)
    results['samples_tissue_only'] = len(tissue_samples - expr_samples)
    results['samples_expression_only'] = len(expr_samples - tissue_samples)

    # Database source distribution
    db_counts = defaultdict(int)
    for sample in tissue_df['sample_id']:
        prefix = sample[:3] if len(sample) >= 3 else 'UNK'
        db_counts[prefix] += 1
    results['database_distribution'] = dict(db_counts)

    # Tissue distribution
    tissue_counts = tissue_df['tissue'].value_counts().to_dict()
    results['tissue_distribution'] = tissue_counts
    results['num_tissue_types'] = len(tissue_counts)

    # Study-level grouping (approximate by prefix)
    study_counts = defaultdict(int)
    study_tissues = defaultdict(set)

    for _, row in tissue_df.iterrows():
        study = extract_study_prefix(row['sample_id'])
        study_counts[study] += 1
        study_tissues[study].add(row['tissue'])

    results['num_studies_approx'] = len(study_counts)
    results['study_sample_counts'] = dict(study_counts)
    results['study_tissues'] = {k: list(v) for k, v in study_tissues.items()}

    # Samples per study statistics
    study_sizes = list(study_counts.values())
    results['study_size_stats'] = {
        'min': min(study_sizes),
        'max': max(study_sizes),
        'mean': np.mean(study_sizes),
        'median': np.median(study_sizes),
    }

    return results


def generate_summary_table(results: dict) -> pd.DataFrame:
    """Generate publication-ready summary table."""
    rows = [
        ('Total samples with tissue annotation', results['total_samples_with_tissue']),
        ('Total samples with expression data', results['total_samples_with_expression']),
        ('Samples with both', results['samples_with_both']),
        ('Number of tissue types', results['num_tissue_types']),
        ('Approximate number of studies', results['num_studies_approx']),
    ]

    # Add database distribution
    for db, count in sorted(results['database_distribution'].items()):
        db_name = {'ERR': 'ENA (European)', 'SRR': 'SRA (NCBI)', 'DRR': 'DDBJ (Japan)'}.get(db, db)
        rows.append((f'Samples from {db_name}', count))

    df = pd.DataFrame(rows, columns=['Metric', 'Value'])
    return df


def generate_tissue_table(results: dict) -> pd.DataFrame:
    """Generate tissue distribution table."""
    tissue_dist = results['tissue_distribution']

    rows = []
    total = sum(tissue_dist.values())

    for tissue, count in sorted(tissue_dist.items(), key=lambda x: -x[1]):
        pct = count / total * 100
        rows.append({
            'Tissue': tissue,
            'Sample Count': count,
            'Percentage': f'{pct:.1f}%',
        })

    df = pd.DataFrame(rows)
    return df


def generate_study_table(results: dict, top_n: int = 20) -> pd.DataFrame:
    """Generate top studies table."""
    study_counts = results['study_sample_counts']
    study_tissues = results['study_tissues']

    # Sort by sample count
    sorted_studies = sorted(study_counts.items(), key=lambda x: -x[1])[:top_n]

    rows = []
    for study, count in sorted_studies:
        tissues = study_tissues[study]
        rows.append({
            'Study Prefix': study,
            'Sample Count': count,
            'Tissue Types': len(tissues),
            'Tissues': ', '.join(sorted(tissues)[:5]) + ('...' if len(tissues) > 5 else ''),
        })

    df = pd.DataFrame(rows)
    return df


def plot_tissue_distribution(results: dict, output_path: Path):
    """Create tissue distribution bar plot."""
    if not HAS_MATPLOTLIB:
        print("matplotlib not available, skipping plots")
        return

    tissue_dist = results['tissue_distribution']

    # Sort by count
    sorted_items = sorted(tissue_dist.items(), key=lambda x: -x[1])
    tissues = [item[0] for item in sorted_items]
    counts = [item[1] for item in sorted_items]

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))

    # Color by major categories
    colors = []
    for tissue in tissues:
        if tissue in ['leaf', 'seedling', 'shoot', 'cotyledon', 'hypocotyl']:
            colors.append('#2ecc71')  # Green - vegetative
        elif tissue in ['root']:
            colors.append('#9b59b6')  # Purple - root
        elif tissue in ['flower', 'pollen', 'ovule', 'seed', 'embryo', 'endosperm', 'fruit', 'inflorescence']:
            colors.append('#e74c3c')  # Red - reproductive
        elif tissue in ['callus', 'cell', 'protoplast']:
            colors.append('#3498db')  # Blue - cell culture
        else:
            colors.append('#95a5a6')  # Gray - other

    bars = ax.barh(range(len(tissues)), counts, color=colors)
    ax.set_yticks(range(len(tissues)))
    ax.set_yticklabels(tissues)
    ax.invert_yaxis()
    ax.set_xlabel('Number of Samples')
    ax.set_title('Sample Distribution by Tissue Type')

    # Add count labels
    for i, (bar, count) in enumerate(zip(bars, counts)):
        ax.text(count + max(counts) * 0.01, i, str(count), va='center', fontsize=8)

    # Legend
    legend_patches = [
        mpatches.Patch(color='#2ecc71', label='Vegetative'),
        mpatches.Patch(color='#9b59b6', label='Root'),
        mpatches.Patch(color='#e74c3c', label='Reproductive'),
        mpatches.Patch(color='#3498db', label='Cell culture'),
        mpatches.Patch(color='#95a5a6', label='Other'),
    ]
    ax.legend(handles=legend_patches, loc='lower right')

    plt.tight_layout()
    plt.savefig(output_path / 'tissue_distribution.png', dpi=150)
    plt.savefig(output_path / 'tissue_distribution.pdf')
    plt.close()

    print(f"Saved: {output_path / 'tissue_distribution.png'}")


def plot_study_size_distribution(results: dict, output_path: Path):
    """Create study size distribution histogram."""
    if not HAS_MATPLOTLIB:
        return

    study_sizes = list(results['study_sample_counts'].values())

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(study_sizes, bins=30, color='steelblue', edgecolor='white')
    ax.set_xlabel('Samples per Study')
    ax.set_ylabel('Number of Studies')
    ax.set_title('Distribution of Study Sizes')

    # Add statistics annotation
    stats_text = (
        f"Total studies: {len(study_sizes)}\n"
        f"Median: {np.median(study_sizes):.0f}\n"
        f"Mean: {np.mean(study_sizes):.1f}\n"
        f"Max: {max(study_sizes)}"
    )
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_path / 'study_size_distribution.png', dpi=150)
    plt.savefig(output_path / 'study_size_distribution.pdf')
    plt.close()

    print(f"Saved: {output_path / 'study_size_distribution.png'}")


def plot_database_pie(results: dict, output_path: Path):
    """Create database source pie chart."""
    if not HAS_MATPLOTLIB:
        return

    db_dist = results['database_distribution']

    labels = []
    sizes = []
    colors_map = {'SRR': '#3498db', 'ERR': '#e74c3c', 'DRR': '#2ecc71'}
    colors = []

    for db, count in sorted(db_dist.items(), key=lambda x: -x[1]):
        db_name = {'ERR': 'ENA', 'SRR': 'SRA', 'DRR': 'DDBJ'}.get(db, db)
        labels.append(f'{db_name}\n({count:,})')
        sizes.append(count)
        colors.append(colors_map.get(db, '#95a5a6'))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax.set_title('Samples by Database Source')

    plt.tight_layout()
    plt.savefig(output_path / 'database_distribution.png', dpi=150)
    plt.savefig(output_path / 'database_distribution.pdf')
    plt.close()

    print(f"Saved: {output_path / 'database_distribution.png'}")


def print_report(results: dict, summary_df: pd.DataFrame, tissue_df: pd.DataFrame, study_df: pd.DataFrame):
    """Print formatted report to console."""
    print("\n" + "=" * 70)
    print("ARABIDOPSIS RNA-SEQ SAMPLE STATUS REPORT")
    print("=" * 70)

    print("\n## Summary Statistics\n")
    print(summary_df.to_string(index=False))

    print("\n" + "-" * 70)
    print("\n## Tissue Distribution\n")
    print(tissue_df.to_string(index=False))

    print("\n" + "-" * 70)
    print("\n## Top 20 Studies by Sample Count\n")
    print(study_df.to_string(index=False))

    print("\n" + "-" * 70)
    print("\n## Study Size Statistics\n")
    stats = results['study_size_stats']
    print(f"  Minimum samples per study: {stats['min']}")
    print(f"  Maximum samples per study: {stats['max']}")
    print(f"  Mean samples per study: {stats['mean']:.1f}")
    print(f"  Median samples per study: {stats['median']:.0f}")

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='Generate publication-level sample status report',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument('--data_dir', type=str, default='data/',
                        help='Directory containing data files')
    parser.add_argument('--tissue_file', type=str, default=None,
                        help='Path to tissue CSV file (default: data_dir/arabi_tissues.csv)')
    parser.add_argument('--tpm_file', type=str, default=None,
                        help='Path to TPM CSV file (default: data_dir/tpm_values.csv)')
    parser.add_argument('--output_dir', type=str, default='reports/',
                        help='Output directory for reports and figures')
    parser.add_argument('--no_plots', action='store_true',
                        help='Skip generating plots')

    args = parser.parse_args()

    # Resolve paths
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tissue_file = args.tissue_file or data_dir / 'arabi_tissues.csv'
    tpm_file = args.tpm_file or data_dir / 'tpm_values.csv'

    # Load data
    print(f"Loading tissue annotations from: {tissue_file}")
    tissue_df = load_tissue_data(tissue_file)
    print(f"  Loaded {len(tissue_df)} samples")

    print(f"Loading expression data header from: {tpm_file}")
    expr_df = load_expression_data(tpm_file, nrows=0)
    expression_samples = [col for col in expr_df.columns if col != 'Name']
    print(f"  Found {len(expression_samples)} samples in expression matrix")

    # Analyze
    print("\nAnalyzing samples...")
    results = analyze_samples(tissue_df, expression_samples)

    # Generate tables
    summary_df = generate_summary_table(results)
    tissue_table = generate_tissue_table(results)
    study_table = generate_study_table(results)

    # Print report
    print_report(results, summary_df, tissue_table, study_table)

    # Save tables
    summary_df.to_csv(output_dir / 'summary_statistics.csv', index=False)
    tissue_table.to_csv(output_dir / 'tissue_distribution.csv', index=False)
    study_table.to_csv(output_dir / 'top_studies.csv', index=False)

    # Save full results as JSON
    # Convert numpy types for JSON serialization
    json_results = {}
    for key, value in results.items():
        if isinstance(value, dict):
            json_results[key] = {
                k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                for k, v in value.items()
            }
        elif isinstance(value, (np.floating, np.integer)):
            json_results[key] = float(value)
        else:
            json_results[key] = value

    with open(output_dir / 'full_analysis.json', 'w') as f:
        json.dump(json_results, f, indent=2)

    print(f"\nTables saved to: {output_dir}")

    # Generate plots
    if not args.no_plots and HAS_MATPLOTLIB:
        print("\nGenerating plots...")
        plot_tissue_distribution(results, output_dir)
        plot_study_size_distribution(results, output_dir)
        plot_database_pie(results, output_dir)

    print("\nDone!")


if __name__ == '__main__':
    main()
