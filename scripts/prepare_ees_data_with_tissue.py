#!/usr/bin/env python3
"""
Prepare Extreme Expression Set (EES) data with tissue labels for multi-task training.

This script extends prepare_ees_data.py to also:
1. Output sample IDs in the same order as sentences
2. Create tissue label vocabulary
3. Save mapping files for tissue prediction

Output files:
- ees_sentences.txt: One sentence per line (extreme genes)
- ees_sample_ids.txt: One sample ID per line (same order as sentences)
- ees_vocab.txt: Gene+state token vocabulary
- tissue_vocab.txt: Tissue label vocabulary
- gene_percentiles.csv: Per-gene percentile thresholds
- ees_data_stats.json: Statistics
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json


def compute_gene_percentiles(tpm_df: pd.DataFrame,
                             lower_percentile: float = 5.0,
                             upper_percentile: float = 95.0) -> pd.DataFrame:
    """
    Compute per-gene percentile thresholds across all samples.

    Args:
        tpm_df: DataFrame with genes as rows, samples as columns
        lower_percentile: Lower percentile threshold (default 5%)
        upper_percentile: Upper percentile threshold (default 95%)

    Returns:
        DataFrame with columns [gene_id, q_lower, q_upper]
    """
    print(f"Computing {lower_percentile}th and {upper_percentile}th percentiles per gene...")

    # Compute percentiles for each gene (row-wise)
    q_lower = np.percentile(tpm_df.values, lower_percentile, axis=1)
    q_upper = np.percentile(tpm_df.values, upper_percentile, axis=1)

    percentiles_df = pd.DataFrame({
        'gene_id': tpm_df.index,
        'q_lower': q_lower,
        'q_upper': q_upper
    })

    print(f"  Computed percentiles for {len(percentiles_df)} genes")
    return percentiles_df


def extract_extreme_genes(sample_values: np.ndarray,
                         gene_ids: np.ndarray,
                         q_lower: np.ndarray,
                         q_upper: np.ndarray) -> list:
    """
    Extract extreme genes for a single sample.

    Args:
        sample_values: TPM values for one sample
        gene_ids: Array of gene IDs
        q_lower: Lower percentile thresholds per gene
        q_upper: Upper percentile thresholds per gene

    Returns:
        List of tokens like ["Gene1_UP", "Gene2_DOWN", ...]
    """
    extreme_genes = []

    # Find DOWN genes (below 5th percentile)
    down_mask = sample_values < q_lower
    for gene_id in gene_ids[down_mask]:
        extreme_genes.append(f"{gene_id}_DOWN")

    # Find UP genes (above 95th percentile)
    up_mask = sample_values > q_upper
    for gene_id in gene_ids[up_mask]:
        extreme_genes.append(f"{gene_id}_UP")

    return extreme_genes


def load_tissue_labels(tissue_file: str) -> dict:
    """
    Load tissue labels from CSV file.

    Args:
        tissue_file: Path to tissue CSV file (columns: Run, tissue)

    Returns:
        Dictionary mapping sample_id -> tissue
    """
    print(f"Loading tissue labels from {tissue_file}...")
    tissue_df = pd.read_csv(tissue_file)

    # Handle different column naming conventions
    if 'Run' in tissue_df.columns:
        sample_col = 'Run'
    elif 'sample_id' in tissue_df.columns:
        sample_col = 'sample_id'
    else:
        sample_col = tissue_df.columns[0]

    if 'tissue' in tissue_df.columns:
        tissue_col = 'tissue'
    else:
        tissue_col = tissue_df.columns[1]

    tissue_map = dict(zip(tissue_df[sample_col], tissue_df[tissue_col]))
    print(f"  Loaded {len(tissue_map)} tissue labels")

    # Print tissue distribution
    tissue_counts = tissue_df[tissue_col].value_counts()
    print(f"  Unique tissues: {len(tissue_counts)}")
    print(f"  Top 5 tissues: {dict(tissue_counts.head())}")

    return tissue_map


def create_tissue_vocabulary(tissue_labels: list, output_file: Path) -> dict:
    """
    Create tissue vocabulary file.

    Args:
        tissue_labels: List of tissue names
        output_file: Path to output vocabulary file

    Returns:
        Dictionary mapping tissue -> index
    """
    # Get unique tissues, sorted by frequency
    tissue_counts = pd.Series(tissue_labels).value_counts()
    unique_tissues = tissue_counts.index.tolist()

    # Write vocabulary
    with open(output_file, 'w') as f:
        for tissue in unique_tissues:
            f.write(f"{tissue}\n")

    # Create mapping
    tissue2id = {tissue: idx for idx, tissue in enumerate(unique_tissues)}

    print(f"Created tissue vocabulary with {len(unique_tissues)} classes")
    return tissue2id


def create_ees_sentences_with_tissue(
    tpm_df: pd.DataFrame,
    percentiles_df: pd.DataFrame,
    tissue_map: dict,
    sentences_file: Path,
    sample_ids_file: Path
) -> dict:
    """
    Create EES sentence file with corresponding sample IDs.

    Args:
        tpm_df: DataFrame with genes as rows, samples as columns
        percentiles_df: DataFrame with per-gene percentile thresholds
        tissue_map: Dictionary mapping sample_id -> tissue
        sentences_file: Path to output sentence file
        sample_ids_file: Path to output sample IDs file

    Returns:
        Statistics dictionary
    """
    gene_ids = tpm_df.index.values
    q_lower = percentiles_df['q_lower'].values
    q_upper = percentiles_df['q_upper'].values

    stats = {
        'total_samples': 0,
        'samples_with_tissue': 0,
        'samples_without_tissue': 0,
        'total_genes': len(gene_ids),
        'tokens_per_sample': [],
        'up_per_sample': [],
        'down_per_sample': [],
        'tissue_labels': []
    }

    print(f"Extracting extreme genes for {len(tpm_df.columns)} samples...")

    with open(sentences_file, 'w') as f_sent, open(sample_ids_file, 'w') as f_ids:
        for sample_id in tqdm(tpm_df.columns, desc="Processing samples"):
            # Check if sample has tissue label
            tissue = tissue_map.get(sample_id, None)

            # Only include samples with tissue labels
            if tissue is None:
                stats['samples_without_tissue'] += 1
                continue

            sample_values = tpm_df[sample_id].values

            # Extract extreme genes
            extreme_genes = extract_extreme_genes(
                sample_values, gene_ids, q_lower, q_upper
            )

            # Skip empty samples
            if len(extreme_genes) == 0:
                stats['samples_without_tissue'] += 1
                continue

            # Count UP and DOWN
            n_up = sum(1 for g in extreme_genes if g.endswith('_UP'))
            n_down = sum(1 for g in extreme_genes if g.endswith('_DOWN'))

            stats['tokens_per_sample'].append(len(extreme_genes))
            stats['up_per_sample'].append(n_up)
            stats['down_per_sample'].append(n_down)
            stats['tissue_labels'].append(tissue)
            stats['total_samples'] += 1
            stats['samples_with_tissue'] += 1

            # Write sentence (space-separated tokens)
            f_sent.write(' '.join(extreme_genes) + '\n')

            # Write sample ID
            f_ids.write(sample_id + '\n')

    # Compute summary statistics
    if stats['tokens_per_sample']:
        stats['avg_tokens'] = float(np.mean(stats['tokens_per_sample']))
        stats['std_tokens'] = float(np.std(stats['tokens_per_sample']))
        stats['min_tokens'] = int(np.min(stats['tokens_per_sample']))
        stats['max_tokens'] = int(np.max(stats['tokens_per_sample']))
        stats['avg_up'] = float(np.mean(stats['up_per_sample']))
        stats['avg_down'] = float(np.mean(stats['down_per_sample']))

    return stats


def build_vocabulary(sentences_file: Path, output_file: Path) -> dict:
    """
    Build vocabulary from EES sentences.

    Args:
        sentences_file: Path to sentence file
        output_file: Path to output vocabulary file

    Returns:
        Vocabulary statistics
    """
    print("Building vocabulary...")

    token_counts = {}

    with open(sentences_file, 'r') as f:
        for line in tqdm(f, desc="Counting tokens"):
            tokens = line.strip().split()
            for token in tokens:
                token_counts[token] = token_counts.get(token, 0) + 1

    # Sort by frequency (most common first)
    sorted_tokens = sorted(token_counts.items(), key=lambda x: -x[1])

    # Write vocabulary with special tokens first
    special_tokens = ['[PAD]', '[MASK]', '[UNK]', '[CLS]', '[SEP]']

    with open(output_file, 'w') as f:
        for token in special_tokens:
            f.write(f"{token}\n")
        for token, count in sorted_tokens:
            f.write(f"{token}\n")

    stats = {
        'vocab_size': len(sorted_tokens) + len(special_tokens),
        'unique_tokens': len(sorted_tokens),
        'total_occurrences': sum(token_counts.values()),
        'special_tokens': len(special_tokens)
    }

    # Count UP vs DOWN tokens
    up_tokens = sum(1 for t in token_counts if t.endswith('_UP'))
    down_tokens = sum(1 for t in token_counts if t.endswith('_DOWN'))
    stats['up_tokens'] = up_tokens
    stats['down_tokens'] = down_tokens

    return stats


def main():
    parser = argparse.ArgumentParser(description='Prepare EES data with tissue labels')
    parser.add_argument('--tpm_file', type=str, required=True,
                       help='Path to TPM values CSV file')
    parser.add_argument('--tissue_file', type=str, required=True,
                       help='Path to tissue labels CSV file')
    parser.add_argument('--output_dir', type=str, default='.',
                       help='Output directory')
    parser.add_argument('--lower_percentile', type=float, default=5.0,
                       help='Lower percentile threshold (default: 5)')
    parser.add_argument('--upper_percentile', type=float, default=95.0,
                       help='Upper percentile threshold (default: 95)')
    parser.add_argument('--sentences_file', type=str, default='ees_sentences.txt',
                       help='Output sentences filename')
    parser.add_argument('--sample_ids_file', type=str, default='ees_sample_ids.txt',
                       help='Output sample IDs filename')
    parser.add_argument('--vocab_file', type=str, default='ees_vocab.txt',
                       help='Output vocabulary filename')
    parser.add_argument('--tissue_vocab_file', type=str, default='tissue_vocab.txt',
                       help='Output tissue vocabulary filename')
    parser.add_argument('--min_tpm', type=float, default=1.0,
                       help='Minimum mean TPM to include gene (default: 1.0)')

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load TPM data
    print(f"Loading TPM data from {args.tpm_file}...")
    tpm_df = pd.read_csv(args.tpm_file, index_col=0)
    print(f"  Loaded {tpm_df.shape[0]} genes x {tpm_df.shape[1]} samples")

    # Load tissue labels
    tissue_map = load_tissue_labels(args.tissue_file)

    # Filter low-expression genes
    if args.min_tpm > 0:
        mean_tpm = tpm_df.mean(axis=1)
        keep_genes = mean_tpm >= args.min_tpm
        tpm_df = tpm_df[keep_genes]
        print(f"  After filtering (mean TPM >= {args.min_tpm}): {tpm_df.shape[0]} genes")

    # Compute percentiles
    percentiles_df = compute_gene_percentiles(
        tpm_df,
        args.lower_percentile,
        args.upper_percentile
    )

    # Save percentiles for reference
    percentiles_file = output_dir / 'gene_percentiles.csv'
    percentiles_df.to_csv(percentiles_file, index=False)
    print(f"  Saved percentiles to {percentiles_file}")

    # Create EES sentences with sample IDs
    sentences_file = output_dir / args.sentences_file
    sample_ids_file = output_dir / args.sample_ids_file
    sentence_stats = create_ees_sentences_with_tissue(
        tpm_df, percentiles_df, tissue_map,
        sentences_file, sample_ids_file
    )

    print(f"\nSentence Statistics:")
    print(f"  Total samples with tissue: {sentence_stats['samples_with_tissue']}")
    print(f"  Samples without tissue: {sentence_stats['samples_without_tissue']}")
    if sentence_stats['tokens_per_sample']:
        print(f"  Tokens per sample: {sentence_stats['avg_tokens']:.1f} +/- {sentence_stats['std_tokens']:.1f}")
        print(f"  Range: {sentence_stats['min_tokens']} - {sentence_stats['max_tokens']}")
        print(f"  Avg UP genes: {sentence_stats['avg_up']:.1f}")
        print(f"  Avg DOWN genes: {sentence_stats['avg_down']:.1f}")

    # Create tissue vocabulary
    tissue_vocab_file = output_dir / args.tissue_vocab_file
    tissue2id = create_tissue_vocabulary(sentence_stats['tissue_labels'], tissue_vocab_file)

    # Build token vocabulary
    vocab_file = output_dir / args.vocab_file
    vocab_stats = build_vocabulary(sentences_file, vocab_file)
    print(f"\nVocabulary Statistics:")
    print(f"  Vocabulary size: {vocab_stats['vocab_size']}")
    print(f"  Unique gene tokens: {vocab_stats['unique_tokens']}")
    print(f"  UP tokens: {vocab_stats['up_tokens']}")
    print(f"  DOWN tokens: {vocab_stats['down_tokens']}")

    # Save all statistics
    def convert_to_native(obj):
        if isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    # Remove large lists from stats before saving
    sentence_stats_clean = {k: v for k, v in sentence_stats.items()
                           if not isinstance(v, list)}

    all_stats = convert_to_native({
        'args': vars(args),
        'sentence_stats': sentence_stats_clean,
        'vocab_stats': vocab_stats,
        'tissue_stats': {
            'num_tissues': len(tissue2id),
            'tissue_vocab': tissue2id
        }
    })

    stats_file = output_dir / 'ees_tissue_data_stats.json'
    with open(stats_file, 'w') as f:
        json.dump(all_stats, f, indent=2)
    print(f"\nSaved statistics to {stats_file}")

    print(f"\n[OK] EES data with tissue labels prepared!")
    print(f"  Sentences: {sentences_file}")
    print(f"  Sample IDs: {sample_ids_file}")
    print(f"  Token Vocabulary: {vocab_file}")
    print(f"  Tissue Vocabulary: {tissue_vocab_file}")
    print(f"  Percentiles: {percentiles_file}")


if __name__ == '__main__':
    main()
