#!/usr/bin/env python3
"""
Prepare Extreme Expression Set (EES) data for training.

This script:
1. Computes per-gene percentiles (5th, 95th) across all samples
2. Extracts extreme genes (highly UP or highly DOWN) for each sample
3. Creates sentence files with extreme genes only
4. Builds vocabulary from extreme gene tokens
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


def create_ees_sentences(tpm_df: pd.DataFrame,
                        percentiles_df: pd.DataFrame,
                        output_file: Path) -> dict:
    """
    Create EES sentence file from TPM data.

    Args:
        tpm_df: DataFrame with genes as rows, samples as columns
        percentiles_df: DataFrame with per-gene percentile thresholds
        output_file: Path to output sentence file

    Returns:
        Statistics dictionary
    """
    gene_ids = tpm_df.index.values
    q_lower = percentiles_df['q_lower'].values
    q_upper = percentiles_df['q_upper'].values

    stats = {
        'total_samples': len(tpm_df.columns),
        'total_genes': len(gene_ids),
        'tokens_per_sample': [],
        'up_per_sample': [],
        'down_per_sample': []
    }

    print(f"Extracting extreme genes for {stats['total_samples']} samples...")

    with open(output_file, 'w') as f:
        for sample_id in tqdm(tpm_df.columns, desc="Processing samples"):
            sample_values = tpm_df[sample_id].values

            # Extract extreme genes
            extreme_genes = extract_extreme_genes(
                sample_values, gene_ids, q_lower, q_upper
            )

            # Count UP and DOWN
            n_up = sum(1 for g in extreme_genes if g.endswith('_UP'))
            n_down = sum(1 for g in extreme_genes if g.endswith('_DOWN'))

            stats['tokens_per_sample'].append(len(extreme_genes))
            stats['up_per_sample'].append(n_up)
            stats['down_per_sample'].append(n_down)

            # Write sentence (space-separated tokens)
            # Note: We don't shuffle here - shuffling happens during training
            f.write(' '.join(extreme_genes) + '\n')

    # Compute summary statistics
    stats['avg_tokens'] = np.mean(stats['tokens_per_sample'])
    stats['std_tokens'] = np.std(stats['tokens_per_sample'])
    stats['min_tokens'] = np.min(stats['tokens_per_sample'])
    stats['max_tokens'] = np.max(stats['tokens_per_sample'])
    stats['avg_up'] = np.mean(stats['up_per_sample'])
    stats['avg_down'] = np.mean(stats['down_per_sample'])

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
    parser = argparse.ArgumentParser(description='Prepare EES data for training')
    parser.add_argument('--tpm_file', type=str, required=True,
                       help='Path to TPM values CSV file')
    parser.add_argument('--output_dir', type=str, default='.',
                       help='Output directory')
    parser.add_argument('--lower_percentile', type=float, default=5.0,
                       help='Lower percentile threshold (default: 5)')
    parser.add_argument('--upper_percentile', type=float, default=95.0,
                       help='Upper percentile threshold (default: 95)')
    parser.add_argument('--sentences_file', type=str, default='ees_sentences.txt',
                       help='Output sentences filename')
    parser.add_argument('--vocab_file', type=str, default='ees_vocab.txt',
                       help='Output vocabulary filename')
    parser.add_argument('--min_tpm', type=float, default=1.0,
                       help='Minimum mean TPM to include gene (default: 1.0)')

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load TPM data
    print(f"Loading TPM data from {args.tpm_file}...")
    tpm_df = pd.read_csv(args.tpm_file, index_col=0)
    print(f"  Loaded {tpm_df.shape[0]} genes × {tpm_df.shape[1]} samples")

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

    # Create EES sentences
    sentences_file = output_dir / args.sentences_file
    sentence_stats = create_ees_sentences(tpm_df, percentiles_df, sentences_file)
    print(f"\nSentence Statistics:")
    print(f"  Total samples: {sentence_stats['total_samples']}")
    print(f"  Tokens per sample: {sentence_stats['avg_tokens']:.1f} ± {sentence_stats['std_tokens']:.1f}")
    print(f"  Range: {sentence_stats['min_tokens']} - {sentence_stats['max_tokens']}")
    print(f"  Avg UP genes: {sentence_stats['avg_up']:.1f}")
    print(f"  Avg DOWN genes: {sentence_stats['avg_down']:.1f}")

    # Build vocabulary
    vocab_file = output_dir / args.vocab_file
    vocab_stats = build_vocabulary(sentences_file, vocab_file)
    print(f"\nVocabulary Statistics:")
    print(f"  Vocabulary size: {vocab_stats['vocab_size']}")
    print(f"  Unique gene tokens: {vocab_stats['unique_tokens']}")
    print(f"  UP tokens: {vocab_stats['up_tokens']}")
    print(f"  DOWN tokens: {vocab_stats['down_tokens']}")

    # Save all statistics (convert numpy types to native Python)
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

    all_stats = convert_to_native({
        'args': vars(args),
        'sentence_stats': {k: v for k, v in sentence_stats.items()
                          if not isinstance(v, list)},
        'vocab_stats': vocab_stats
    })

    stats_file = output_dir / 'ees_data_stats.json'
    with open(stats_file, 'w') as f:
        json.dump(all_stats, f, indent=2)
    print(f"\nSaved statistics to {stats_file}")

    print(f"\n✓ EES data preparation complete!")
    print(f"  Sentences: {sentences_file}")
    print(f"  Vocabulary: {vocab_file}")


if __name__ == '__main__':
    main()
