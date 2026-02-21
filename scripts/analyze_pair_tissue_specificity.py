#!/usr/bin/env python3
"""
Analyze tissue specificity of gene pairs vs individual genes.

For each tissue's GRN edges (from grn_*_full.csv), computes:
- Co-occurrence tissue specificity: how tissue-specific are gene PAIRS?
- Single-gene occurrence rate: how tissue-specific are individual genes?

Key finding: gene pairs are dramatically more tissue-specific than individual genes,
supporting the insight that tissue identity is encoded in combinatorial gene
expression patterns.

Outputs (to results/):
- pair_tissue_specificity.csv: per-edge specificity data
- pair_vs_single_specificity_summary.csv: per-tissue summary stats
"""

import os
import sys
import numpy as np
import pandas as pd
from collections import defaultdict

# Paths
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
GRN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'analysis', 'grn_allsamples')
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

TISSUES_WITH_GRN = ['leaf', 'root', 'pollen']
MAX_EDGES_PER_TISSUE = 5000  # Limit for computational tractability


def load_ees_data():
    """Load EES sentences, sample IDs, and tissue labels.

    Returns:
        sample_tokens: list of sets, one per sample (set of gene tokens)
        sample_tissues: list of tissue labels, one per sample
        tissue_sample_indices: dict mapping tissue -> list of sample indices
    """
    print("Loading EES sentences...")
    sentences_file = os.path.join(DATA_DIR, 'ees_sentences.txt')
    sample_ids_file = os.path.join(DATA_DIR, 'ees_sample_ids.txt')
    tissue_file = os.path.join(DATA_DIR, 'arabi_tissues.csv')

    # Load sample IDs
    with open(sample_ids_file) as f:
        sample_ids = [line.strip() for line in f]
    print(f"  {len(sample_ids)} sample IDs loaded")

    # Load tissue labels
    tissue_df = pd.read_csv(tissue_file)
    tissue_map = dict(zip(tissue_df['Run'], tissue_df['tissue']))

    # Load sentences and build token sets + tissue labels
    sample_tokens = []
    sample_tissues = []
    with open(sentences_file) as f:
        for i, line in enumerate(f):
            tokens = set(line.strip().split())
            sample_tokens.append(tokens)
            sid = sample_ids[i]
            sample_tissues.append(tissue_map.get(sid, 'unknown'))

    print(f"  {len(sample_tokens)} samples loaded")

    # Build tissue -> sample indices mapping
    tissue_sample_indices = defaultdict(list)
    for i, tissue in enumerate(sample_tissues):
        tissue_sample_indices[tissue].append(i)

    print(f"  {len(tissue_sample_indices)} unique tissues")
    return sample_tokens, sample_tissues, tissue_sample_indices


def build_inverted_index(sample_tokens):
    """Build token -> set of sample indices mapping for fast co-occurrence lookup."""
    print("Building inverted index...")
    index = defaultdict(set)
    for i, tokens in enumerate(sample_tokens):
        for token in tokens:
            index[token].add(i)
    print(f"  {len(index)} unique tokens indexed")
    return index


def compute_pair_specificity(grn_tissue, grn_df, inverted_index, sample_tissues,
                              tissue_sample_indices, max_edges=MAX_EDGES_PER_TISSUE):
    """Compute tissue specificity for gene pairs from a tissue's GRN.

    For each edge (gene_A, gene_B) with count >= 10 and attention >= median:
    - Find all samples where both genes co-occur
    - Calculate: target_rate = co-occurrences_in_target / total_co-occurrences
    - Also compute single-gene occurrence rates for comparison

    Returns DataFrame with per-edge specificity data.
    """
    print(f"\n  Computing pair specificity for {grn_tissue}...")

    # Filter to reliable edges (count >= 10), then attention >= median
    reliable = grn_df[grn_df['count'] >= 10].copy()
    attn_median = reliable['attention'].median()
    reliable = reliable[reliable['attention'] >= attn_median].copy()
    print(f"    After count>=10 and attention>=median ({attn_median:.4f}): {len(reliable):,} edges")
    reliable = reliable.sort_values(['attention', 'count'], ascending=[False, False])

    if len(reliable) > max_edges:
        print(f"    Limiting from {len(reliable):,} to {max_edges:,} top edges")
        reliable = reliable.head(max_edges)

    print(f"    Processing {len(reliable):,} edges...")

    results = []
    for idx, (_, row) in enumerate(reliable.iterrows()):
        if idx % 1000 == 0 and idx > 0:
            print(f"    ... processed {idx:,}/{len(reliable):,} edges")

        source = row['source']
        target = row['target']

        # Find co-occurring samples via inverted index
        source_samples = inverted_index.get(source, set())
        target_samples = inverted_index.get(target, set())
        cooccur_samples = source_samples & target_samples

        if len(cooccur_samples) == 0:
            continue

        # Count co-occurrences by tissue
        tissue_counts = defaultdict(int)
        for si in cooccur_samples:
            tissue_counts[sample_tissues[si]] += 1

        total_cooccur = len(cooccur_samples)
        target_cooccur = tissue_counts.get(grn_tissue, 0)
        target_rate = target_cooccur / total_cooccur if total_cooccur > 0 else 0

        # Find top tissue for this pair
        top_tissue = max(tissue_counts, key=tissue_counts.get)
        top_tissue_count = tissue_counts[top_tissue]
        is_target_top = (top_tissue == grn_tissue)

        # Single-gene occurrence rates for comparison
        source_total = len(source_samples)
        source_in_target = len(source_samples & set(tissue_sample_indices.get(grn_tissue, [])))
        source_rate = source_in_target / source_total if source_total > 0 else 0

        target_gene_total = len(target_samples)
        target_gene_in_target = len(target_samples & set(tissue_sample_indices.get(grn_tissue, [])))
        target_gene_rate = target_gene_in_target / target_gene_total if target_gene_total > 0 else 0

        # Number of distinct tissues this pair appears in
        n_tissues_pair = len(tissue_counts)

        results.append({
            'grn_tissue': grn_tissue,
            'source': source,
            'target': target,
            'attention': row['attention'],
            'grn_count': row['count'],
            'cooccur_total': total_cooccur,
            'cooccur_in_target': target_cooccur,
            'pair_target_rate': round(target_rate, 4),
            'pair_n_tissues': n_tissues_pair,
            'top_tissue': top_tissue,
            'top_tissue_count': top_tissue_count,
            'is_target_top': is_target_top,
            'source_total_samples': source_total,
            'source_in_target': source_in_target,
            'source_target_rate': round(source_rate, 4),
            'target_total_samples': target_gene_total,
            'target_in_target': target_gene_in_target,
            'target_target_rate': round(target_gene_rate, 4),
        })

    df = pd.DataFrame(results)
    if len(df) > 0:
        n_target_top = df['is_target_top'].sum()
        pct_target_top = n_target_top / len(df) * 100
        mean_pair_rate = df['pair_target_rate'].mean()
        mean_source_rate = df['source_target_rate'].mean()
        mean_target_rate = df['target_target_rate'].mean()
        print(f"    {grn_tissue}: {len(df):,} edges analyzed")
        print(f"    Pair target rate (mean): {mean_pair_rate:.3f}")
        print(f"    Single gene rate (mean source): {mean_source_rate:.3f}")
        print(f"    Single gene rate (mean target): {mean_target_rate:.3f}")
        print(f"    Edges where {grn_tissue} is top tissue: {n_target_top:,}/{len(df):,} ({pct_target_top:.1f}%)")

    return df


def compute_summary(pair_df):
    """Compute per-tissue summary statistics comparing pair vs single specificity."""
    summary_rows = []
    for tissue, group in pair_df.groupby('grn_tissue'):
        n_edges = len(group)
        n_target_top = group['is_target_top'].sum()
        pct_target_top = n_target_top / n_edges * 100 if n_edges > 0 else 0

        # Pair specificity
        mean_pair_rate = group['pair_target_rate'].mean()
        median_pair_rate = group['pair_target_rate'].median()

        # Single-gene specificity (average of source and target)
        mean_single_rate = (group['source_target_rate'].mean() +
                            group['target_target_rate'].mean()) / 2
        median_single_rate = (group['source_target_rate'].median() +
                              group['target_target_rate'].median()) / 2

        # Enrichment: pair rate / single rate
        enrichment = mean_pair_rate / mean_single_rate if mean_single_rate > 0 else float('inf')

        # High-specificity pairs (>80% in target tissue)
        n_high_spec = (group['pair_target_rate'] > 0.80).sum()
        pct_high_spec = n_high_spec / n_edges * 100 if n_edges > 0 else 0

        # Top examples
        top_pair = group.sort_values('pair_target_rate', ascending=False).iloc[0]

        summary_rows.append({
            'tissue': tissue,
            'n_edges_analyzed': n_edges,
            'pct_target_is_top_tissue': round(pct_target_top, 1),
            'mean_pair_target_rate': round(mean_pair_rate, 4),
            'median_pair_target_rate': round(median_pair_rate, 4),
            'mean_single_target_rate': round(mean_single_rate, 4),
            'median_single_target_rate': round(median_single_rate, 4),
            'pair_vs_single_enrichment': round(enrichment, 2),
            'n_high_specificity_pairs': n_high_spec,
            'pct_high_specificity': round(pct_high_spec, 1),
            'top_pair_source': top_pair['source'],
            'top_pair_target': top_pair['target'],
            'top_pair_rate': top_pair['pair_target_rate'],
        })

    return pd.DataFrame(summary_rows)


def compute_random_pair_specificity(grn_tissue, grn_df, inverted_index,
                                     sample_tissues, tissue_sample_indices,
                                     n_random=5000, seed=42):
    """Compute tissue specificity for RANDOM gene pairs as null model.

    Randomly pairs genes drawn from the same pool of genes that appear in
    the tissue's GRN, using the same number of pairs as the GRN analysis.
    This controls for the trivial effect of requiring co-occurrence.

    Returns DataFrame with per-pair specificity data (same schema as GRN pairs).
    """
    print(f"\n  Computing random pair null model for {grn_tissue}...")
    rng = np.random.RandomState(seed)

    # Get the pool of genes from reliable GRN edges
    reliable = grn_df[grn_df['count'] >= 10].copy()
    all_genes = list(set(reliable['source'].unique()) | set(reliable['target'].unique()))
    # Filter to genes present in the inverted index (actually observed in data)
    all_genes = [g for g in all_genes if g in inverted_index and len(inverted_index[g]) > 0]
    print(f"    Gene pool: {len(all_genes):,} genes")

    results = []
    attempts = 0
    max_attempts = n_random * 10

    while len(results) < n_random and attempts < max_attempts:
        attempts += 1
        # Pick two random genes
        idx = rng.choice(len(all_genes), 2, replace=False)
        source = all_genes[idx[0]]
        target = all_genes[idx[1]]

        # Co-occurring samples
        source_samples = inverted_index.get(source, set())
        target_samples = inverted_index.get(target, set())
        cooccur_samples = source_samples & target_samples

        if len(cooccur_samples) == 0:
            continue

        # Count co-occurrences by tissue
        tissue_counts = defaultdict(int)
        for si in cooccur_samples:
            tissue_counts[sample_tissues[si]] += 1

        total_cooccur = len(cooccur_samples)
        target_cooccur = tissue_counts.get(grn_tissue, 0)
        target_rate = target_cooccur / total_cooccur if total_cooccur > 0 else 0

        results.append({
            'grn_tissue': grn_tissue,
            'source': source,
            'target': target,
            'pair_target_rate': round(target_rate, 4),
            'cooccur_total': total_cooccur,
            'cooccur_in_target': target_cooccur,
            'pair_type': 'random',
        })

    print(f"    Generated {len(results):,} random pairs "
          f"(from {attempts:,} attempts)")
    df = pd.DataFrame(results)
    if len(df) > 0:
        print(f"    Random pair target rate (mean): {df['pair_target_rate'].mean():.3f}")
    return df


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("Pair vs Single Gene Tissue Specificity Analysis")
    print("=" * 60)

    # Step 1: Load data
    sample_tokens, sample_tissues, tissue_sample_indices = load_ees_data()

    # Step 2: Build inverted index
    inverted_index = build_inverted_index(sample_tokens)

    # Step 3: Process each tissue's GRN
    all_pair_dfs = []
    all_random_dfs = []
    for tissue in TISSUES_WITH_GRN:
        grn_path = os.path.join(GRN_DIR, f'grn_{tissue}_full.csv')
        if not os.path.exists(grn_path):
            print(f"\nWARNING: {grn_path} not found, skipping {tissue}")
            continue

        print(f"\nLoading {tissue} GRN...")
        grn_df = pd.read_csv(grn_path)
        print(f"  {len(grn_df):,} total edges, "
              f"{(grn_df['count'] >= 10).sum():,} reliable (count >= 10)")

        pair_df = compute_pair_specificity(
            tissue, grn_df, inverted_index, sample_tissues,
            tissue_sample_indices
        )
        if len(pair_df) > 0:
            all_pair_dfs.append(pair_df)

        # Random pair null model
        random_df = compute_random_pair_specificity(
            tissue, grn_df, inverted_index, sample_tissues,
            tissue_sample_indices, n_random=MAX_EDGES_PER_TISSUE
        )
        if len(random_df) > 0:
            all_random_dfs.append(random_df)

    if not all_pair_dfs:
        print("\nERROR: No pair data computed. Check GRN files.")
        sys.exit(1)

    # Step 4: Combine and save
    combined_df = pd.concat(all_pair_dfs, ignore_index=True)

    out_path = os.path.join(RESULTS_DIR, 'pair_tissue_specificity.csv')
    combined_df.to_csv(out_path, index=False)
    print(f"\nSaved {len(combined_df):,} GRN edges to {out_path}")

    # Save random pairs
    if all_random_dfs:
        random_combined = pd.concat(all_random_dfs, ignore_index=True)
        random_path = os.path.join(RESULTS_DIR, 'random_pair_tissue_specificity.csv')
        random_combined.to_csv(random_path, index=False)
        print(f"Saved {len(random_combined):,} random pairs to {random_path}")

    # Step 5: Summary
    summary_df = compute_summary(combined_df)
    summary_path = os.path.join(RESULTS_DIR, 'pair_vs_single_specificity_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary to {summary_path}")

    # Print summary
    print(f"\n{'=' * 60}")
    print("SUMMARY: Pair vs Single Gene Tissue Specificity")
    print(f"{'=' * 60}")
    for _, row in summary_df.iterrows():
        tissue = row['tissue']
        print(f"\n{tissue.upper()}:")
        print(f"  Edges analyzed: {row['n_edges_analyzed']:,}")
        print(f"  % where target tissue is #1: {row['pct_target_is_top_tissue']:.1f}%")
        print(f"  Mean pair target rate:   {row['mean_pair_target_rate']:.3f}")
        print(f"  Mean single target rate: {row['mean_single_target_rate']:.3f}")
        print(f"  Pair/single enrichment:  {row['pair_vs_single_enrichment']:.1f}x")
        print(f"  High-specificity pairs (>80%): {row['n_high_specificity_pairs']:,} "
              f"({row['pct_high_specificity']:.1f}%)")

        # Random pair comparison
        if all_random_dfs:
            random_tissue = random_combined[random_combined['grn_tissue'] == tissue]
            if len(random_tissue) > 0:
                random_mean = random_tissue['pair_target_rate'].mean()
                grn_mean = row['mean_pair_target_rate']
                grn_vs_random = grn_mean / random_mean if random_mean > 0 else float('inf')
                print(f"  Mean random pair rate:   {random_mean:.3f}")
                print(f"  GRN/random enrichment:   {grn_vs_random:.1f}x")

    print(f"\n{'=' * 60}")
    print("Done!")


if __name__ == '__main__':
    main()
