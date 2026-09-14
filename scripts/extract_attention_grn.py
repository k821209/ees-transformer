#!/usr/bin/env python3
"""
Extract tissue-specific Gene Regulatory Networks (GRNs) from attention weights.

Approach:
1. For each tissue, collect samples of that tissue
2. Run through model, extract attention weights (gene → gene)
3. Aggregate attention across samples
4. Build adjacency matrix representing potential regulatory relationships
"""

import torch
import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path
import json
import sys
import argparse
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.ees_transformer_v2 import EESTransformerV2, EESV2Config
from src.data.ees_dataset_tissue import EESTokenizerWithTissue


def load_model_and_tokenizer(model_dir: str, device: str = 'cpu'):
    """Load trained model and tokenizer."""
    model_dir = Path(model_dir)

    # Load tokenizer
    tokenizer = EESTokenizerWithTissue(
        vocab_file="data/ees_vocab_bulk.txt",
        tissue_vocab_file='data/tissue_vocab.txt'
    )

    # Load config
    with open(model_dir / 'config.json', 'r') as f:
        config_dict = json.load(f)
    config = EESV2Config(**config_dict)

    # Load model
    checkpoint = torch.load(model_dir / 'best_tissue_model.pt', map_location=device)
    model = EESTransformerV2(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    return model, tokenizer, config


def load_data():
    """Load sentences, sample IDs, and tissue labels."""
    with open('data/ees_sentences.txt', 'r') as f:
        sentences = [line.strip() for line in f.readlines()]

    with open('data/ees_sample_ids.txt', 'r') as f:
        sample_ids = [line.strip() for line in f.readlines()]

    tissue_map = {}
    with open('data/arabi_tissues.csv', 'r') as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                tissue_map[parts[0]] = parts[1]

    return sentences, sample_ids, tissue_map


def extract_attention_for_sample(model, tokenizer, tokens, device, branch='tissue', max_tokens=500):
    """Extract attention matrix for a single sample."""
    # Limit tokens to prevent OOM
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]

    # Encode tokens
    token_ids = tokenizer.encode(tokens)
    input_ids = torch.tensor([token_ids], device=device)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        attn = model.get_attention_matrix(
            input_ids=input_ids,
            attention_mask=attention_mask,
            branch=branch,
            layer_idx=-1,  # last layer
            head_reduction='mean'
        )

    # Shape: (1, seq_len, seq_len) -> (seq_len, seq_len)
    attn = attn[0].cpu().numpy()

    # Clear GPU cache
    if device != 'cpu':
        torch.cuda.empty_cache()

    return attn, tokens


def aggregate_gene_attention(attention_matrix, tokens, existing_stats=None, top_k=50):
    """
    Convert position-based attention to gene-based attention.
    Uses running statistics to save memory.
    Only keeps top_k attention values per gene (as source).
    """
    if existing_stats is None:
        existing_stats = {}  # {(gene_from, gene_to): {'sum': x, 'count': n}}

    n = len(tokens)

    # Get top-k attention targets for each source gene
    for i in range(n):
        gene_from = tokens[i]

        # Get attention values for this source
        attn_values = attention_matrix[i, :]

        # Get top-k indices (excluding self)
        top_indices = np.argsort(attn_values)[::-1][:top_k + 1]

        for j in top_indices:
            if i == j:
                continue

            gene_to = tokens[j]
            pair = (gene_from, gene_to)
            attn_val = float(attn_values[j])

            if pair not in existing_stats:
                existing_stats[pair] = {'sum': 0.0, 'count': 0}

            existing_stats[pair]['sum'] += attn_val
            existing_stats[pair]['count'] += 1

    return existing_stats


def extract_grn_for_tissue(model, tokenizer, sentences, sample_ids, tissue_map,
                           target_tissue, device, max_samples=100, branch='tissue',
                           max_tokens=500, top_k_per_gene=50):
    """
    Extract GRN for a specific tissue by aggregating attention across samples.
    Memory-efficient version using running statistics.
    """
    # Find samples for this tissue
    tissue_indices = [i for i, sid in enumerate(sample_ids)
                      if tissue_map.get(sid) == target_tissue]

    if len(tissue_indices) == 0:
        print(f"  No samples found for tissue: {target_tissue}")
        return None

    # Limit number of samples
    if len(tissue_indices) > max_samples:
        np.random.seed(42)
        tissue_indices = np.random.choice(tissue_indices, max_samples, replace=False)

    print(f"  Processing {len(tissue_indices)} samples for {target_tissue}...")

    # Running statistics for gene pairs
    gene_pair_stats = {}
    gene_occurrence = defaultdict(int)

    for idx in tqdm(tissue_indices, desc=f"  {target_tissue}"):
        tokens = sentences[idx].split()

        if len(tokens) < 5:  # skip very short samples
            continue

        # Track gene occurrences (before truncation)
        for token in tokens[:max_tokens]:
            gene_occurrence[token] += 1

        try:
            attn, tokens_used = extract_attention_for_sample(
                model, tokenizer, tokens, device, branch, max_tokens
            )

            gene_pair_stats = aggregate_gene_attention(
                attn, tokens_used, gene_pair_stats, top_k_per_gene
            )
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"    OOM on sample {idx}, skipping...")
                if device != 'cpu':
                    torch.cuda.empty_cache()
                continue
            raise

    # Convert running stats to DataFrame
    grn_edges = []
    for (gene_from, gene_to), stats in gene_pair_stats.items():
        mean_attn = stats['sum'] / stats['count'] if stats['count'] > 0 else 0
        grn_edges.append({
            'source': gene_from,
            'target': gene_to,
            'attention': mean_attn,
            'count': stats['count'],
            'source_freq': gene_occurrence[gene_from],
            'target_freq': gene_occurrence[gene_to]
        })

    df = pd.DataFrame(grn_edges)

    if len(df) > 0:
        df = df.sort_values('attention', ascending=False)

    return df, gene_occurrence


def main():
    parser = argparse.ArgumentParser(description='Extract tissue-specific GRNs from attention')
    parser.add_argument('--model_dir', type=str,
                        default='output/ees_v2_run_20260122_180210',
                        help='Path to trained model directory')
    parser.add_argument('--output_dir', type=str, default='analysis/grn',
                        help='Output directory for GRN files')
    parser.add_argument('--tissues', type=str, nargs='+',
                        default=['leaf', 'root', 'seed', 'flower', 'pollen'],
                        help='Tissues to analyze')
    parser.add_argument('--max_samples', type=int, default=100,
                        help='Max samples per tissue')
    parser.add_argument('--branch', type=str, default='tissue',
                        choices=['shared', 'tissue', 'mlm'],
                        help='Which attention branch to use')
    parser.add_argument('--top_edges', type=int, default=1000,
                        help='Number of top edges to save')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device (cpu or cuda)')
    args = parser.parse_args()

    # Setup
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'

    print("Loading model and data...")
    model, tokenizer, config = load_model_and_tokenizer(args.model_dir, device)
    sentences, sample_ids, tissue_map = load_data()

    print(f"\nExtracting GRNs from {args.branch} branch attention")
    print(f"Tissues: {args.tissues}")
    print(f"Max samples per tissue: {args.max_samples}")
    print(f"Output directory: {output_dir}")

    # Process each tissue
    all_grns = {}
    for tissue in args.tissues:
        print(f"\n{'='*60}")
        print(f"Processing tissue: {tissue}")
        print(f"{'='*60}")

        result = extract_grn_for_tissue(
            model, tokenizer, sentences, sample_ids, tissue_map,
            tissue, device, args.max_samples, args.branch,
            max_tokens=500, top_k_per_gene=50
        )

        if result is None:
            continue

        grn_df, gene_occurrence = result
        all_grns[tissue] = grn_df

        # Save full GRN
        grn_file = output_dir / f'grn_{tissue}_full.csv'
        grn_df.to_csv(grn_file, index=False)

        # Save top edges
        top_df = grn_df.head(args.top_edges)
        top_file = output_dir / f'grn_{tissue}_top{args.top_edges}.csv'
        top_df.to_csv(top_file, index=False)

        # Print summary
        print(f"\n  Summary for {tissue}:")
        print(f"    Total gene pairs: {len(grn_df):,}")
        print(f"    Unique genes: {len(gene_occurrence):,}")
        print(f"    Top 10 edges by attention:")

        if len(top_df) > 0:
            for _, row in top_df.head(10).iterrows():
                print(f"      {row['source']:25} → {row['target']:25} "
                      f"(attn={row['attention']:.4f}, n={row['count']})")

    # Compare GRNs across tissues
    print(f"\n{'='*60}")
    print("Cross-tissue comparison")
    print(f"{'='*60}")

    if len(all_grns) >= 2:
        tissues = list(all_grns.keys())

        # Find tissue-specific edges (high in one, low in others)
        tissue_specific = {}

        for tissue in tissues:
            grn = all_grns[tissue]
            top_pairs = set(zip(grn.head(500)['source'], grn.head(500)['target']))

            # Check how many are unique to this tissue
            unique_pairs = top_pairs.copy()
            for other_tissue in tissues:
                if other_tissue != tissue:
                    other_grn = all_grns[other_tissue]
                    other_top = set(zip(other_grn.head(500)['source'],
                                       other_grn.head(500)['target']))
                    unique_pairs -= other_top

            tissue_specific[tissue] = len(unique_pairs)
            print(f"  {tissue}: {len(unique_pairs)} unique edges in top 500")

        # Save comparison summary
        summary = {
            'tissues_analyzed': tissues,
            'tissue_specific_edges': tissue_specific,
            'branch': args.branch,
            'max_samples': args.max_samples
        }

        with open(output_dir / 'grn_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

    print(f"\n✓ GRN extraction complete!")
    print(f"  Results saved to: {output_dir}")


if __name__ == '__main__':
    main()
