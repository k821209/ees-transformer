#!/usr/bin/env python3
"""
Extract Gene Regulation Network from Tissue-Conditioned EES Transformer Attention.

This script loads a trained tissue-conditioned model and extracts attention patterns
to infer tissue-specific gene regulation networks.

Key idea:
- When gene A attends to gene B, it suggests B's expression state influences
  the model's prediction of A's expression state
- This is tissue-specific because the model was trained with tissue conditioning
- High attention weights across many samples suggest robust regulatory relationships

Usage:
    python scripts/extract_grn_attention.py \
        --model_path output/ees_tissue_conditioned_run_xxx/best_model.pt \
        --sentences_file ees_sentences.txt \
        --sample_ids_file ees_sample_ids.txt \
        --tissue_file japonica_bulk_tissue.csv \
        --vocab_file ees_vocab.txt \
        --tissue_vocab_file tissue_vocab.txt \
        --output_dir ./grn_output \
        --tissue root \
        --top_k 1000
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.ees_transformer_tissue_conditioned import (
    create_ees_tissue_conditioned_model
)
from src.model.ees_transformer_v2 import (
    create_ees_v2_model
)
from src.data.ees_dataset_tissue import (
    EESTokenizerWithTissue,
    EESDatasetWithTissue
)


def load_model(model_path, device):
    """Load trained model (auto-detects V1 vs V2)."""
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint['config']

    model_type = config.get('model_type', 'v1')

    if model_type == 'v2_dual_path':
        model = create_ees_v2_model(
            vocab_size=config['vocab_size'],
            num_tissues=config['num_tissues'],
            model_size=config['model_size'],
            output_attentions=True
        )
    else:
        model = create_ees_tissue_conditioned_model(
            vocab_size=config['vocab_size'],
            num_tissues=config['num_tissues'],
            model_size=config['model_size'],
            output_attentions=True
        )

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model, config


def extract_attention_for_tissue(
    model,
    dataset,
    tokenizer,
    tissue_name: str,
    device: str,
    max_samples: int = 100,
    layer_idx: int = -1
):
    """
    Extract and aggregate attention patterns for a specific tissue.

    Args:
        model: Trained model
        dataset: EES dataset
        tokenizer: Tokenizer with tissue mapping
        tissue_name: Target tissue (e.g., 'root', 'leaf')
        device: Device
        max_samples: Maximum samples to process per tissue
        layer_idx: Which layer's attention to use (-1 = last)

    Returns:
        Dictionary mapping (source_gene, target_gene) -> list of attention weights
    """
    tissue_id = tokenizer.encode_tissue(tissue_name)
    if tissue_id < 0:
        raise ValueError(f"Unknown tissue: {tissue_name}")

    # Find samples with this tissue
    tissue_indices = [
        i for i, t in enumerate(dataset.tissue_labels) if t == tissue_id
    ]

    if len(tissue_indices) == 0:
        raise ValueError(f"No samples found for tissue: {tissue_name}")

    print(f"Found {len(tissue_indices)} samples for tissue '{tissue_name}'")

    # Limit samples
    if len(tissue_indices) > max_samples:
        tissue_indices = np.random.choice(tissue_indices, max_samples, replace=False)

    # Aggregate attention weights
    edge_weights = defaultdict(list)

    for idx in tqdm(tissue_indices, desc=f"Processing {tissue_name}"):
        # Get sample (without masking for GRN inference)
        tokens = dataset.sentences[idx]
        token_ids = tokenizer.encode(tokens)

        # Truncate if needed
        max_len = 2048
        if len(token_ids) > max_len:
            token_ids = token_ids[:max_len]

        seq_len = len(token_ids)

        # Prepare tensors
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        tissue_labels = torch.tensor([tissue_id], dtype=torch.long, device=device)

        # Get attention
        with torch.no_grad():
            attn = model.get_attention_matrix(
                input_ids=input_ids,
                attention_mask=attention_mask,
                tissue_labels=tissue_labels,
                layer_idx=layer_idx,
                head_reduction='mean'
            )

        attn = attn.squeeze(0).cpu().numpy()  # (seq, seq)

        # Extract gene-gene edges
        for i in range(seq_len):
            for j in range(seq_len):
                if i == j:
                    continue

                weight = attn[i, j]
                if weight < 0.001:  # Skip very low weights
                    continue

                # Get gene names
                source_token = token_ids[j]
                target_token = token_ids[i]

                source = tokenizer.id2token.get(source_token, '')
                target = tokenizer.id2token.get(target_token, '')

                # Strip state suffix for gene name
                if source.endswith('_UP') or source.endswith('_DOWN'):
                    source_gene = source.rsplit('_', 1)[0]
                    source_state = source.rsplit('_', 1)[1]
                else:
                    continue

                if target.endswith('_UP') or target.endswith('_DOWN'):
                    target_gene = target.rsplit('_', 1)[0]
                    target_state = target.rsplit('_', 1)[1]
                else:
                    continue

                # Store with state information
                key = (source_gene, source_state, target_gene, target_state)
                edge_weights[key].append(weight)

    return edge_weights


def aggregate_edges(edge_weights, min_occurrences: int = 5):
    """
    Aggregate edge weights across samples.

    Args:
        edge_weights: Dictionary from extract_attention_for_tissue
        min_occurrences: Minimum times edge must appear

    Returns:
        List of (source, target, mean_weight, count, std) tuples
    """
    edges = []

    for (source_gene, source_state, target_gene, target_state), weights in edge_weights.items():
        if len(weights) < min_occurrences:
            continue

        mean_weight = np.mean(weights)
        std_weight = np.std(weights)

        edges.append({
            'source_gene': source_gene,
            'source_state': source_state,
            'target_gene': target_gene,
            'target_state': target_state,
            # json.dump cannot serialise numpy scalars: the write died partway
            # through the first network and, because the TSV export sits after
            # it, no network was ever written whole in this environment.
            'mean_attention': float(mean_weight),
            'std_attention': float(std_weight),
            'occurrences': len(weights),
        })

    # Sort by mean attention
    edges.sort(key=lambda x: -x['mean_attention'])

    return edges


def main():
    parser = argparse.ArgumentParser(
        description='Extract GRN from tissue-conditioned model attention'
    )

    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--sentences_file', type=str, required=True)
    parser.add_argument('--sample_ids_file', type=str, required=True)
    parser.add_argument('--tissue_file', type=str, required=True)
    parser.add_argument('--vocab_file', type=str, required=True)
    parser.add_argument('--tissue_vocab_file', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./grn_output')
    parser.add_argument('--tissue', type=str, default=None,
                        help='Specific tissue to analyze (default: all)')
    parser.add_argument('--max_samples', type=int, default=100)
    parser.add_argument('--top_k', type=int, default=1000)
    parser.add_argument('--min_occurrences', type=int, default=5)
    parser.add_argument('--layer_idx', type=int, default=-1)

    args = parser.parse_args()

    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Output: {output_dir}")

    # Load model
    print(f"Loading model from {args.model_path}...")
    model, config = load_model(args.model_path, device)
    print(f"Model size: {config['model_size']}")

    # Load tokenizer
    tokenizer = EESTokenizerWithTissue(args.vocab_file, args.tissue_vocab_file)
    print(f"Vocabulary: {tokenizer.vocab_size} tokens, {tokenizer.num_tissues} tissues")

    # Load dataset (without masking for GRN)
    print("Loading dataset...")
    dataset = EESDatasetWithTissue(
        sentences_file=args.sentences_file,
        sample_ids_file=args.sample_ids_file,
        tissue_file=args.tissue_file,
        tokenizer=tokenizer,
        max_length=2048,
        mask_ratio=0.0,  # No masking for GRN
        shuffle_tokens=False  # Keep original order
    )

    # Determine tissues to process
    if args.tissue:
        tissues = [args.tissue]
    else:
        tissues = list(tokenizer.tissue2id.keys())
        print(f"Processing all {len(tissues)} tissues")

    # Process each tissue
    for tissue_name in tissues:
        print(f"\n{'='*60}")
        print(f"Processing tissue: {tissue_name}")
        print(f"{'='*60}")

        try:
            # Extract attention
            edge_weights = extract_attention_for_tissue(
                model=model,
                dataset=dataset,
                tokenizer=tokenizer,
                tissue_name=tissue_name,
                device=device,
                max_samples=args.max_samples,
                layer_idx=args.layer_idx
            )

            # Aggregate
            edges = aggregate_edges(edge_weights, args.min_occurrences)
            print(f"Found {len(edges)} edges with >= {args.min_occurrences} occurrences")

            # Take top K
            edges = edges[:args.top_k]

            # Save results
            output_file = output_dir / f'grn_{tissue_name}.json'
            with open(output_file, 'w') as f:
                json.dump({
                    'tissue': tissue_name,
                    'num_edges': len(edges),
                    'edges': edges
                }, f, indent=2)
            print(f"Saved to {output_file}")

            # Also save as TSV for network visualization
            tsv_file = output_dir / f'grn_{tissue_name}.tsv'
            with open(tsv_file, 'w') as f:
                f.write("source\tsource_state\ttarget\ttarget_state\tattention\tstd\tcount\n")
                for e in edges:
                    f.write(f"{e['source_gene']}\t{e['source_state']}\t"
                           f"{e['target_gene']}\t{e['target_state']}\t"
                           f"{e['mean_attention']:.4f}\t{e['std_attention']:.4f}\t"
                           f"{e['occurrences']}\n")
            print(f"Saved to {tsv_file}")

            # Print top edges
            print(f"\nTop 10 edges for {tissue_name}:")
            for i, e in enumerate(edges[:10]):
                print(f"  {i+1}. {e['source_gene']}_{e['source_state']} -> "
                     f"{e['target_gene']}_{e['target_state']}: "
                     f"{e['mean_attention']:.4f} (n={e['occurrences']})")

        except Exception as ex:
            print(f"Error processing {tissue_name}: {ex}")
            continue

    print("\nDone!")


if __name__ == '__main__':
    main()
