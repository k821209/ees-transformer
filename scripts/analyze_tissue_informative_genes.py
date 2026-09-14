#!/usr/bin/env python3
"""
Analyze which genes are most informative for tissue prediction.

Methods:
1. Attention-based: Which genes receive highest attention when predicting tissue
2. Gradient-based: Which gene embeddings have highest gradient w.r.t. tissue loss
3. Frequency-based: Which genes appear most often in specific tissues (EES by definition)

Usage:
    python scripts/analyze_tissue_informative_genes.py \
        --model_path output/ees_tissue_conditioned_run_xxx/best_model.pt \
        --sentences_file data/ees_sentences.txt \
        --sample_ids_file data/ees_sample_ids.txt \
        --tissue_file data/japonica_bulk_tissue.csv \
        --vocab_file data/ees_vocab.txt \
        --tissue_vocab_file data/tissue_vocab.txt \
        --output_dir ./analysis
"""

import argparse
import os
import sys
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.ees_transformer_tissue_conditioned import (
    EESTransformerTissueConditioned, EESTissueConditionedConfig,
    create_ees_tissue_conditioned_model
)
from src.model.ees_transformer_v2 import (
    EESTransformerV2, EESV2Config, create_ees_v2_model
)
from src.data.ees_dataset_tissue import EESTokenizerWithTissue


def load_model_and_tokenizer(model_path, vocab_file, tissue_vocab_file, device):
    """Load trained model and tokenizer (auto-detects V1 vs V2)."""
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    ckpt_config = checkpoint['config']

    # Create tokenizer
    tokenizer = EESTokenizerWithTissue(vocab_file, tissue_vocab_file)

    model_type = ckpt_config.get('model_type', 'v1')

    if model_type == 'v2_dual_path':
        # V2 Dual-Path model
        model = create_ees_v2_model(
            vocab_size=ckpt_config['vocab_size'],
            num_tissues=ckpt_config.get('num_tissues', tokenizer.num_tissues),
            model_size=ckpt_config['model_size'],
            output_attentions=True
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        return model, tokenizer, model.config
    else:
        # V1 model - handle different config formats
        if 'model_size' in ckpt_config:
            model = create_ees_tissue_conditioned_model(
                vocab_size=ckpt_config['vocab_size'],
                num_tissues=ckpt_config.get('num_tissues', ckpt_config.get('tissue_vocab_size', 54)),
                model_size=ckpt_config['model_size'],
                output_attentions=True
            )
        else:
            config = EESTissueConditionedConfig(
                vocab_size=ckpt_config['vocab_size'],
                num_tissues=ckpt_config.get('tissue_vocab_size', 54),
                hidden_size=ckpt_config['hidden_size'],
                num_hidden_layers=ckpt_config['num_hidden_layers'],
                num_attention_heads=ckpt_config['num_attention_heads'],
                intermediate_size=ckpt_config['intermediate_size'],
                max_position_embeddings=ckpt_config['max_position_embeddings'],
                hidden_dropout_prob=ckpt_config.get('dropout_prob', 0.1)
            )
            model = EESTransformerTissueConditioned(config)

        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        return model, tokenizer, model.config


def analyze_gene_frequency_by_tissue(sentences_file, sample_ids_file, tissue_file, tokenizer):
    """
    Analyze which genes appear most frequently in each tissue.
    Since EES contains extreme expression genes, this shows tissue-specific markers.
    """
    print("\n=== Analyzing Gene Frequency by Tissue ===")

    # Load tissue mapping
    tissue_df = pd.read_csv(tissue_file)
    sample_to_tissue = dict(zip(tissue_df['Run'], tissue_df['tissue']))

    # Load sample IDs
    with open(sample_ids_file, 'r') as f:
        sample_ids = [line.strip() for line in f]

    # Load sentences
    with open(sentences_file, 'r') as f:
        sentences = [line.strip() for line in f]

    # Count gene occurrences per tissue
    tissue_gene_counts = defaultdict(lambda: defaultdict(int))
    tissue_sample_counts = defaultdict(int)

    for sample_id, sentence in tqdm(zip(sample_ids, sentences), total=len(sample_ids), desc="Counting genes"):
        if sample_id not in sample_to_tissue:
            continue

        tissue = sample_to_tissue[sample_id]
        tissue_sample_counts[tissue] += 1

        tokens = sentence.split()
        for token in tokens:
            tissue_gene_counts[tissue][token] += 1

    # Calculate gene specificity scores
    # For each gene, calculate how specific it is to each tissue
    all_genes = set()
    for tissue_counts in tissue_gene_counts.values():
        all_genes.update(tissue_counts.keys())

    # Calculate total counts per gene
    gene_total_counts = defaultdict(int)
    for tissue, counts in tissue_gene_counts.items():
        for gene, count in counts.items():
            gene_total_counts[gene] += count

    # Calculate tissue specificity for each gene
    # Specificity = (count in tissue / samples in tissue) / (total count / total samples)
    total_samples = sum(tissue_sample_counts.values())

    tissue_specific_genes = {}

    for tissue in tissue_gene_counts.keys():
        gene_scores = []
        tissue_samples = tissue_sample_counts[tissue]

        for gene in all_genes:
            count_in_tissue = tissue_gene_counts[tissue].get(gene, 0)
            total_count = gene_total_counts[gene]

            if total_count == 0:
                continue

            # Expected frequency if uniformly distributed
            expected_freq = total_count / total_samples
            # Observed frequency in this tissue
            observed_freq = count_in_tissue / tissue_samples if tissue_samples > 0 else 0

            # Enrichment ratio
            if expected_freq > 0:
                enrichment = observed_freq / expected_freq
            else:
                enrichment = 0

            # Also consider absolute frequency
            abs_freq = count_in_tissue / tissue_samples if tissue_samples > 0 else 0

            gene_scores.append({
                'gene': gene,
                'count': count_in_tissue,
                'frequency': abs_freq,
                'enrichment': enrichment,
                'total_count': total_count
            })

        # Sort by enrichment
        gene_scores.sort(key=lambda x: x['enrichment'], reverse=True)
        tissue_specific_genes[tissue] = gene_scores  # All genes

    return tissue_specific_genes, tissue_sample_counts


def analyze_attention_importance(model, tokenizer, sentences_file, sample_ids_file,
                                  tissue_file, device, num_samples=100):
    """
    Analyze which genes receive highest attention for tissue prediction.

    For the EES model (no CLS token), we measure:
    1. Mean attention RECEIVED by each gene from all other genes
       (genes that are "attended to" more are more important)
    2. This is tissue-conditioned because tissue embedding was added
    """
    print("\n=== Analyzing Attention-based Importance ===")

    # Load tissue mapping
    tissue_df = pd.read_csv(tissue_file)
    sample_to_tissue = dict(zip(tissue_df['Run'], tissue_df['tissue']))

    # Load sample IDs and sentences
    with open(sample_ids_file, 'r') as f:
        sample_ids = [line.strip() for line in f]

    with open(sentences_file, 'r') as f:
        sentences = [line.strip() for line in f]

    # Filter valid samples
    valid_indices = [i for i, sid in enumerate(sample_ids) if sid in sample_to_tissue]

    # Sample subset for analysis
    if len(valid_indices) > num_samples:
        np.random.seed(42)
        valid_indices = np.random.choice(valid_indices, num_samples, replace=False)

    # Collect attention weights per tissue
    tissue_attention = defaultdict(lambda: defaultdict(list))

    for idx in tqdm(valid_indices, desc="Analyzing attention"):
        sample_id = sample_ids[idx]
        sentence = sentences[idx]
        tissue = sample_to_tissue[sample_id]
        tissue_id = tokenizer.tissue2id.get(tissue, 0)

        # Tokenize - no CLS token for EES model
        tokens = sentence.split()[:2048]
        token_ids = [tokenizer.token2id.get(t, tokenizer.unk_token_id) for t in tokens]

        input_ids = torch.tensor([token_ids], device=device)
        attention_mask = torch.ones_like(input_ids)
        tissue_labels = torch.tensor([tissue_id], device=device)

        with torch.no_grad():
            # Get attention weights using model's built-in method
            # attention shape: (batch, seq_len, seq_len) after mean reduction
            attention = model.get_attention_matrix(
                input_ids, attention_mask, tissue_labels,
                layer_idx=-1,  # Use last layer
                head_reduction='mean'
            )

            # attention[i,j] = how much token i attends to token j
            # Mean attention RECEIVED by each token = column mean
            # This shows which genes other genes "look at" the most
            attn_matrix = attention[0].cpu().numpy()  # (seq_len, seq_len)

            # Mean attention received by each token (column mean, excluding self-attention)
            seq_len = attn_matrix.shape[0]
            for i, token in enumerate(tokens):
                if i < seq_len:
                    # Sum of attention FROM other tokens TO this token
                    attn_received = np.sum(attn_matrix[:, i]) - attn_matrix[i, i]  # Exclude self
                    attn_received /= (seq_len - 1)  # Normalize
                    tissue_attention[tissue][token].append(attn_received)

    # Average attention per gene per tissue
    tissue_gene_attention = {}
    for tissue, gene_attn in tissue_attention.items():
        gene_scores = []
        for gene, attn_values in gene_attn.items():
            gene_scores.append({
                'gene': gene,
                'mean_attention': np.mean(attn_values),
                'std_attention': np.std(attn_values) if len(attn_values) > 1 else 0,
                'count': len(attn_values)
            })
        gene_scores.sort(key=lambda x: x['mean_attention'], reverse=True)
        tissue_gene_attention[tissue] = gene_scores  # All genes

    return tissue_gene_attention


def analyze_gradient_importance(model, tokenizer, sentences_file, sample_ids_file,
                                tissue_file, device, num_samples=50):
    """
    Analyze which genes have highest gradient w.r.t. tissue classification loss.
    This shows which genes contribute most to correct tissue prediction.
    """
    print("\n=== Analyzing Gradient-based Importance ===")

    # Load tissue mapping
    tissue_df = pd.read_csv(tissue_file)
    sample_to_tissue = dict(zip(tissue_df['Run'], tissue_df['tissue']))

    # Load sample IDs and sentences
    with open(sample_ids_file, 'r') as f:
        sample_ids = [line.strip() for line in f]

    with open(sentences_file, 'r') as f:
        sentences = [line.strip() for line in f]

    # Filter valid samples
    valid_indices = [i for i, sid in enumerate(sample_ids) if sid in sample_to_tissue]

    # Sample subset for analysis
    if len(valid_indices) > num_samples:
        np.random.seed(42)
        valid_indices = np.random.choice(valid_indices, num_samples, replace=False)

    # Collect gradients per tissue
    tissue_gradients = defaultdict(lambda: defaultdict(list))

    model.train()  # Enable gradients

    for idx in tqdm(valid_indices, desc="Computing gradients"):
        sample_id = sample_ids[idx]
        sentence = sentences[idx]
        tissue = sample_to_tissue[sample_id]
        tissue_id = tokenizer.tissue2id.get(tissue, 0)

        # Tokenize
        tokens = sentence.split()[:2047]
        token_ids = [tokenizer.cls_token_id] + [
            tokenizer.token2id.get(t, tokenizer.unk_token_id) for t in tokens
        ]

        input_ids = torch.tensor([token_ids], device=device)
        attention_mask = torch.ones_like(input_ids)
        tissue_labels = torch.tensor([tissue_id], device=device)

        # Zero gradients
        model.zero_grad()

        # Forward pass with gradient tracking on embeddings
        embeddings = model.gene_embeddings(input_ids)
        embeddings.retain_grad()

        # Get tissue prediction using embeddings directly
        # We need to manually do the forward pass
        tissue_emb = model.tissue_embedding(tissue_labels)
        tissue_emb_expanded = tissue_emb.unsqueeze(1).expand(-1, embeddings.size(1), -1)
        combined = embeddings + tissue_emb_expanded

        # Transformer encoder
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        hidden_states = combined
        for layer in model.encoder_layers:
            hidden_states = layer(hidden_states, extended_attention_mask)

        # Tissue classification
        cls_hidden = hidden_states[:, 0, :]
        tissue_logits = model.tissue_classifier(cls_hidden)

        # Compute loss
        loss = F.cross_entropy(tissue_logits, tissue_labels)
        loss.backward()

        # Get gradients of embeddings
        if embeddings.grad is not None:
            grad_norms = embeddings.grad[0, 1:].norm(dim=-1)  # Skip CLS

            for i, token in enumerate(tokens):
                if i < len(grad_norms):
                    tissue_gradients[tissue][token].append(grad_norms[i].item())

    model.eval()

    # Average gradients per gene per tissue
    tissue_gene_gradients = {}
    for tissue, gene_grad in tissue_gradients.items():
        gene_scores = []
        for gene, grad_values in gene_grad.items():
            gene_scores.append({
                'gene': gene,
                'mean_gradient': np.mean(grad_values),
                'std_gradient': np.std(grad_values),
                'count': len(grad_values)
            })
        gene_scores.sort(key=lambda x: x['mean_gradient'], reverse=True)
        tissue_gene_gradients[tissue] = gene_scores  # All genes

    return tissue_gene_gradients


def save_results(output_dir, frequency_results, tissue_counts, attention_results, gradient_results):
    """Save analysis results."""
    os.makedirs(output_dir, exist_ok=True)

    # Save frequency-based results
    freq_data = {
        'tissue_sample_counts': dict(tissue_counts),
        'tissue_specific_genes': {
            tissue: genes for tissue, genes in frequency_results.items()
        }
    }
    with open(os.path.join(output_dir, 'frequency_analysis.json'), 'w') as f:
        json.dump(freq_data, f, indent=2)

    # Create summary CSV for frequency (all genes)
    freq_rows = []
    for tissue, genes in frequency_results.items():
        for rank, gene_info in enumerate(genes, 1):
            freq_rows.append({
                'tissue': tissue,
                'rank': rank,
                'gene': gene_info['gene'],
                'count': gene_info['count'],
                'frequency': gene_info['frequency'],
                'enrichment': gene_info['enrichment']
            })
    freq_df = pd.DataFrame(freq_rows)
    freq_df.to_csv(os.path.join(output_dir, 'tissue_specific_genes_frequency.csv'), index=False)

    # Save attention results if available (all genes)
    if attention_results:
        attn_rows = []
        for tissue, genes in attention_results.items():
            for rank, gene_info in enumerate(genes, 1):
                attn_rows.append({
                    'tissue': tissue,
                    'rank': rank,
                    'gene': gene_info['gene'],
                    'mean_attention': gene_info['mean_attention'],
                    'count': gene_info['count']
                })
        attn_df = pd.DataFrame(attn_rows)
        attn_df.to_csv(os.path.join(output_dir, 'tissue_specific_genes_attention.csv'), index=False)

    # Save gradient results if available (all genes)
    if gradient_results:
        grad_rows = []
        for tissue, genes in gradient_results.items():
            for rank, gene_info in enumerate(genes, 1):
                grad_rows.append({
                    'tissue': tissue,
                    'rank': rank,
                    'gene': gene_info['gene'],
                    'mean_gradient': gene_info['mean_gradient'],
                    'count': gene_info['count']
                })
        grad_df = pd.DataFrame(grad_rows)
        grad_df.to_csv(os.path.join(output_dir, 'tissue_specific_genes_gradient.csv'), index=False)

    print(f"\nResults saved to {output_dir}")


def print_top_genes(frequency_results, attention_results, gradient_results, tissues_to_show=5):
    """Print top genes for selected tissues."""
    print("\n" + "="*80)
    print("TOP TISSUE-SPECIFIC GENES")
    print("="*80)

    # Get tissues with most samples, skip NaN/None tissues
    tissues = [t for t in frequency_results.keys() if isinstance(t, str) and t.strip()][:tissues_to_show]

    for tissue in tissues:
        print(f"\n### {tissue.upper()} ###")

        # Frequency-based
        print("\n  Frequency-based (EES markers):")
        for i, gene in enumerate(frequency_results[tissue][:10], 1):
            gene_name = gene['gene'].replace('_UP', ' ↑').replace('_DOWN', ' ↓')
            print(f"    {i:2d}. {gene_name:<40} (enrichment: {gene['enrichment']:.2f}x)")

        # Attention-based
        if attention_results and tissue in attention_results:
            print("\n  Attention-based:")
            for i, gene in enumerate(attention_results[tissue][:10], 1):
                gene_name = gene['gene'].replace('_UP', ' ↑').replace('_DOWN', ' ↓')
                print(f"    {i:2d}. {gene_name:<40} (attention: {gene['mean_attention']:.4f})")

        # Gradient-based
        if gradient_results and tissue in gradient_results:
            print("\n  Gradient-based:")
            for i, gene in enumerate(gradient_results[tissue][:10], 1):
                gene_name = gene['gene'].replace('_UP', ' ↑').replace('_DOWN', ' ↓')
                print(f"    {i:2d}. {gene_name:<40} (gradient: {gene['mean_gradient']:.4f})")


def main():
    parser = argparse.ArgumentParser(description='Analyze tissue-informative genes')
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--sentences_file', type=str, required=True)
    parser.add_argument('--sample_ids_file', type=str, required=True)
    parser.add_argument('--tissue_file', type=str, required=True)
    parser.add_argument('--vocab_file', type=str, required=True)
    parser.add_argument('--tissue_vocab_file', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./analysis')
    parser.add_argument('--skip_attention', action='store_true', help='Skip attention analysis')
    parser.add_argument('--skip_gradient', action='store_true', help='Skip gradient analysis')
    parser.add_argument('--num_samples', type=int, default=100, help='Number of samples for attention/gradient analysis')

    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load model and tokenizer
    print("Loading model...")
    model, tokenizer, config = load_model_and_tokenizer(
        args.model_path, args.vocab_file, args.tissue_vocab_file, device
    )

    # 1. Frequency-based analysis
    frequency_results, tissue_counts = analyze_gene_frequency_by_tissue(
        args.sentences_file, args.sample_ids_file, args.tissue_file, tokenizer
    )

    # 2. Attention-based analysis
    attention_results = None
    if not args.skip_attention:
        try:
            attention_results = analyze_attention_importance(
                model, tokenizer, args.sentences_file, args.sample_ids_file,
                args.tissue_file, device, args.num_samples
            )
        except Exception as e:
            print(f"Warning: Attention analysis failed: {e}")

    # 3. Gradient-based analysis
    gradient_results = None
    if not args.skip_gradient:
        try:
            gradient_results = analyze_gradient_importance(
                model, tokenizer, args.sentences_file, args.sample_ids_file,
                args.tissue_file, device, args.num_samples // 2
            )
        except Exception as e:
            print(f"Warning: Gradient analysis failed: {e}")

    # Save results
    save_results(args.output_dir, frequency_results, tissue_counts,
                 attention_results, gradient_results)

    # Print summary
    print_top_genes(frequency_results, attention_results, gradient_results)


if __name__ == '__main__':
    main()
