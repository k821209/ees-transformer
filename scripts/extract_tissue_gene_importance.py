#!/usr/bin/env python3
"""
Extract tissue-specific gene importances from trained EES-Transformer V2 model.

This script:
1. Loads trained model and data
2. Extracts attention weights for each sample
3. Computes gene importance scores per tissue
4. Identifies tissue-specific marker genes
5. Saves results to CSV and generates visualizations

Usage:
    python scripts/extract_tissue_gene_importance.py \
        --model_dir output/ees_v2_run_20251222_103918 \
        --output_dir ./analysis
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.ees_transformer_v2 import EESTransformerV2, EESV2Config
from src.data.ees_dataset_tissue import (
    EESTokenizerWithTissue,
    EESDatasetWithTissue,
)


def load_model_and_tokenizer(model_dir: str, device: str = 'cuda'):
    """Load trained model and tokenizer."""
    model_dir = Path(model_dir)

    # Load config
    config_path = model_dir / 'config.json'
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path) as f:
        config_dict = json.load(f)

    config = EESV2Config(**config_dict)

    # Load model
    model = EESTransformerV2(config)

    # Try best_tissue_model first, then best_model
    model_path = model_dir / 'best_tissue_model.pt'
    if not model_path.exists():
        model_path = model_dir / 'best_model.pt'

    print(f"Loading model from: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)

    # Handle both direct state_dict and wrapped checkpoint formats
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        print(f"  Checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
        print(f"  Val tissue accuracy: {checkpoint.get('val_tissue_accuracy', 'unknown')}")
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Load tokenizer mappings
    token_to_gene_path = model_dir / 'token_to_gene.json'
    tissue_vocab_path = model_dir / 'tissue_vocab.json'

    if token_to_gene_path.exists():
        with open(token_to_gene_path) as f:
            token_to_gene = json.load(f)
    else:
        token_to_gene = None

    if tissue_vocab_path.exists():
        with open(tissue_vocab_path) as f:
            tissue_vocab = json.load(f)
    else:
        tissue_vocab = None

    return model, config, token_to_gene, tissue_vocab


def extract_attention_weights(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> dict:
    """
    Extract attention weights from model forward pass.

    Returns:
        dict with 'shared_attentions', 'tissue_attentions', 'mlm_attentions'
        Each is a list of tensors, one per layer
        Shape: (batch, num_heads, seq_len, seq_len)
    """
    with torch.no_grad():
        # Forward pass - model returns dict with attention weights
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            tissue_labels=None,  # Don't provide tissue, let model predict
            output_attentions=True
        )

        # Extract attention weights from output dict
        attentions = {
            'shared': outputs.get('shared_attentions', None),
            'tissue': outputs.get('tissue_attentions', None),
            'mlm': outputs.get('mlm_attentions', None),
        }
        tissue_logits = outputs['tissue_logits']

    return attentions, tissue_logits


def compute_gene_importance_from_attention(
    attention_weights: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Compute gene importance scores from attention weights.

    Method: Average attention received by each gene across all heads and layers.
    High attention received = important gene.

    Args:
        attention_weights: (num_layers, batch, heads, seq, seq) or list of (batch, heads, seq, seq)
        attention_mask: (batch, seq)

    Returns:
        importance: (batch, seq) - importance score for each position
    """
    if isinstance(attention_weights, list):
        # Stack layers: (num_layers, batch, heads, seq, seq)
        attention_weights = torch.stack(attention_weights, dim=0)

    # Average over layers and heads: (batch, seq, seq)
    avg_attention = attention_weights.mean(dim=(0, 2))

    # Sum attention received by each position (column sum)
    # This represents how much other genes attend to this gene
    importance = avg_attention.sum(dim=1)  # (batch, seq)

    # Mask out padding
    importance = importance * attention_mask

    # Normalize per sample
    importance = importance / (importance.sum(dim=1, keepdim=True) + 1e-8)

    return importance


def compute_gene_importance_gradient(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tissue_labels: torch.Tensor,
) -> torch.Tensor:
    """
    Compute gene importance using gradient-based method.

    Method: Gradient of tissue prediction w.r.t. input embeddings.

    Returns:
        importance: (batch, seq) - importance score for each position
    """
    model.eval()
    input_ids = input_ids.clone()

    # Get embeddings and enable gradients
    embeddings = model.token_embeddings(input_ids)
    embeddings.requires_grad_(True)

    # Apply embedding normalization and dropout (eval mode, so no dropout)
    embeddings_normed = model.embedding_norm(embeddings)

    # Forward pass through shared encoder
    shared_hidden, _ = model.shared_encoder(embeddings_normed, attention_mask)

    # Tissue branch
    tissue_hidden, _ = model.tissue_encoder(shared_hidden, attention_mask)
    tissue_pooled = model.get_pooled_output(tissue_hidden, attention_mask)
    tissue_logits = model.tissue_head(tissue_pooled)

    # Compute gradient of correct class score
    batch_size = input_ids.size(0)
    target_scores = tissue_logits[torch.arange(batch_size, device=input_ids.device), tissue_labels]

    # Backward
    model.zero_grad()
    target_scores.sum().backward()

    # Importance = L2 norm of gradient per position
    importance = embeddings.grad.norm(dim=-1)  # (batch, seq)

    # Mask and normalize
    importance = importance * attention_mask
    importance = importance / (importance.sum(dim=1, keepdim=True) + 1e-8)

    return importance.detach()


def analyze_tissue_gene_importance(
    model,
    dataloader: DataLoader,
    tokenizer: EESTokenizerWithTissue,
    device: str = 'cuda',
    method: str = 'attention',  # 'attention' or 'gradient'
) -> dict:
    """
    Analyze gene importance for each tissue type.

    Returns:
        dict: {
            'tissue_gene_importance': {tissue: {gene: avg_importance}},
            'tissue_top_genes': {tissue: [(gene, importance), ...]},
            'gene_tissue_specificity': {gene: {tissue: importance}},
        }
    """
    # Collect importance scores per tissue
    tissue_gene_scores = defaultdict(lambda: defaultdict(list))
    tissue_sample_count = defaultdict(int)

    print(f"\nExtracting gene importance using {method} method...")

    for batch in tqdm(dataloader, desc="Processing samples"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        tissue_labels = batch['tissue_label'].to(device)

        if method == 'attention':
            # Get attention weights
            attentions, pred_tissue_logits = extract_attention_weights(
                model, input_ids, attention_mask
            )

            # Use shared encoder attention (most relevant for tissue classification)
            if attentions['shared'] is not None:
                importance = compute_gene_importance_from_attention(
                    attentions['shared'], attention_mask
                )
            else:
                # Fallback: use simple embedding norm
                with torch.no_grad():
                    emb = model.token_embeddings(input_ids)
                    importance = emb.norm(dim=-1) * attention_mask
                    importance = importance / (importance.sum(dim=1, keepdim=True) + 1e-8)
        else:
            # Gradient-based importance
            importance = compute_gene_importance_gradient(
                model, input_ids, attention_mask, tissue_labels
            )

        # Collect scores per tissue
        for i in range(input_ids.size(0)):
            tissue_id = tissue_labels[i].item()
            tissue_name = tokenizer.id2tissue.get(tissue_id, f"tissue_{tissue_id}")
            tissue_sample_count[tissue_name] += 1

            # Get gene tokens and their importance
            seq_len = attention_mask[i].sum().item()
            for j in range(int(seq_len)):
                token_id = input_ids[i, j].item()
                gene_name = tokenizer.id2token.get(token_id, f"token_{token_id}")

                # Skip special tokens
                if gene_name in ['[PAD]', '[CLS]', '[SEP]', '[MASK]', '[UNK]']:
                    continue

                imp_score = importance[i, j].item()
                tissue_gene_scores[tissue_name][gene_name].append(imp_score)

    # Compute average importance per tissue-gene pair
    tissue_gene_importance = {}
    for tissue, gene_scores in tissue_gene_scores.items():
        tissue_gene_importance[tissue] = {
            gene: np.mean(scores)
            for gene, scores in gene_scores.items()
        }

    # Get top genes per tissue
    tissue_top_genes = {}
    for tissue, gene_imp in tissue_gene_importance.items():
        sorted_genes = sorted(gene_imp.items(), key=lambda x: -x[1])
        tissue_top_genes[tissue] = sorted_genes[:100]  # Top 100

    # Compute gene tissue specificity
    # For each gene, compute its importance across tissues
    all_genes = set()
    for gene_imp in tissue_gene_importance.values():
        all_genes.update(gene_imp.keys())

    gene_tissue_specificity = {}
    for gene in all_genes:
        gene_tissue_specificity[gene] = {
            tissue: tissue_gene_importance[tissue].get(gene, 0)
            for tissue in tissue_gene_importance.keys()
        }

    return {
        'tissue_gene_importance': tissue_gene_importance,
        'tissue_top_genes': tissue_top_genes,
        'gene_tissue_specificity': gene_tissue_specificity,
        'tissue_sample_count': dict(tissue_sample_count),
    }


def find_tissue_specific_markers(
    tissue_gene_importance: dict,
    specificity_threshold: float = 2.0,
) -> dict:
    """
    Find genes that are specifically important for certain tissues.

    A gene is tissue-specific if its importance in one tissue is
    significantly higher than in other tissues.

    Args:
        tissue_gene_importance: {tissue: {gene: importance}}
        specificity_threshold: Ratio threshold for specificity

    Returns:
        {tissue: [(gene, importance, specificity_ratio), ...]}
    """
    tissues = list(tissue_gene_importance.keys())
    all_genes = set()
    for gene_imp in tissue_gene_importance.values():
        all_genes.update(gene_imp.keys())

    tissue_markers = defaultdict(list)

    for gene in all_genes:
        # Get importance across all tissues
        importances = []
        for tissue in tissues:
            imp = tissue_gene_importance[tissue].get(gene, 0)
            importances.append((tissue, imp))

        # Sort by importance
        importances.sort(key=lambda x: -x[1])

        if len(importances) < 2:
            continue

        top_tissue, top_imp = importances[0]
        second_imp = importances[1][1] if importances[1][1] > 0 else 1e-8

        # Compute specificity ratio
        specificity = top_imp / second_imp

        if specificity >= specificity_threshold and top_imp > 0:
            tissue_markers[top_tissue].append((gene, top_imp, specificity))

    # Sort by specificity
    for tissue in tissue_markers:
        tissue_markers[tissue].sort(key=lambda x: -x[2])

    return dict(tissue_markers)


def save_results(results: dict, output_dir: str):
    """Save analysis results to files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save tissue-gene importance matrix as CSV
    print("\nSaving tissue-gene importance matrix...")
    tissue_gene_imp = results['tissue_gene_importance']

    # Create DataFrame
    all_genes = set()
    for gene_imp in tissue_gene_imp.values():
        all_genes.update(gene_imp.keys())
    all_genes = sorted(all_genes)

    df_data = []
    for gene in all_genes:
        row = {'gene': gene}
        for tissue, gene_imp in tissue_gene_imp.items():
            row[tissue] = gene_imp.get(gene, 0)
        df_data.append(row)

    df = pd.DataFrame(df_data)
    df.to_csv(output_dir / 'tissue_gene_importance_matrix.csv', index=False)

    # 2. Save top genes per tissue
    print("Saving top genes per tissue...")
    top_genes_data = []
    for tissue, genes in results['tissue_top_genes'].items():
        for rank, (gene, importance) in enumerate(genes, 1):
            top_genes_data.append({
                'tissue': tissue,
                'rank': rank,
                'gene': gene,
                'importance': importance,
            })

    df_top = pd.DataFrame(top_genes_data)
    df_top.to_csv(output_dir / 'tissue_top_genes.csv', index=False)

    # 3. Save tissue-specific markers
    print("Saving tissue-specific markers...")
    if 'tissue_markers' in results:
        markers_data = []
        for tissue, markers in results['tissue_markers'].items():
            for gene, importance, specificity in markers:
                markers_data.append({
                    'tissue': tissue,
                    'gene': gene,
                    'importance': importance,
                    'specificity_ratio': specificity,
                })

        df_markers = pd.DataFrame(markers_data)
        df_markers.to_csv(output_dir / 'tissue_specific_markers.csv', index=False)

    # 4. Save sample counts
    print("Saving tissue sample counts...")
    df_counts = pd.DataFrame([
        {'tissue': t, 'sample_count': c}
        for t, c in results['tissue_sample_count'].items()
    ])
    df_counts.to_csv(output_dir / 'tissue_sample_counts.csv', index=False)

    # 5. Save summary statistics
    print("Saving summary statistics...")
    summary = {
        'num_tissues': len(tissue_gene_imp),
        'num_genes': len(all_genes),
        'total_samples': sum(results['tissue_sample_count'].values()),
    }

    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to: {output_dir}")


def create_visualizations(results: dict, output_dir: str):
    """Create visualizations of gene importance."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("matplotlib/seaborn not available, skipping visualizations")
        return

    output_dir = Path(output_dir)

    # 1. Heatmap of top genes across tissues
    print("\nCreating heatmap of top genes...")

    tissue_gene_imp = results['tissue_gene_importance']
    tissues = sorted(tissue_gene_imp.keys())

    # Get top 20 genes per tissue
    top_genes = set()
    for tissue in tissues:
        genes = sorted(tissue_gene_imp[tissue].items(), key=lambda x: -x[1])[:20]
        top_genes.update([g for g, _ in genes])
    top_genes = sorted(top_genes)[:50]  # Limit to 50 genes for visualization

    # Create matrix
    matrix = np.zeros((len(top_genes), len(tissues)))
    for i, gene in enumerate(top_genes):
        for j, tissue in enumerate(tissues):
            matrix[i, j] = tissue_gene_imp[tissue].get(gene, 0)

    # Plot
    fig, ax = plt.subplots(figsize=(16, 12))
    sns.heatmap(
        matrix,
        xticklabels=tissues,
        yticklabels=top_genes,
        cmap='YlOrRd',
        ax=ax,
    )
    ax.set_xlabel('Tissue')
    ax.set_ylabel('Gene')
    ax.set_title('Gene Importance Across Tissues (Top 50 Genes)')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(fontsize=6)
    plt.tight_layout()
    plt.savefig(output_dir / 'gene_importance_heatmap.png', dpi=150)
    plt.close()

    # 2. Bar plot of top genes per selected tissues
    print("Creating bar plots for individual tissues...")

    # Select tissues with most samples
    sorted_tissues = sorted(
        results['tissue_sample_count'].items(),
        key=lambda x: -x[1]
    )[:6]  # Top 6 tissues

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, (tissue, _) in enumerate(sorted_tissues):
        ax = axes[idx]
        top_genes = results['tissue_top_genes'][tissue][:15]
        genes = [g for g, _ in top_genes]
        importance = [imp for _, imp in top_genes]

        # Shorten gene names for display
        short_genes = [g.split('_')[0][-10:] for g in genes]

        ax.barh(range(len(genes)), importance, color='steelblue')
        ax.set_yticks(range(len(genes)))
        ax.set_yticklabels(short_genes, fontsize=8)
        ax.set_xlabel('Importance')
        ax.set_title(f'{tissue}')
        ax.invert_yaxis()

    plt.suptitle('Top 15 Important Genes per Tissue', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / 'top_genes_per_tissue.png', dpi=150)
    plt.close()

    print(f"Visualizations saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Extract tissue-specific gene importance from trained model'
    )
    parser.add_argument(
        '--model_dir', type=str, required=True,
        help='Path to trained model directory'
    )
    parser.add_argument(
        '--sentences_file', type=str, default='data/ees_sentences.txt',
        help='Path to EES sentences file'
    )
    parser.add_argument(
        '--sample_ids_file', type=str, default='data/ees_sample_ids.txt',
        help='Path to sample IDs file'
    )
    parser.add_argument(
        '--tissue_file', type=str, default='data/japonica_bulk_tissue.csv',
        help='Path to tissue labels file'
    )
    parser.add_argument(
        '--vocab_file', type=str, default="data/ees_vocab_bulk.txt",
        help='Path to vocabulary file'
    )
    parser.add_argument(
        '--tissue_vocab_file', type=str, default='data/tissue_vocab.txt',
        help='Path to tissue vocabulary file'
    )
    parser.add_argument(
        '--output_dir', type=str, default='./analysis',
        help='Output directory for results'
    )
    parser.add_argument(
        '--method', type=str, default='attention',
        choices=['attention', 'gradient'],
        help='Method for computing gene importance'
    )
    parser.add_argument(
        '--batch_size', type=int, default=4,
        help='Batch size for inference'
    )
    parser.add_argument(
        '--max_length', type=int, default=4096,
        help='Maximum sequence length'
    )
    parser.add_argument(
        '--specificity_threshold', type=float, default=2.0,
        help='Threshold for tissue-specific marker detection'
    )

    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load model
    print(f"\nLoading model from: {args.model_dir}")
    model, config, token_to_gene, tissue_vocab = load_model_and_tokenizer(
        args.model_dir, device
    )
    print(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Create tokenizer
    print("\nCreating tokenizer...")
    tokenizer = EESTokenizerWithTissue(args.vocab_file, args.tissue_vocab_file)
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Number of tissues: {tokenizer.num_tissues}")

    # Create dataset (use all data for analysis)
    print("\nLoading data...")
    dataset = EESDatasetWithTissue(
        sentences_file=args.sentences_file,
        sample_ids_file=args.sample_ids_file,
        tissue_file=args.tissue_file,
        tokenizer=tokenizer,
        max_length=args.max_length,
        mask_ratio=0.0,  # No masking for analysis
        shuffle_tokens=False,  # Keep original order
    )
    print(f"Dataset size: {len(dataset)}")

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
    )

    # Extract gene importance
    results = analyze_tissue_gene_importance(
        model=model,
        dataloader=dataloader,
        tokenizer=tokenizer,
        device=device,
        method=args.method,
    )

    # Find tissue-specific markers
    print("\nFinding tissue-specific marker genes...")
    results['tissue_markers'] = find_tissue_specific_markers(
        results['tissue_gene_importance'],
        specificity_threshold=args.specificity_threshold,
    )

    num_markers = sum(len(m) for m in results['tissue_markers'].values())
    print(f"Found {num_markers} tissue-specific markers")

    # Save results
    save_results(results, args.output_dir)

    # Create visualizations
    create_visualizations(results, args.output_dir)

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Tissues analyzed: {len(results['tissue_gene_importance'])}")
    print(f"Total genes: {len(results['gene_tissue_specificity'])}")
    print(f"Tissue-specific markers: {num_markers}")

    print("\nTop 5 tissues by marker genes:")
    marker_counts = [(t, len(m)) for t, m in results['tissue_markers'].items()]
    marker_counts.sort(key=lambda x: -x[1])
    for tissue, count in marker_counts[:5]:
        print(f"  {tissue}: {count} markers")

    print("\nTop 3 marker genes per tissue (showing first 5 tissues):")
    for tissue in list(results['tissue_markers'].keys())[:5]:
        markers = results['tissue_markers'][tissue][:3]
        print(f"\n  {tissue}:")
        for gene, imp, spec in markers:
            gene_short = gene.split('_')[0]
            print(f"    {gene_short}: importance={imp:.4f}, specificity={spec:.2f}x")


if __name__ == '__main__':
    main()
