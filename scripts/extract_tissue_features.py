#!/usr/bin/env python3
"""
Extract Tissue-Specific Features from Trained Tissue-Conditioned EES Transformer.

This script extracts several types of tissue-specific features:

1. **Tissue Embeddings**: The learned 256-dim vectors for each tissue
   - Can be used for tissue clustering/similarity analysis
   - Shows which tissues have similar "expression contexts"

2. **Tissue Classification Features**: The tissue classifier head weights
   - Shows which hidden dimensions are important for tissue discrimination

3. **Sample Representations**: Per-sample embeddings conditioned on tissue
   - Useful for downstream sample-level analysis

4. **Tissue-Specific Gene Importance**: Based on attention patterns
   - Which genes are most attended-to in each tissue

Usage:
    python scripts/extract_tissue_features.py \
        --model_path output/ees_tissue_conditioned_run_xxx/best_model.pt \
        --tissue_vocab_file tissue_vocab.txt \
        --output_dir ./tissue_features
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist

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


def extract_tissue_embeddings(model, tokenizer, device):
    """
    Extract learned tissue embedding vectors.

    Returns:
        Dictionary with tissue names as keys and embedding vectors as values
    """
    # Get tissue embedding layer
    tissue_emb_layer = model.tissue_embeddings

    # Extract all tissue embeddings
    tissue_embeddings = {}
    tissue_ids = list(range(len(tokenizer.tissue2id)))

    for tissue_name, tissue_id in tokenizer.tissue2id.items():
        with torch.no_grad():
            tissue_tensor = torch.tensor([tissue_id], device=device)
            emb = tissue_emb_layer(tissue_tensor).squeeze(0).cpu().numpy()
            tissue_embeddings[tissue_name] = emb

    return tissue_embeddings


def visualize_tissue_embeddings(tissue_embeddings, output_dir, method='both'):
    """
    Visualize tissue embeddings using PCA/t-SNE and hierarchical clustering.
    """
    # Convert to matrix
    tissues = list(tissue_embeddings.keys())
    embeddings = np.array([tissue_embeddings[t] for t in tissues])

    # 1. PCA visualization
    if method in ['pca', 'both']:
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(embeddings)

        plt.figure(figsize=(14, 10))
        plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], s=100, alpha=0.7)

        for i, tissue in enumerate(tissues):
            plt.annotate(tissue, (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                        fontsize=8, ha='center', va='bottom')

        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
        plt.title('Tissue Embeddings - PCA')
        plt.tight_layout()
        plt.savefig(output_dir / 'tissue_embeddings_pca.png', dpi=150)
        plt.close()
        print(f"Saved PCA plot to {output_dir / 'tissue_embeddings_pca.png'}")

    # 2. t-SNE visualization
    if method in ['tsne', 'both'] and len(tissues) > 5:
        perplexity = min(30, len(tissues) - 1)
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
        embeddings_2d = tsne.fit_transform(embeddings)

        plt.figure(figsize=(14, 10))
        plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], s=100, alpha=0.7)

        for i, tissue in enumerate(tissues):
            plt.annotate(tissue, (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                        fontsize=8, ha='center', va='bottom')

        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.title('Tissue Embeddings - t-SNE')
        plt.tight_layout()
        plt.savefig(output_dir / 'tissue_embeddings_tsne.png', dpi=150)
        plt.close()
        print(f"Saved t-SNE plot to {output_dir / 'tissue_embeddings_tsne.png'}")

    # 3. Hierarchical clustering dendrogram
    if len(tissues) > 2:
        plt.figure(figsize=(16, 10))

        # Compute linkage
        distances = pdist(embeddings, metric='cosine')
        linkage_matrix = linkage(distances, method='average')

        # Plot dendrogram
        dendrogram(linkage_matrix, labels=tissues, leaf_rotation=90, leaf_font_size=8)

        plt.title('Tissue Similarity Hierarchy (Cosine Distance)')
        plt.ylabel('Distance')
        plt.tight_layout()
        plt.savefig(output_dir / 'tissue_hierarchy.png', dpi=150)
        plt.close()
        print(f"Saved hierarchy plot to {output_dir / 'tissue_hierarchy.png'}")


def compute_tissue_similarity_matrix(tissue_embeddings, output_dir):
    """
    Compute and save tissue-tissue similarity matrix.
    """
    tissues = list(tissue_embeddings.keys())
    n = len(tissues)
    embeddings = np.array([tissue_embeddings[t] for t in tissues])

    # Normalize for cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings_norm = embeddings / (norms + 1e-8)

    # Compute similarity matrix
    similarity = embeddings_norm @ embeddings_norm.T

    # Save as heatmap
    plt.figure(figsize=(16, 14))
    plt.imshow(similarity, cmap='RdBu_r', vmin=-1, vmax=1)
    plt.colorbar(label='Cosine Similarity')
    plt.xticks(range(n), tissues, rotation=90, fontsize=6)
    plt.yticks(range(n), tissues, fontsize=6)
    plt.title('Tissue Embedding Similarity Matrix')
    plt.tight_layout()
    plt.savefig(output_dir / 'tissue_similarity_matrix.png', dpi=150)
    plt.close()
    print(f"Saved similarity matrix to {output_dir / 'tissue_similarity_matrix.png'}")

    # Save as CSV
    with open(output_dir / 'tissue_similarity.csv', 'w') as f:
        f.write(',' + ','.join(tissues) + '\n')
        for i, t1 in enumerate(tissues):
            row = [f'{similarity[i, j]:.4f}' for j in range(n)]
            f.write(f'{t1},' + ','.join(row) + '\n')
    print(f"Saved similarity matrix to {output_dir / 'tissue_similarity.csv'}")

    return similarity, tissues


def find_tissue_specific_genes(
    model,
    dataset,
    tokenizer,
    device,
    top_k=50,
    max_samples_per_tissue=50
):
    """
    Find tissue-specific genes based on attention patterns.

    For each tissue, identify genes that receive high attention specifically
    in that tissue context.
    """
    tissue_gene_attention = defaultdict(lambda: defaultdict(list))

    # Group samples by tissue
    tissue_to_samples = defaultdict(list)
    for idx, tissue_id in enumerate(dataset.tissue_labels):
        tissue_name = tokenizer.id2tissue.get(tissue_id, f'tissue_{tissue_id}')
        tissue_to_samples[tissue_name].append(idx)

    print(f"Processing {len(tissue_to_samples)} tissues...")

    for tissue_name, sample_indices in tqdm(tissue_to_samples.items()):
        # Limit samples
        if len(sample_indices) > max_samples_per_tissue:
            sample_indices = np.random.choice(
                sample_indices, max_samples_per_tissue, replace=False
            )

        tissue_id = tokenizer.encode_tissue(tissue_name)

        for idx in sample_indices:
            tokens = dataset.sentences[idx]
            token_ids = tokenizer.encode(tokens)

            if len(token_ids) > 2048:
                token_ids = token_ids[:2048]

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
                    layer_idx=-1,
                    head_reduction='mean'
                )

            attn = attn.squeeze(0).cpu().numpy()  # (seq, seq)

            # Sum attention received by each gene
            attention_received = attn.sum(axis=0)

            for i, token_id in enumerate(token_ids):
                token = tokenizer.id2token.get(token_id, '')
                if token.endswith('_UP') or token.endswith('_DOWN'):
                    gene = token.rsplit('_', 1)[0]
                    tissue_gene_attention[tissue_name][gene].append(attention_received[i])

    # Aggregate and rank
    tissue_top_genes = {}
    for tissue_name, gene_attn in tissue_gene_attention.items():
        gene_scores = []
        for gene, scores in gene_attn.items():
            gene_scores.append({
                'gene': gene,
                'mean_attention': np.mean(scores),
                'std_attention': np.std(scores),
                'count': len(scores)
            })

        # Sort by mean attention
        gene_scores.sort(key=lambda x: -x['mean_attention'])
        tissue_top_genes[tissue_name] = gene_scores[:top_k]

    return tissue_top_genes


def main():
    parser = argparse.ArgumentParser(
        description='Extract tissue-specific features from trained model'
    )

    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--tissue_vocab_file', type=str, required=True)
    parser.add_argument('--vocab_file', type=str, default=None,
                        help='Gene vocab file (for gene analysis)')
    parser.add_argument('--sentences_file', type=str, default=None,
                        help='EES sentences file (for gene analysis)')
    parser.add_argument('--sample_ids_file', type=str, default=None)
    parser.add_argument('--tissue_file', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='./tissue_features')
    parser.add_argument('--extract_gene_importance', action='store_true',
                        help='Also extract tissue-specific gene importance')
    parser.add_argument('--top_genes', type=int, default=50)

    args = parser.parse_args()

    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Output: {output_dir}")

    # Load model
    print(f"\nLoading model from {args.model_path}...")
    model, config = load_model(args.model_path, device)
    print(f"Model size: {config['model_size']}")
    print(f"Hidden size: {config.get('hidden_size', 'N/A')}")
    print(f"Num tissues: {config['num_tissues']}")

    # Load tokenizer
    vocab_file = args.vocab_file
    if vocab_file is None:
        # Try to find vocab file in same directory as model
        model_dir = Path(args.model_path).parent
        vocab_file = model_dir.parent / 'ees_vocab.txt'
        if not vocab_file.exists():
            vocab_file = Path('ees_vocab.txt')

    tokenizer = EESTokenizerWithTissue(str(vocab_file), args.tissue_vocab_file)
    print(f"Vocabulary: {tokenizer.vocab_size} tokens, {tokenizer.num_tissues} tissues")

    # 1. Extract tissue embeddings
    print("\n" + "="*60)
    print("Extracting tissue embeddings...")
    print("="*60)

    tissue_embeddings = extract_tissue_embeddings(model, tokenizer, device)

    # Save embeddings
    np.savez(
        output_dir / 'tissue_embeddings.npz',
        **{k: v for k, v in tissue_embeddings.items()}
    )
    print(f"Saved embeddings to {output_dir / 'tissue_embeddings.npz'}")

    # Save as JSON (with lists instead of arrays)
    with open(output_dir / 'tissue_embeddings.json', 'w') as f:
        json.dump(
            {k: v.tolist() for k, v in tissue_embeddings.items()},
            f, indent=2
        )
    print(f"Saved embeddings to {output_dir / 'tissue_embeddings.json'}")

    # 2. Visualize tissue embeddings
    print("\n" + "="*60)
    print("Visualizing tissue embeddings...")
    print("="*60)

    visualize_tissue_embeddings(tissue_embeddings, output_dir)

    # 3. Compute similarity matrix
    print("\n" + "="*60)
    print("Computing tissue similarity matrix...")
    print("="*60)

    similarity, tissues = compute_tissue_similarity_matrix(tissue_embeddings, output_dir)

    # Find most similar tissue pairs
    print("\nTop 10 most similar tissue pairs:")
    pairs = []
    for i in range(len(tissues)):
        for j in range(i+1, len(tissues)):
            pairs.append((tissues[i], tissues[j], similarity[i, j]))
    pairs.sort(key=lambda x: -x[2])
    for t1, t2, sim in pairs[:10]:
        print(f"  {t1} <-> {t2}: {sim:.4f}")

    # 4. Extract tissue-specific gene importance (optional)
    if args.extract_gene_importance:
        if args.sentences_file and args.sample_ids_file and args.tissue_file:
            print("\n" + "="*60)
            print("Extracting tissue-specific gene importance...")
            print("="*60)

            dataset = EESDatasetWithTissue(
                sentences_file=args.sentences_file,
                sample_ids_file=args.sample_ids_file,
                tissue_file=args.tissue_file,
                tokenizer=tokenizer,
                max_length=2048,
                mask_ratio=0.0,
                shuffle_tokens=False
            )

            tissue_top_genes = find_tissue_specific_genes(
                model, dataset, tokenizer, device,
                top_k=args.top_genes
            )

            # Save results
            with open(output_dir / 'tissue_specific_genes.json', 'w') as f:
                json.dump(tissue_top_genes, f, indent=2)
            print(f"Saved to {output_dir / 'tissue_specific_genes.json'}")

            # Print summary
            print("\nTop 5 genes per tissue (by attention):")
            for tissue, genes in sorted(tissue_top_genes.items()):
                gene_str = ', '.join([g['gene'] for g in genes[:5]])
                print(f"  {tissue}: {gene_str}")
        else:
            print("\nSkipping gene importance (need sentences, sample_ids, tissue files)")

    # Summary
    print("\n" + "="*60)
    print("Feature Extraction Complete!")
    print("="*60)
    print(f"\nOutput files:")
    print(f"  - tissue_embeddings.npz: Raw embeddings")
    print(f"  - tissue_embeddings.json: JSON format")
    print(f"  - tissue_embeddings_pca.png: PCA visualization")
    print(f"  - tissue_embeddings_tsne.png: t-SNE visualization")
    print(f"  - tissue_hierarchy.png: Hierarchical clustering")
    print(f"  - tissue_similarity.csv: Similarity matrix")
    if args.extract_gene_importance:
        print(f"  - tissue_specific_genes.json: Top genes per tissue")


if __name__ == '__main__':
    main()
