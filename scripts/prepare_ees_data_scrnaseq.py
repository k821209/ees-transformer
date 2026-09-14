#!/usr/bin/env python3
"""
Prepare Extreme Expression Set (EES) data from scRNA-seq h5ad files.

Adapted for Arabidopsis thaliana single-cell RNA-seq data from scPlantDB.

Key features:
- Reads h5ad format directly (sparse matrices)
- Auto-detects and normalizes raw counts if needed (log1p CPM)
- Uses Celltype from adata.obs as conditioning variable
- Computes percentiles on NON-ZERO values only (handles sparsity)
- Generates cell-level EES sentences

Output files:
- ees_sentences.txt: One sentence per cell (extreme genes)
- ees_cell_ids.txt: Cell IDs (same order as sentences)
- ees_vocab.txt: Gene+state token vocabulary
- celltype_vocab.txt: Cell type vocabulary
- ees_data_stats.json: Statistics

Usage:
    python scripts/prepare_ees_data_scrnaseq.py \
        --h5ad_file data/combined_quality40.h5ad \
        --output_dir data/ \
        --celltype_column Celltype \
        --lower_percentile 10.0 \
        --upper_percentile 90.0
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from tqdm import tqdm


def detect_if_normalized(X: sparse.spmatrix, sample_size: int = 1000) -> dict:
    """
    Detect if data appears to be raw counts or already normalized.

    Heuristics:
    - Raw counts: integers, max values in thousands/millions
    - Log-normalized: floats, max values typically < 20
    - CPM/TPM normalized: floats, values can be large but non-integer

    Args:
        X: Expression matrix (cells × genes)
        sample_size: Number of cells to sample for detection

    Returns:
        Dictionary with detection results
    """
    # Sample a subset for speed
    n_cells = X.shape[0]
    if n_cells > sample_size:
        idx = np.random.choice(n_cells, sample_size, replace=False)
    else:
        idx = np.arange(n_cells)

    if sparse.issparse(X):
        sample = X[idx].toarray()
    else:
        sample = X[idx]

    # Get non-zero values
    nonzero = sample[sample > 0]

    if len(nonzero) == 0:
        return {'is_normalized': False, 'reason': 'No non-zero values found'}

    # Check statistics
    max_val = nonzero.max()
    mean_val = nonzero.mean()
    is_integer = np.allclose(nonzero, nonzero.astype(int))

    result = {
        'max_value': float(max_val),
        'mean_nonzero': float(mean_val),
        'is_integer': bool(is_integer),
        'sparsity': float(1 - len(nonzero) / sample.size)
    }

    # Decision logic
    if max_val < 50 and not is_integer:
        # Likely log-normalized (typical range 0-10 for log1p data)
        result['is_normalized'] = True
        result['likely_type'] = 'log-normalized'
        result['reason'] = f'Max value {max_val:.2f} < 50, non-integer values'
    elif is_integer and max_val > 100:
        # Likely raw counts
        result['is_normalized'] = False
        result['likely_type'] = 'raw_counts'
        result['reason'] = f'Integer values with max {max_val:.0f}'
    elif max_val > 1000 and not is_integer:
        # Likely CPM/TPM (large floats)
        result['is_normalized'] = True
        result['likely_type'] = 'CPM/TPM'
        result['reason'] = f'Large non-integer values, max {max_val:.2f}'
    else:
        # Assume normalized if values are reasonable floats
        result['is_normalized'] = not is_integer
        result['likely_type'] = 'unknown'
        result['reason'] = f'Heuristic guess based on max={max_val:.2f}, is_int={is_integer}'

    return result


def normalize_counts(X: sparse.spmatrix, target_sum: float = 1e4) -> sparse.spmatrix:
    """
    Normalize raw counts using log1p(CPM) method.

    Args:
        X: Raw count matrix (cells × genes), sparse
        target_sum: Target sum per cell (default 10,000 for CPM-like)

    Returns:
        Normalized sparse matrix
    """
    print(f"Normalizing counts (target_sum={target_sum})...")

    # Work with CSR format for row operations
    X_csr = X.tocsr() if sparse.issparse(X) else sparse.csr_matrix(X)

    # Calculate library size per cell
    lib_sizes = np.array(X_csr.sum(axis=1)).flatten()

    # Avoid division by zero
    lib_sizes[lib_sizes == 0] = 1

    # Normalize each cell
    # This is equivalent to: X_norm = X / lib_size * target_sum
    scaling_factors = target_sum / lib_sizes

    # Apply scaling (multiply each row by its factor)
    # Create diagonal matrix of scaling factors
    diag = sparse.diags(scaling_factors)
    X_norm = diag @ X_csr

    # Log transform: log1p
    X_norm.data = np.log1p(X_norm.data)

    print(f"  Normalization complete. Value range: {X_norm.data.min():.2f} - {X_norm.data.max():.2f}")

    return X_norm


def compute_gene_percentiles_nonzero(
    X: sparse.spmatrix,
    gene_ids: np.ndarray,
    lower_percentile: float = 10.0,
    upper_percentile: float = 90.0,
    min_expressing_cells: int = 50
) -> pd.DataFrame:
    """
    Compute per-gene percentile thresholds on NON-ZERO values only.

    For sparse scRNA-seq data, computing percentiles on all values is not meaningful
    because most values are zero. Instead, we compute percentiles only on cells
    where the gene is expressed (value > 0).

    This means:
    - q_lower = 10th percentile of expressing cells (low but non-zero expression)
    - q_upper = 90th percentile of expressing cells (high expression)
    - DOWN = expressed but below q_lower (low expression)
    - UP = expressed above q_upper (high expression)

    Args:
        X: Sparse expression matrix (cells × genes), should be normalized
        gene_ids: Array of gene IDs
        lower_percentile: Lower percentile threshold (default: 10)
        upper_percentile: Upper percentile threshold (default: 90)
        min_expressing_cells: Minimum cells expressing gene to include

    Returns:
        DataFrame with columns [gene_id, q_lower, q_upper, expressing_cells, mean_expr_nonzero]
    """
    n_cells, n_genes = X.shape
    print(f"Computing NON-ZERO percentiles for {n_genes} genes across {n_cells} cells...")
    print(f"  Lower percentile: {lower_percentile}%, Upper percentile: {upper_percentile}%")

    q_lower_list = []
    q_upper_list = []
    expressing_cells_list = []
    mean_expr_nonzero_list = []

    # Process in chunks for memory efficiency
    chunk_size = 1000
    X_csc = X.tocsc()  # Column-wise access is faster for gene iteration

    for start_idx in tqdm(range(0, n_genes, chunk_size), desc="Computing percentiles"):
        end_idx = min(start_idx + chunk_size, n_genes)

        for gene_idx in range(start_idx, end_idx):
            # Get column (gene) as dense array
            gene_expr = X_csc[:, gene_idx].toarray().flatten()

            # Get non-zero values only
            nonzero_expr = gene_expr[gene_expr > 0]
            expressing = len(nonzero_expr)
            expressing_cells_list.append(expressing)

            if expressing < min_expressing_cells:
                # Not enough expressing cells - skip this gene
                q_lower_list.append(np.nan)
                q_upper_list.append(np.nan)
                mean_expr_nonzero_list.append(np.nan)
            else:
                # Compute percentiles on NON-ZERO values only
                q_lower = np.percentile(nonzero_expr, lower_percentile)
                q_upper = np.percentile(nonzero_expr, upper_percentile)
                q_lower_list.append(q_lower)
                q_upper_list.append(q_upper)
                mean_expr_nonzero_list.append(np.mean(nonzero_expr))

    percentiles_df = pd.DataFrame({
        'gene_id': gene_ids,
        'q_lower': q_lower_list,
        'q_upper': q_upper_list,
        'expressing_cells': expressing_cells_list,
        'mean_expr_nonzero': mean_expr_nonzero_list
    })

    # Filter out genes with NaN percentiles
    valid_genes = ~percentiles_df['q_lower'].isna()
    print(f"  Valid genes (>= {min_expressing_cells} expressing cells): {valid_genes.sum()} / {n_genes}")

    # Print percentile statistics
    valid_df = percentiles_df[valid_genes]
    print(f"  q_lower range: {valid_df['q_lower'].min():.2f} - {valid_df['q_lower'].max():.2f}")
    print(f"  q_upper range: {valid_df['q_upper'].min():.2f} - {valid_df['q_upper'].max():.2f}")

    return percentiles_df


def extract_extreme_genes_nonzero(
    cell_expr: np.ndarray,
    gene_ids: np.ndarray,
    q_lower: np.ndarray,
    q_upper: np.ndarray,
    valid_mask: np.ndarray
) -> tuple:
    """
    Extract extreme genes for a single cell using non-zero percentile thresholds.

    Since percentiles were computed on non-zero values:
    - DOWN: Gene is expressed (>0) but below q_lower (low expression among expressing cells)
    - UP: Gene is expressed above q_upper (high expression among expressing cells)

    Args:
        cell_expr: Expression values for one cell (dense array)
        gene_ids: Array of gene IDs
        q_lower: Lower percentile thresholds per gene (from non-zero values)
        q_upper: Upper percentile thresholds per gene (from non-zero values)
        valid_mask: Boolean mask for valid genes

    Returns:
        Tuple of (extreme_genes_list, n_up, n_down)
    """
    up_genes = []
    down_genes = []

    # Only consider valid genes
    valid_indices = np.where(valid_mask)[0]

    for idx in valid_indices:
        expr = cell_expr[idx]

        # Skip non-expressed genes
        if expr <= 0:
            continue

        gene_id = gene_ids[idx]

        # UP: above upper percentile (highly expressed)
        if expr > q_upper[idx]:
            up_genes.append(f"{gene_id}_UP")
        # DOWN: below lower percentile but expressed (lowly expressed)
        elif expr < q_lower[idx]:
            down_genes.append(f"{gene_id}_DOWN")

    # Combine: UP genes first (more informative), then DOWN genes
    extreme_genes = up_genes + down_genes

    return extreme_genes, len(up_genes), len(down_genes)


def create_ees_sentences_from_h5ad(
    X: sparse.spmatrix,
    gene_ids: np.ndarray,
    cell_ids: np.ndarray,
    celltypes: np.ndarray,
    percentiles_df: pd.DataFrame,
    sentences_file: Path,
    cell_ids_file: Path,
    min_tokens: int = 10,
    max_tokens: int = 5000
) -> dict:
    """
    Create EES sentence file from expression matrix.

    Args:
        X: Expression matrix (normalized)
        gene_ids: Array of gene IDs
        cell_ids: Array of cell IDs
        celltypes: Array of cell types
        percentiles_df: DataFrame with per-gene percentile thresholds
        sentences_file: Path to output sentence file
        cell_ids_file: Path to output cell IDs file
        min_tokens: Minimum tokens per cell to include
        max_tokens: Maximum tokens per cell (truncate if exceeded)

    Returns:
        Statistics dictionary
    """
    # Get percentile arrays
    q_lower = percentiles_df['q_lower'].values
    q_upper = percentiles_df['q_upper'].values
    valid_mask = ~np.isnan(q_lower)

    n_cells = X.shape[0]

    stats = {
        'total_cells': n_cells,
        'cells_included': 0,
        'cells_excluded_min_tokens': 0,
        'cells_excluded_no_celltype': 0,
        'total_genes': len(gene_ids),
        'valid_genes': int(valid_mask.sum()),
        'tokens_per_cell': [],
        'up_per_cell': [],
        'down_per_cell': [],
        'celltype_counts': defaultdict(int),
        'included_cell_ids': []
    }

    print(f"Extracting extreme genes for {n_cells} cells...")

    # Convert to CSR for efficient row access
    X_csr = X.tocsr() if sparse.issparse(X) else X

    with open(sentences_file, 'w') as f_sent, open(cell_ids_file, 'w') as f_ids:
        for cell_idx in tqdm(range(n_cells), desc="Processing cells"):
            # Get cell type
            celltype = celltypes[cell_idx]
            if pd.isna(celltype) or celltype == '' or str(celltype) == 'nan':
                stats['cells_excluded_no_celltype'] += 1
                continue

            # Get cell expression as dense array
            if sparse.issparse(X_csr):
                cell_expr = X_csr[cell_idx].toarray().flatten()
            else:
                cell_expr = X_csr[cell_idx]

            # Extract extreme genes using non-zero percentiles
            extreme_genes, n_up, n_down = extract_extreme_genes_nonzero(
                cell_expr, gene_ids, q_lower, q_upper, valid_mask
            )

            # Check minimum tokens
            if len(extreme_genes) < min_tokens:
                stats['cells_excluded_min_tokens'] += 1
                continue

            # Truncate if too many
            if len(extreme_genes) > max_tokens:
                extreme_genes = extreme_genes[:max_tokens]
                # Recount after truncation
                n_up = sum(1 for g in extreme_genes if g.endswith('_UP'))
                n_down = sum(1 for g in extreme_genes if g.endswith('_DOWN'))

            stats['tokens_per_cell'].append(len(extreme_genes))
            stats['up_per_cell'].append(n_up)
            stats['down_per_cell'].append(n_down)
            stats['celltype_counts'][str(celltype)] += 1
            stats['cells_included'] += 1

            # Write sentence
            f_sent.write(' '.join(extreme_genes) + '\n')

            # Write cell ID and track included cells
            cell_id = cell_ids[cell_idx]
            f_ids.write(f"{cell_id}\n")
            stats['included_cell_ids'].append(cell_id)

    # Compute summary statistics
    if stats['tokens_per_cell']:
        stats['avg_tokens'] = float(np.mean(stats['tokens_per_cell']))
        stats['std_tokens'] = float(np.std(stats['tokens_per_cell']))
        stats['min_tokens_actual'] = int(np.min(stats['tokens_per_cell']))
        stats['max_tokens_actual'] = int(np.max(stats['tokens_per_cell']))
        stats['avg_up'] = float(np.mean(stats['up_per_cell']))
        stats['avg_down'] = float(np.mean(stats['down_per_cell']))

    # Convert defaultdict to dict
    stats['celltype_counts'] = dict(stats['celltype_counts'])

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


def create_celltype_vocabulary(celltype_counts: dict, output_file: Path) -> dict:
    """
    Create cell type vocabulary file.

    Args:
        celltype_counts: Dictionary of celltype -> count
        output_file: Path to output vocabulary file

    Returns:
        Dictionary mapping celltype -> index
    """
    # Sort by frequency (most common first)
    sorted_celltypes = sorted(celltype_counts.items(), key=lambda x: -x[1])

    # Write vocabulary
    with open(output_file, 'w') as f:
        for celltype, count in sorted_celltypes:
            f.write(f"{celltype}\n")

    # Create mapping
    celltype2id = {ct: idx for idx, (ct, _) in enumerate(sorted_celltypes)}

    print(f"Created cell type vocabulary with {len(celltype2id)} classes")
    return celltype2id


def export_cell_metadata_simple(
    included_cell_ids: list,
    all_celltypes: np.ndarray,
    all_cell_ids: np.ndarray,
    output_file: Path
):
    """
    Export cell metadata CSV for training script compatibility.

    The training script expects a CSV with columns: cell_id, tissue

    Args:
        included_cell_ids: List of cell IDs that were included (in order)
        all_celltypes: Array of all cell types (parallel to all_cell_ids)
        all_cell_ids: Array of all cell IDs
        output_file: Path to output CSV
    """
    # Create mapping from cell_id to celltype
    id_to_celltype = dict(zip(all_cell_ids, all_celltypes))

    # Build metadata for included cells (in order they appear in sentences)
    rows = []
    for cell_id in included_cell_ids:
        celltype = id_to_celltype.get(cell_id, 'Unknown')
        rows.append({'cell_id': cell_id, 'tissue': str(celltype)})

    metadata = pd.DataFrame(rows)
    metadata.to_csv(output_file, index=False)
    print(f"Exported cell metadata for {len(metadata)} cells to {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Prepare EES data from scRNA-seq h5ad')
    parser.add_argument('--h5ad_file', type=str, required=True,
                        help='Path to h5ad file')
    parser.add_argument('--output_dir', type=str, default='.',
                        help='Output directory')
    parser.add_argument('--celltype_column', type=str, default='Celltype',
                        help='Column name for cell type in adata.obs')
    parser.add_argument('--lower_percentile', type=float, default=10.0,
                        help='Lower percentile threshold for non-zero values (default: 10)')
    parser.add_argument('--upper_percentile', type=float, default=90.0,
                        help='Upper percentile threshold for non-zero values (default: 90)')
    parser.add_argument('--min_expressing_cells', type=int, default=50,
                        help='Minimum cells expressing gene to include (default: 50)')
    parser.add_argument('--min_tokens', type=int, default=10,
                        help='Minimum tokens per cell to include (default: 10)')
    parser.add_argument('--max_tokens', type=int, default=5000,
                        help='Maximum tokens per cell (default: 5000)')
    parser.add_argument('--sentences_file', type=str, default='ees_sentences.txt',
                        help='Output sentences filename')
    parser.add_argument('--cell_ids_file', type=str, default='ees_cell_ids.txt',
                        help='Output cell IDs filename')
    parser.add_argument('--vocab_file', type=str, default='ees_vocab.txt',
                        help='Output vocabulary filename')
    parser.add_argument('--celltype_vocab_file', type=str, default='celltype_vocab.txt',
                        help='Output cell type vocabulary filename')
    parser.add_argument('--force_normalize', action='store_true',
                        help='Force normalization even if data appears normalized')
    parser.add_argument('--skip_normalize', action='store_true',
                        help='Skip normalization even if data appears to be raw counts')

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load h5ad file
    print(f"Loading h5ad file: {args.h5ad_file}")
    print("  (This may take a while for large files...)")
    adata = ad.read_h5ad(args.h5ad_file)
    print(f"  Shape: {adata.n_obs} cells × {adata.n_vars} genes")

    # Check celltype column exists
    if args.celltype_column not in adata.obs.columns:
        print(f"Error: Column '{args.celltype_column}' not found in adata.obs")
        print(f"Available columns: {list(adata.obs.columns)}")
        return

    # Print cell type distribution
    celltype_counts = adata.obs[args.celltype_column].value_counts()
    print(f"\nCell type distribution ({len(celltype_counts)} types):")
    print(celltype_counts.head(10))

    # Get expression matrix
    X = adata.X

    # Auto-detect normalization status
    print("\n" + "="*60)
    print("Checking data normalization status...")
    print("="*60)
    norm_status = detect_if_normalized(X)
    print(f"  Max value: {norm_status['max_value']:.2f}")
    print(f"  Mean (non-zero): {norm_status['mean_nonzero']:.2f}")
    print(f"  Is integer: {norm_status['is_integer']}")
    print(f"  Sparsity: {norm_status['sparsity']*100:.1f}%")
    print(f"  Detection: {norm_status.get('likely_type', 'unknown')} - {norm_status['reason']}")

    # Decide whether to normalize
    if args.force_normalize:
        print("\n  -> Force normalizing (--force_normalize flag)")
        X = normalize_counts(X)
    elif args.skip_normalize:
        print("\n  -> Skipping normalization (--skip_normalize flag)")
    elif not norm_status['is_normalized']:
        print("\n  -> Data appears to be raw counts, normalizing with log1p(CPM)...")
        X = normalize_counts(X)
    else:
        print(f"\n  -> Data appears to be {norm_status.get('likely_type', 'normalized')}, using as-is")

    # Compute percentiles on NON-ZERO values
    print("\n" + "="*60)
    print("Computing gene percentiles (non-zero values only)...")
    print("="*60)
    percentiles_df = compute_gene_percentiles_nonzero(
        X,
        adata.var_names.values,
        args.lower_percentile,
        args.upper_percentile,
        args.min_expressing_cells
    )

    # Save percentiles for reference
    percentiles_file = output_dir / 'gene_percentiles.csv'
    percentiles_df.to_csv(percentiles_file, index=False)
    print(f"\nSaved percentiles to {percentiles_file}")

    # Create EES sentences
    print("\n" + "="*60)
    print("Creating EES sentences...")
    print("="*60)
    sentences_file = output_dir / args.sentences_file
    cell_ids_file = output_dir / args.cell_ids_file

    sentence_stats = create_ees_sentences_from_h5ad(
        X,
        adata.var_names.values,
        adata.obs_names.values,
        adata.obs[args.celltype_column].values,
        percentiles_df,
        sentences_file,
        cell_ids_file,
        args.min_tokens,
        args.max_tokens
    )

    print(f"\nSentence Statistics:")
    print(f"  Total cells: {sentence_stats['total_cells']}")
    print(f"  Cells included: {sentence_stats['cells_included']}")
    print(f"  Cells excluded (min tokens): {sentence_stats['cells_excluded_min_tokens']}")
    print(f"  Cells excluded (no celltype): {sentence_stats['cells_excluded_no_celltype']}")
    if sentence_stats['tokens_per_cell']:
        print(f"  Tokens per cell: {sentence_stats['avg_tokens']:.1f} ± {sentence_stats['std_tokens']:.1f}")
        print(f"  Range: {sentence_stats['min_tokens_actual']} - {sentence_stats['max_tokens_actual']}")
        print(f"  Avg UP genes: {sentence_stats['avg_up']:.1f}")
        print(f"  Avg DOWN genes: {sentence_stats['avg_down']:.1f}")

    # Create cell type vocabulary
    celltype_vocab_file = output_dir / args.celltype_vocab_file
    celltype2id = create_celltype_vocabulary(sentence_stats['celltype_counts'], celltype_vocab_file)

    # Export cell metadata CSV for training script
    cell_metadata_file = output_dir / 'cell_metadata.csv'
    export_cell_metadata_simple(
        sentence_stats['included_cell_ids'],
        adata.obs[args.celltype_column].values,
        adata.obs_names.values,
        cell_metadata_file
    )

    # Build token vocabulary
    vocab_file = output_dir / args.vocab_file
    vocab_stats = build_vocabulary(sentences_file, vocab_file)
    print(f"\nVocabulary Statistics:")
    print(f"  Vocabulary size: {vocab_stats['vocab_size']}")
    print(f"  Unique gene tokens: {vocab_stats['unique_tokens']}")
    print(f"  UP tokens: {vocab_stats['up_tokens']}")
    print(f"  DOWN tokens: {vocab_stats['down_tokens']}")

    # Save all statistics
    # Remove large lists before saving
    stats_to_save = {k: v for k, v in sentence_stats.items()
                     if not isinstance(v, list)}
    stats_to_save['vocab_stats'] = vocab_stats
    stats_to_save['celltype_vocab'] = celltype2id
    stats_to_save['normalization'] = norm_status
    stats_to_save['args'] = vars(args)

    stats_file = output_dir / 'ees_scrnaseq_stats.json'
    with open(stats_file, 'w') as f:
        json.dump(stats_to_save, f, indent=2)
    print(f"\nSaved statistics to {stats_file}")

    print(f"\n{'='*60}")
    print("EES data preparation complete!")
    print(f"{'='*60}")
    print(f"  Sentences: {sentences_file}")
    print(f"  Cell IDs: {cell_ids_file}")
    print(f"  Cell Metadata: {cell_metadata_file}")
    print(f"  Token Vocabulary: {vocab_file}")
    print(f"  Cell Type Vocabulary: {celltype_vocab_file}")
    print(f"  Percentiles: {percentiles_file}")
    print(f"\nNext step: Train the model with:")
    print(f"  python scripts/train_ees_tissue_conditioned.py \\")
    print(f"      --sentences_file {sentences_file} \\")
    print(f"      --sample_ids_file {cell_ids_file} \\")
    print(f"      --tissue_file {cell_metadata_file} \\")
    print(f"      --vocab_file {vocab_file} \\")
    print(f"      --tissue_vocab_file {celltype_vocab_file} \\")
    print(f"      --output_dir ./output \\")
    print(f"      --model_size small \\")
    print(f"      --batch_size 8")


if __name__ == '__main__':
    main()
