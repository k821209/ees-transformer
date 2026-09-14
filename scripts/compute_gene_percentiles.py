#!/usr/bin/env python3
"""Compute per-gene non-zero percentile thresholds for EES tokenization.

Reuses helpers from prepare_ees_data_scrnaseq.py to ensure normalization /
percentile logic stays identical to the existing data prep pipeline.

Default 5/95 percentile is intended for pseudo-bulk tokenization: pooling
k=10 cells reduces dropout, so the per-gene expressed-cell distribution is
denser and the 10/90 thresholds let too many genes cross. Tighter cutoffs
keep the EES sentence length comparable to single-cell (~500 tokens) instead
of saturating at max_tokens.

Output schema matches data/gene_percentiles.csv:
    gene_id,q_lower,q_upper,expressing_cells,mean_expr_nonzero
"""

import argparse
import sys
from pathlib import Path

# Reuse existing implementations to keep semantics identical
sys.path.insert(0, str(Path(__file__).parent))
from prepare_ees_data_scrnaseq import (  # noqa: E402
    compute_gene_percentiles_nonzero,
    detect_if_normalized,
    normalize_counts,
)

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--h5ad', default='data/combined_quality40.h5ad')
    p.add_argument('--output', default='data/gene_percentiles_5_95.csv')
    p.add_argument('--lower', type=float, default=5.0)
    p.add_argument('--upper', type=float, default=95.0)
    p.add_argument('--min_expressing_cells', type=int, default=50)
    p.add_argument('--target_sum', type=float, default=1e4)
    p.add_argument('--force_normalize', action='store_true')
    p.add_argument('--skip_normalize', action='store_true')
    args = p.parse_args()

    print(f'Loading {args.h5ad} ...')
    adata = ad.read_h5ad(args.h5ad)
    print(f'  shape: {adata.shape}')

    X = adata.X if sparse.issparse(adata.X) else sparse.csr_matrix(adata.X)
    gene_ids = np.asarray(adata.var.index.values)

    if args.skip_normalize:
        print('--skip_normalize: using values as-is')
        X_norm = X
    elif args.force_normalize:
        print('--force_normalize: log1p(CPM) on raw counts')
        X_norm = normalize_counts(X, target_sum=args.target_sum)
    else:
        info = detect_if_normalized(X)
        print(f'  normalization detection: {info}')
        if info['is_normalized']:
            print('  data appears normalized; using as-is')
            X_norm = X
        else:
            print('  raw counts detected; applying log1p(CPM)')
            X_norm = normalize_counts(X, target_sum=args.target_sum)

    print(f'Computing percentiles {args.lower}/{args.upper} on non-zero values ...')
    df = compute_gene_percentiles_nonzero(
        X_norm,
        gene_ids,
        lower_percentile=args.lower,
        upper_percentile=args.upper,
        min_expressing_cells=args.min_expressing_cells,
    )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    valid = (~df['q_lower'].isna()).sum()
    print(f'Saved {args.output}: {len(df)} rows, {valid} with valid thresholds')


if __name__ == '__main__':
    main()
