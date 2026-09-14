#!/usr/bin/env python3
"""Build pseudo-bulk EES sentences from cleaned single-cell data.

Strategy: random k-cell pooling within (cleaned_label, source_file) groups.
- Pool k=10 cells without replacement per pseudo-bulk.
- Group by (label, source_file) to keep biological coherence and avoid mixing
  batch effects across studies.
- Each cell appears on average ~K * (n_pools / group_size) = ~5 times
  (n_pools = group_size // 2).
- Sum raw counts of pooled cells, log1p(CPM) normalize, then compare per-gene
  expression to the existing gene_percentiles.csv thresholds (computed on the
  full dataset) to emit `<gene>_UP` / `<gene>_DOWN` tokens.

Inputs:
    data/combined_quality40.h5ad         -- raw counts (cells x genes)
    data/combined_quality40_metadata.csv.gz -- has source_file column
    data/cell_metadata_clean.csv         -- kept cells with cleaned label
    data/gene_percentiles.csv            -- per-gene q_lower / q_upper

Outputs:
    data/ees_sentences_pb.txt            -- one pseudo-bulk EES sentence per line
    data/ees_cell_ids_pb.txt             -- synthetic IDs (PB_<label>_<sf>_<i>)
    data/cell_metadata_pb.csv            -- cell_id,tissue mapping
    data/pseudobulk_manifest.csv         -- audit trail (which cells went into each PB)
"""

import argparse
import csv
import gzip
import re
from collections import defaultdict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from tqdm import tqdm


def safe_token(s: str) -> str:
    """Make a string filesystem/ID-safe."""
    return re.sub(r'[^A-Za-z0-9._-]+', '_', s).strip('_')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--h5ad', default='data/combined_quality40.h5ad')
    p.add_argument('--raw_metadata', default='data/combined_quality40_metadata.csv.gz')
    p.add_argument('--clean_metadata', default='data/cell_metadata_clean.csv')
    p.add_argument('--percentiles', default='data/gene_percentiles.csv')
    p.add_argument('--output_sentences', default='data/ees_sentences_pb.txt')
    p.add_argument('--output_cell_ids', default='data/ees_cell_ids_pb.txt')
    p.add_argument('--output_metadata', default='data/cell_metadata_pb.csv')
    p.add_argument('--output_manifest', default='data/pseudobulk_manifest.csv')
    p.add_argument('--k', type=int, default=10, help='cells per pseudo-bulk')
    p.add_argument('--n_pools_div', type=int, default=2,
                   help='n_pools_per_group = max(1, group_size // n_pools_div)')
    p.add_argument('--target_sum', type=float, default=1e4)
    p.add_argument('--min_tokens', type=int, default=10)
    p.add_argument('--max_tokens', type=int, default=2048)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)

    # ---------- load h5ad (raw counts) ----------
    print(f'Loading {args.h5ad} ...')
    adata = ad.read_h5ad(args.h5ad)
    n_cells, n_genes = adata.shape
    print(f'  shape: {n_cells:,} cells x {n_genes:,} genes')

    X = adata.X
    if not sparse.issparse(X):
        X = sparse.csr_matrix(X)
    else:
        X = X.tocsr()
    gene_ids = np.asarray(adata.var.index.values, dtype=object)
    cell_ids = np.asarray(adata.obs.index.values, dtype=object)
    cell_to_row = {cid: i for i, cid in enumerate(cell_ids)}

    # ---------- load percentile thresholds ----------
    print(f'Loading {args.percentiles} ...')
    perc = pd.read_csv(args.percentiles).set_index('gene_id')
    q_lower = np.full(n_genes, np.nan)
    q_upper = np.full(n_genes, np.nan)
    for i, g in enumerate(gene_ids):
        if g in perc.index:
            q_lower[i] = perc.at[g, 'q_lower']
            q_upper[i] = perc.at[g, 'q_upper']
    valid_mask = ~np.isnan(q_lower) & ~np.isnan(q_upper)
    valid_idx = np.where(valid_mask)[0]
    print(f'  valid genes (with thresholds): {valid_mask.sum():,} / {n_genes:,}')

    # Pre-build UP/DOWN token strings for valid genes for fast assembly
    valid_gene_ids = gene_ids[valid_mask].astype(str)
    up_tokens_all = np.array([f'{g}_UP' for g in valid_gene_ids], dtype=object)
    down_tokens_all = np.array([f'{g}_DOWN' for g in valid_gene_ids], dtype=object)
    q_lower_v = q_lower[valid_mask]
    q_upper_v = q_upper[valid_mask]

    # ---------- load cleaned labels ----------
    print(f'Loading {args.clean_metadata} ...')
    clean_label = {}
    with open(args.clean_metadata, newline='') as f:
        reader = csv.reader(f); next(reader)
        for cid, label in reader:
            clean_label[cid] = label
    print(f'  cleaned cells: {len(clean_label):,}')

    # ---------- load source_file for each cell ----------
    print(f'Loading {args.raw_metadata} ...')
    sf_of = {}
    with gzip.open(args.raw_metadata, 'rt') as f:
        reader = csv.reader(f); next(reader)
        for row in reader:
            sf_of[row[0]] = row[14]

    # ---------- build groups ----------
    groups = defaultdict(list)
    missing = 0
    for cid, label in clean_label.items():
        sf = sf_of.get(cid)
        ridx = cell_to_row.get(cid)
        if ridx is None or sf is None:
            missing += 1
            continue
        groups[(label, sf)].append(ridx)
    print(f'  groups: {len(groups)}, missing-from-h5ad: {missing}')

    # ---------- generate pseudo-bulks ----------
    Path(args.output_sentences).parent.mkdir(parents=True, exist_ok=True)

    f_sent = open(args.output_sentences, 'w')
    f_ids = open(args.output_cell_ids, 'w')
    f_meta = open(args.output_metadata, 'w', newline='')
    f_man = open(args.output_manifest, 'w', newline='')
    w_meta = csv.writer(f_meta); w_meta.writerow(['cell_id', 'tissue'])
    w_man = csv.writer(f_man); w_man.writerow(['pseudobulk_id', 'cell_index_in_h5ad'])

    n_pb = 0
    n_skipped_min = 0
    truncated = 0
    pool_sizes = []

    # Iterate groups in deterministic order (sorted) for reproducibility
    for (label, sf), idx_list in tqdm(sorted(groups.items()),
                                      desc='pseudo-bulks',
                                      total=len(groups)):
        idx_arr = np.array(idx_list, dtype=np.int64)
        g = len(idx_arr)
        n_pools = max(1, g // args.n_pools_div)
        k_eff = min(args.k, g)

        for pool_i in range(n_pools):
            sampled = rng.choice(idx_arr, size=k_eff, replace=False)

            # Sum raw counts (sparse). Result shape (n_genes,)
            pool_sum = np.asarray(X[sampled].sum(axis=0)).flatten()
            lib = pool_sum.sum()
            if lib <= 0:
                continue

            # log1p(CPM-like) normalize
            norm = np.log1p(pool_sum / lib * args.target_sum)

            # Extract tokens (vectorized)
            v_norm = norm[valid_idx]
            expressed = v_norm > 0
            up_mask = expressed & (v_norm > q_upper_v)
            down_mask = expressed & (v_norm < q_lower_v)

            up = up_tokens_all[up_mask]
            down = down_tokens_all[down_mask]
            tokens = list(up) + list(down)

            if len(tokens) < args.min_tokens:
                n_skipped_min += 1
                continue
            if len(tokens) > args.max_tokens:
                tokens = tokens[:args.max_tokens]
                truncated += 1

            pb_id = f'PB_{safe_token(label)}_{safe_token(sf)}_{pool_i:06d}'
            f_sent.write(' '.join(tokens) + '\n')
            f_ids.write(pb_id + '\n')
            w_meta.writerow([pb_id, label])
            for ci in sampled:
                w_man.writerow([pb_id, int(ci)])

            n_pb += 1
            pool_sizes.append(len(tokens))

    f_sent.close(); f_ids.close(); f_meta.close(); f_man.close()

    # ---------- summary ----------
    sizes = np.array(pool_sizes) if pool_sizes else np.array([0])
    print()
    print('=== Summary ===')
    print(f'  pseudo-bulks generated:      {n_pb:,}')
    print(f'  skipped (too few tokens):    {n_skipped_min:,}')
    print(f'  truncated to max_tokens:     {truncated:,}')
    print(f'  tokens / PB: mean={sizes.mean():.1f}, '
          f'median={int(np.median(sizes))}, p10={int(np.percentile(sizes,10))}, '
          f'p90={int(np.percentile(sizes,90))}, max={sizes.max()}')
    print(f'  cell-appearance avg: {n_pb * args.k / max(1,len(clean_label)):.2f}x')
    print()
    print('=== Output ===')
    print(f'  {args.output_sentences}')
    print(f'  {args.output_cell_ids}')
    print(f'  {args.output_metadata}')
    print(f'  {args.output_manifest}')


if __name__ == '__main__':
    main()
