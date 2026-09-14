#!/usr/bin/env python3
"""Build pseudo-bulk EES sentences with PB-intrinsic percentile thresholds.

Difference from build_pseudobulk_ees.py:
- Single-cell `gene_percentiles.csv` was inappropriate as threshold for PB
  normalized expression: sum-then-norm shifts PB values below single-cell
  q_lower for most genes → ~all tokens emitted as DOWN. (181k PB had only
  57k UP tokens vs 265M DOWN.)
- Fix: compute non-zero percentiles on the PB-sample distribution itself
  (cross-PB-sample for each gene). By definition then, ~5% of PBs emit UP
  and ~5% emit DOWN for each gene.
- Same seed in both passes makes PB generation deterministic, so we avoid
  storing the PB matrix between passes.
- Token truncation now shuffles UP+DOWN before cutting at max_tokens
  (previous version was UP-first, causing DOWN truncation bias).

Algorithm:
    Pass 1: generate PB normalized expression, accumulate sparse matrix
    Step  : per-gene non-zero percentile on the PB matrix
    Pass 2: re-emit EES tokens using PB-intrinsic thresholds, write outputs

Outputs:
    data/ees_sentences_pb.txt
    data/ees_cell_ids_pb.txt
    data/cell_metadata_pb.csv
    data/pseudobulk_manifest.csv
    data/gene_percentiles_pb.csv  (new: PB-intrinsic thresholds)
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
    return re.sub(r'[^A-Za-z0-9._-]+', '_', s).strip('_')


def iter_pseudobulks(
    groups: dict,
    X: sparse.csr_matrix,
    n_pools_div: int,
    k: int,
    target_sum: float,
    seed: int,
):
    """Yield (label, sf, pool_i, sampled_indices, norm_expr) for each PB.

    Deterministic given (groups dict iteration order, seed).
    """
    rng = np.random.default_rng(seed)
    for (label, sf), idx_list in sorted(groups.items()):
        idx_arr = np.array(idx_list, dtype=np.int64)
        g = len(idx_arr)
        n_pools = max(1, g // n_pools_div)
        k_eff = min(k, g)
        for pool_i in range(n_pools):
            sampled = rng.choice(idx_arr, size=k_eff, replace=False)
            pool_sum = np.asarray(X[sampled].sum(axis=0)).flatten()
            lib = pool_sum.sum()
            if lib <= 0:
                continue
            norm = np.log1p(pool_sum / lib * target_sum)
            yield label, sf, pool_i, sampled, norm


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--h5ad', default='data/combined_quality40.h5ad')
    p.add_argument('--raw_metadata', default='data/combined_quality40_metadata.csv.gz')
    p.add_argument('--clean_metadata', default='data/cell_metadata_clean.csv')
    p.add_argument('--output_sentences', default='data/ees_sentences_pb.txt')
    p.add_argument('--output_cell_ids', default='data/ees_cell_ids_pb.txt')
    p.add_argument('--output_metadata', default='data/cell_metadata_pb.csv')
    p.add_argument('--output_manifest', default='data/pseudobulk_manifest.csv')
    p.add_argument('--output_percentiles', default='data/gene_percentiles_pb.csv')
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--n_pools_div', type=int, default=2)
    p.add_argument('--target_sum', type=float, default=1e4)
    p.add_argument('--lower', type=float, default=5.0)
    p.add_argument('--upper', type=float, default=95.0)
    p.add_argument('--min_expressing_pbs', type=int, default=50,
                   help='min PBs expressing a gene to compute thresholds')
    p.add_argument('--min_tokens', type=int, default=10)
    p.add_argument('--max_tokens', type=int, default=2048)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--use_raw', action='store_true',
                   help='read counts from adata.raw.X instead of adata.X. Required for a '
                        'scale-consistent corpus: .X is raw counts in only 2 of the 10 '
                        'source files. Defaults off so the original corpus stays reproducible.')
    args = p.parse_args()

    print(f'Loading {args.h5ad} ...')
    adata = ad.read_h5ad(args.h5ad)
    n_cells_h, n_genes = adata.shape
    print(f'  shape: {n_cells_h:,} cells x {n_genes:,} genes')

    # `.X` in combined_quality40.h5ad is NOT on one scale: two of the ten source
    # files (CRA002977_1, SRP253497) hold raw integer counts while the other
    # eight hold log-normalized values. Summing those mixes scales across the
    # corpus, and since a pseudo-bulk is always drawn from a single source file,
    # the resulting UP/DOWN calls partly track the study rather than biology
    # (measured on the .X corpus: UP:DOWN 0.216 in the two count files vs 1.221
    # in the eight normalized ones). `.raw.X` holds true counts for all ten, in
    # the same gene order as `.var` (verified: identical nonzero support per
    # cell, corr(log1p(raw), X) = 0.994-0.997 on the normalized files).
    if args.use_raw:
        if adata.raw is None:
            raise SystemExit('--use_raw was given but this h5ad has no .raw')
        if adata.raw.shape != adata.shape:
            raise SystemExit(f'.raw shape {adata.raw.shape} != .X shape {adata.shape}')
        X = adata.raw.X
        print('  expression source: adata.raw.X (raw counts, uniform across studies)')
    else:
        X = adata.X
        print('  expression source: adata.X (WARNING: mixed scales across source files)')
    if not sparse.issparse(X):
        X = sparse.csr_matrix(X)
    else:
        X = X.tocsr()
    gene_ids = np.asarray(adata.var.index.values, dtype=object)
    h5_cell_ids = np.asarray(adata.obs.index.values, dtype=object)
    cell_to_row = {cid: i for i, cid in enumerate(h5_cell_ids)}

    # Log the per-source-file scale so every run records which regime it used.
    if 'source_file' in adata.obs.columns:
        sf_col = np.asarray(adata.obs['source_file'].astype(str).values)
        print('  per-source-file scale check:')
        for s in sorted(set(sf_col)):
            probe = np.flatnonzero(sf_col == s)[:100]
            d = X[probe].data
            if d.size == 0:
                continue
            print(f'    {s:<16} min={d.min():>9.4f} max={d.max():>9.2f} '
                  f'integer={bool(np.allclose(d, np.round(d)))}')

    # Cleaned labels and source_file mapping
    print(f'Loading {args.clean_metadata} ...')
    clean_label = {}
    with open(args.clean_metadata, newline='') as f:
        reader = csv.reader(f); next(reader)
        for cid, label in reader:
            clean_label[cid] = label
    print(f'  cleaned cells: {len(clean_label):,}')

    print(f'Loading {args.raw_metadata} ...')
    sf_of = {}
    with gzip.open(args.raw_metadata, 'rt') as f:
        reader = csv.reader(f); next(reader)
        for row in reader:
            sf_of[row[0]] = row[14]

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

    # ============== PASS 1: build PB expression matrix (sparse) =============
    print()
    print('=== Pass 1: generate PB normalized expression matrix ===')
    rows = []; cols = []; vals = []
    n_pb_expected = sum(max(1, len(v) // args.n_pools_div) for v in groups.values())
    pbar = tqdm(total=n_pb_expected, desc='PB rows')
    n_pb = 0
    for label, sf, pool_i, sampled, norm in iter_pseudobulks(
        groups, X, args.n_pools_div, args.k, args.target_sum, args.seed
    ):
        nz = np.where(norm > 0)[0]
        if len(nz) == 0:
            continue
        rows.append(np.full(len(nz), n_pb, dtype=np.int32))
        cols.append(nz.astype(np.int32))
        vals.append(norm[nz].astype(np.float32))
        n_pb += 1
        pbar.update(1)
    pbar.close()

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    pb_matrix = sparse.csr_matrix(
        (vals, (rows, cols)), shape=(n_pb, n_genes), dtype=np.float32
    )
    del rows, cols, vals
    nz_total = pb_matrix.nnz
    print(f'  PB matrix: {n_pb:,} x {n_genes:,}, nnz={nz_total:,} '
          f'({nz_total/(n_pb*n_genes)*100:.1f}% density)')
    print(f'  RAM est (CSR float32): {(nz_total * (4+4) + (n_pb+1)*4) / 1e9:.1f} GB')

    # ============== Per-gene non-zero percentile across PB samples =========
    print()
    print(f'=== Computing per-gene PB-intrinsic percentile '
          f'({args.lower}/{args.upper}) ===')
    pb_csc = pb_matrix.tocsc()
    q_lower = np.full(n_genes, np.nan, dtype=np.float32)
    q_upper = np.full(n_genes, np.nan, dtype=np.float32)
    expressing_pbs = np.zeros(n_genes, dtype=np.int32)
    mean_expr = np.full(n_genes, np.nan, dtype=np.float32)

    indptr = pb_csc.indptr
    data = pb_csc.data
    for g in tqdm(range(n_genes), desc='per-gene quantile'):
        col_data = data[indptr[g]:indptr[g + 1]]
        expressing_pbs[g] = len(col_data)
        if expressing_pbs[g] >= args.min_expressing_pbs:
            q_lower[g] = np.percentile(col_data, args.lower)
            q_upper[g] = np.percentile(col_data, args.upper)
            mean_expr[g] = col_data.mean()

    valid = ~np.isnan(q_lower) & ~np.isnan(q_upper)
    print(f'  valid genes (>= {args.min_expressing_pbs} PBs): '
          f'{valid.sum():,} / {n_genes:,}')
    print(f'  q_lower range: '
          f'{np.nanmin(q_lower):.3f} - {np.nanmax(q_lower):.3f}')
    print(f'  q_upper range: '
          f'{np.nanmin(q_upper):.3f} - {np.nanmax(q_upper):.3f}')

    # Save percentile table
    Path(args.output_percentiles).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        'gene_id': gene_ids,
        'q_lower': q_lower,
        'q_upper': q_upper,
        'expressing_pbs': expressing_pbs,
        'mean_expr_nonzero': mean_expr,
    }).to_csv(args.output_percentiles, index=False)
    print(f'  wrote {args.output_percentiles}')

    # ============== PASS 2: emit EES tokens with PB-intrinsic threshold ====
    print()
    print('=== Pass 2: emit EES tokens ===')
    valid_idx = np.where(valid)[0]
    valid_gene_ids = gene_ids[valid].astype(str)
    up_tokens_all = np.array([f'{g}_UP' for g in valid_gene_ids], dtype=object)
    down_tokens_all = np.array([f'{g}_DOWN' for g in valid_gene_ids], dtype=object)
    q_lower_v = q_lower[valid]
    q_upper_v = q_upper[valid]

    f_sent = open(args.output_sentences, 'w')
    f_ids = open(args.output_cell_ids, 'w')
    f_meta = open(args.output_metadata, 'w', newline='')
    f_man = open(args.output_manifest, 'w', newline='')
    w_meta = csv.writer(f_meta); w_meta.writerow(['cell_id', 'tissue'])
    w_man = csv.writer(f_man); w_man.writerow(['pseudobulk_id', 'cell_index_in_h5ad'])

    n_written = 0
    n_skipped_min = 0
    truncated = 0
    up_per = []; down_per = []
    rng_shuffle = np.random.default_rng(args.seed + 1)  # different stream

    for label, sf, pool_i, sampled, norm in tqdm(
        iter_pseudobulks(groups, X, args.n_pools_div, args.k,
                         args.target_sum, args.seed),
        total=n_pb_expected,
        desc='emit',
    ):
        v_norm = norm[valid_idx]
        expressed = v_norm > 0
        up_mask = expressed & (v_norm > q_upper_v)
        down_mask = expressed & (v_norm < q_lower_v)
        up = up_tokens_all[up_mask]
        down = down_tokens_all[down_mask]
        n_up_pb = len(up); n_down_pb = len(down)

        if n_up_pb + n_down_pb < args.min_tokens:
            n_skipped_min += 1
            continue

        # Shuffle UP+DOWN together BEFORE truncation -> no UP/DOWN selection bias
        tokens = np.concatenate([up, down])
        rng_shuffle.shuffle(tokens)
        if len(tokens) > args.max_tokens:
            tokens = tokens[:args.max_tokens]
            truncated += 1

        # Track actual UP/DOWN ratio after truncation
        u_kept = int(sum(1 for t in tokens if t.endswith('_UP')))
        d_kept = len(tokens) - u_kept
        up_per.append(u_kept); down_per.append(d_kept)

        pb_id = f'PB_{safe_token(label)}_{safe_token(sf)}_{pool_i:06d}'
        f_sent.write(' '.join(tokens) + '\n')
        f_ids.write(pb_id + '\n')
        w_meta.writerow([pb_id, label])
        for ci in sampled:
            w_man.writerow([pb_id, int(ci)])
        n_written += 1

    f_sent.close(); f_ids.close(); f_meta.close(); f_man.close()

    up_per = np.array(up_per); down_per = np.array(down_per)
    total = up_per + down_per
    print()
    print('=== Summary ===')
    print(f'  PBs generated     : {n_pb:,}')
    print(f'  PBs written       : {n_written:,}')
    print(f'  Skipped (<min_tok): {n_skipped_min:,}')
    print(f'  Truncated         : {truncated:,} ({truncated/max(1,n_written)*100:.1f}%)')
    if len(total):
        print(f'  Tokens/PB         : mean={total.mean():.0f}, '
              f'median={int(np.median(total))}, '
              f'p10={int(np.percentile(total,10))}, '
              f'p90={int(np.percentile(total,90))}')
        print(f'  UP/PB             : mean={up_per.mean():.1f}, '
              f'median={int(np.median(up_per))}')
        print(f'  DOWN/PB           : mean={down_per.mean():.1f}, '
              f'median={int(np.median(down_per))}')
        print(f'  Total UP / DOWN   : {up_per.sum():,} / {down_per.sum():,} '
              f'(ratio {up_per.sum()/max(1,down_per.sum()):.2f})')


if __name__ == '__main__':
    main()
