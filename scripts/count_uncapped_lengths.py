#!/usr/bin/env python3
"""Count how long each EES sentence WOULD be with no 2,048-token cap.

The stored corpus cannot answer this: the tokens past the cap were dropped when
it was written, so every truncated pseudo-bulk reads back as exactly 2,048. To
find out what the cap discards, the pseudo-bulks have to be rebuilt and the
tokens counted before any truncation.

This mirrors build_pseudobulk_ees_v2.py exactly — same grouping key, same seed,
same k, same raw.X source, same log1p-CPM(1e4) — and reuses the PB-intrinsic
thresholds already computed for the raw-count rebuild, so the pseudo-bulks are
the identical objects. It only counts; no sentences are written.

Output: /tmp/len_uncapped.npy  (int32, one entry per pseudo-bulk, corpus order)
        /tmp/len_uncapped_ids.txt
"""
from __future__ import annotations

import collections
import csv
import gzip
import re

import anndata as ad
import numpy as np
from scipy import sparse

H5AD = "data/combined_quality40.h5ad"
RAW_META = "data/combined_quality40_metadata.csv.gz"
CLEAN_META = "data/cell_metadata_clean.csv"
PCT = "data/raw_rebuild/gene_percentiles_pb.csv"
K, N_POOLS_DIV, TARGET_SUM, SEED, MIN_EXPR = 10, 2, 1e4, 42, 50


def safe_token(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


print("loading h5ad ...", flush=True)
adata = ad.read_h5ad(H5AD)
X = adata.raw.X
X = X.tocsr() if sparse.issparse(X) else sparse.csr_matrix(X)
gene_ids = np.asarray(adata.var.index.values, dtype=object)
cell_to_row = {c: i for i, c in enumerate(adata.obs.index.values)}
print(f"  {X.shape[0]:,} x {X.shape[1]:,} from raw.X", flush=True)

clean = {}
with open(CLEAN_META, newline="") as fh:
    rd = csv.reader(fh); next(rd)
    for cid, lab in rd:
        clean[cid] = lab
sf_of = {}
with gzip.open(RAW_META, "rt") as fh:
    rd = csv.reader(fh); next(rd)
    for row in rd:
        sf_of[row[0]] = row[14]

groups = collections.defaultdict(list)
for cid, lab in clean.items():
    sf, r = sf_of.get(cid), cell_to_row.get(cid)
    if sf is not None and r is not None:
        groups[(lab, sf)].append(r)
print(f"  {len(groups)} groups", flush=True)

q_lo = np.full(len(gene_ids), np.nan, np.float32)
q_hi = np.full(len(gene_ids), np.nan, np.float32)
expressing = np.zeros(len(gene_ids), np.int64)
with open(PCT, newline="") as fh:
    for i, r in enumerate(csv.DictReader(fh)):
        expressing[i] = int(float(r["expressing_pbs"]))
        if r["q_lower"] not in ("", "nan"):
            q_lo[i] = float(r["q_lower"]); q_hi[i] = float(r["q_upper"])
valid = (expressing >= MIN_EXPR) & ~np.isnan(q_lo) & ~np.isnan(q_hi)
vi = np.flatnonzero(valid)
q_lo_v, q_hi_v = q_lo[valid], q_hi[valid]
print(f"  {valid.sum():,} genes carry thresholds", flush=True)

rng = np.random.default_rng(SEED)
lens, ids = [], []
for (lab, sf), idx_list in sorted(groups.items()):
    idx = np.array(idx_list, dtype=np.int64)
    n_pools = max(1, len(idx) // N_POOLS_DIV)
    k_eff = min(K, len(idx))
    for pool_i in range(n_pools):
        sampled = rng.choice(idx, size=k_eff, replace=False)
        pool = np.asarray(X[sampled].sum(axis=0)).ravel()
        lib = pool.sum()
        if lib <= 0:
            continue
        v = np.log1p(pool / lib * TARGET_SUM)[vi]
        expressed = v > 0
        n = int((expressed & (v > q_hi_v)).sum() + (expressed & (v < q_lo_v)).sum())
        lens.append(n)
        ids.append(f"PB_{safe_token(lab)}_{safe_token(sf)}_{pool_i:06d}")
    if len(lens) % 20000 < n_pools:
        print(f"  {len(lens):,} pseudo-bulks", flush=True)

L = np.asarray(lens, dtype=np.int32)
np.save("/tmp/len_uncapped.npy", L)
open("/tmp/len_uncapped_ids.txt", "w").write("\n".join(ids) + "\n")
print(f"\nwrote {len(L):,} uncapped lengths")
print("  mean %.0f  median %d  p90 %d  p99 %d  max %d"
      % (L.mean(), np.median(L), np.percentile(L, 90), np.percentile(L, 99), L.max()))
print("  would exceed 2,048 : %.2f%%" % (100 * (L > 2048).mean()))
print("  would exceed 1,024 : %.2f%%" % (100 * (L > 1024).mean()))
