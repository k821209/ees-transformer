#!/usr/bin/env python3
"""Build an EES corpus from cells the Run 3 model never saw during training.

Why this exists
---------------
The reported 99.98% comes from a plain random split over pseudo-bulks
(`torch.utils.data.random_split` in src/data/ees_dataset_tissue.py). A cell is
pooled into ~5 pseudo-bulks, so every test pseudo-bulk shares cells with
training pseudo-bulks (measured: 18,166/18,166, mean 9.82 of 10 cells). That
number therefore measures generalisation to new *combinations of seen cells*.

This script builds the strict complement: pseudo-bulks assembled ONLY from
cells that appear in no training pseudo-bulk under the recorded seed (42), so
the model has never seen any cell in them. Pools are disjoint, so the held-out
pseudo-bulks are also independent of one another.

Every preprocessing step below mirrors scripts/build_pseudobulk_ees_v2.py
(grouping key, log1p-CPM(1e4), PB-intrinsic thresholds, min/max token rules,
shuffle-before-truncate) so the only difference from the training corpus is
which cells go in.

Outputs (in --output_dir):
  heldout_sentences.txt   one EES sentence per held-out pseudo-bulk
  heldout_cell_ids.txt    matching pseudo-bulk ids
  heldout_metadata.csv    cell_id,tissue
  heldout_manifest.csv    pseudobulk_id,cell_index_in_h5ad  (audit trail)
  heldout_summary.json    counts, per-cell-type coverage, caveats
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import re
from pathlib import Path

import numpy as np


def safe_token(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def read_raw_rows(h5ad_path: str, rows):
    """Pull `rows` out of /raw/X as a CSR matrix, without loading the whole file.

    `.X` in combined_quality40.h5ad is raw counts in only 2 of the 10 source
    files; the other 8 hold log-normalized values. `/raw/X` holds true counts
    for all ten in the same gene order as `/var` (raw/var carries a positional
    index rather than gene names, so the correspondence was verified against
    `.X`: identical nonzero support per cell, and corr(log1p(raw), X) =
    0.994-0.997 on the normalized files).

    Backed-mode `adata.raw[idx].X` returns an object-dtype array that scipy
    refuses, so the CSR slabs are read directly.
    """
    import h5py
    import scipy.sparse as sp

    rows = np.asarray(sorted(rows), dtype=np.int64)
    with h5py.File(h5ad_path, "r") as f:
        g = f["raw/X"]
        if dict(g.attrs).get("encoding-type") != "csr_matrix":
            raise SystemExit("raw/X is not CSR; this reader assumes CSR layout")
        n_genes = int(dict(g.attrs)["shape"][1])
        indptr = g["indptr"][:]
        data_ds, idx_ds = g["data"], g["indices"]
        data_parts, idx_parts, out_indptr = [], [], [0]
        for r in rows:
            s, e = int(indptr[r]), int(indptr[r + 1])
            data_parts.append(data_ds[s:e])
            idx_parts.append(idx_ds[s:e])
            out_indptr.append(out_indptr[-1] + (e - s))
    X = sp.csr_matrix(
        (np.concatenate(data_parts) if data_parts else np.zeros(0),
         np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=np.int64),
         np.asarray(out_indptr, dtype=np.int64)),
        shape=(len(rows), n_genes),
    )
    return X, {int(c): i for i, c in enumerate(rows)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--h5ad", default="data/combined_quality40.h5ad")
    p.add_argument("--raw_metadata", default="data/combined_quality40_metadata.csv.gz")
    p.add_argument("--clean_metadata", default="data/cell_metadata_clean.csv")
    p.add_argument("--percentiles", default="data/gene_percentiles_pb.csv")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--target_sum", type=float, default=1e4)
    p.add_argument("--min_expressing_pbs", type=int, default=50)
    p.add_argument("--min_tokens", type=int, default=10)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42,
                   help="seed of the ORIGINAL split; must match training")
    p.add_argument("--pool_seed", type=int, default=1234,
                   help="seed for drawing held-out pools (independent of the split)")
    p.add_argument("--train_split", type=float, default=0.8)
    p.add_argument("--val_split", type=float, default=0.1)
    p.add_argument("--use_raw", action="store_true",
                   help="read counts from /raw/X instead of .X. Must match how the training "
                        "corpus was built: .X is raw counts in only 2 of the 10 source files. "
                        "Defaults off so the original held-out evaluation stays reproducible.")
    return p.parse_args()


def train_seen_cells(data_dir: Path, seed: int, train_split: float, val_split: float):
    """Cell row indices that appear in at least one TRAINING pseudo-bulk."""
    import torch

    ids = [l.strip() for l in open(data_dir / "ees_cell_ids_pb.txt")]
    n = len(ids)
    n_tr = int(n * train_split)
    n_va = int(n * val_split)
    n_te = n - n_tr - n_va
    g = torch.Generator().manual_seed(seed)
    tr, va, te = torch.utils.data.random_split(range(n), [n_tr, n_va, n_te], generator=g)

    pb2cells = collections.defaultdict(list)
    with open(data_dir / "pseudobulk_manifest.csv") as fh:
        for r in csv.DictReader(fh):
            pb2cells[r["pseudobulk_id"]].append(int(r["cell_index_in_h5ad"]))

    seen = set()
    for i in tr.indices:
        seen.update(pb2cells[ids[i]])
    pooled = set()
    for v in pb2cells.values():
        pooled.update(v)
    return seen, pooled, (len(tr), len(va), len(te))


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("[1/6] reproducing the recorded split ...", flush=True)
    seen, pooled, sizes = train_seen_cells(
        data_dir, args.seed, args.train_split, args.val_split)
    unseen = pooled - seen
    print(f"      split train/val/test = {sizes}", flush=True)
    print(f"      pooled cells={len(pooled):,}  seen in training={len(seen):,}"
          f"  never seen={len(unseen):,} ({100*len(unseen)/len(pooled):.2f}%)", flush=True)

    print("[2/6] loading the h5ad (backed) + rebuilding the grouping key ...", flush=True)
    import anndata as ad
    adata = ad.read_h5ad(args.h5ad, backed="r")
    gene_ids = np.asarray(adata.var.index.values, dtype=object)
    h5_cell_ids = np.asarray(adata.obs.index.values, dtype=object)
    cell_to_row = {cid: i for i, cid in enumerate(h5_cell_ids)}
    print(f"      matrix {adata.shape[0]:,} x {adata.shape[1]:,}", flush=True)

    clean_label = {}
    with open(args.clean_metadata, newline="") as fh:
        rd = csv.reader(fh); next(rd)
        for cid, label in rd:
            clean_label[cid] = label
    sf_of = {}
    with gzip.open(args.raw_metadata, "rt") as fh:
        rd = csv.reader(fh); next(rd)
        for row in rd:
            sf_of[row[0]] = row[14]

    groups = collections.defaultdict(list)      # (label, source_file) -> [row idx]
    for cid, label in clean_label.items():
        sf = sf_of.get(cid)
        ridx = cell_to_row.get(cid)
        if ridx is None or sf is None:
            continue
        if ridx in unseen:
            groups[(label, sf)].append(ridx)
    print(f"      groups with >=1 unseen cell: {len(groups)}", flush=True)

    print("[3/6] drawing disjoint held-out pools ...", flush=True)
    rng = np.random.default_rng(args.pool_seed)
    pools, too_small = [], {}
    for (label, sf), cells in sorted(groups.items()):
        cells = np.array(sorted(cells))
        rng.shuffle(cells)
        n_pools = len(cells) // args.k
        if n_pools == 0:
            too_small[f"{label}|{sf}"] = len(cells)
            continue
        for i in range(n_pools):
            chunk = cells[i * args.k:(i + 1) * args.k]
            pools.append((f"HO_{safe_token(label)}_{safe_token(sf)}_{i:06d}",
                          label, chunk))
    per_ct = collections.Counter(ct for _, ct, _ in pools)
    print(f"      {len(pools):,} pools over {len(per_ct)} cell types", flush=True)

    print("[4/6] loading PB-intrinsic thresholds ...", flush=True)
    q_lower = np.full(len(gene_ids), np.nan, dtype=np.float32)
    q_upper = np.full(len(gene_ids), np.nan, dtype=np.float32)
    expressing = np.zeros(len(gene_ids), dtype=np.int64)
    gcol = {}
    with open(args.percentiles, newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            gcol[r["gene_id"]] = i
            expressing[i] = int(float(r["expressing_pbs"]))
            if r["q_lower"] not in ("", "nan"):
                q_lower[i] = float(r["q_lower"])
                q_upper[i] = float(r["q_upper"])
    order_ok = all(gene_ids[i] == g for g, i in list(gcol.items())[:1000])
    if not order_ok:
        raise SystemExit("gene order in the percentile table does not match the h5ad")
    valid = (expressing >= args.min_expressing_pbs) & ~np.isnan(q_lower) & ~np.isnan(q_upper)
    valid_idx = np.flatnonzero(valid)
    up_tokens_all = np.array([f"{g}_UP" for g in gene_ids[valid].astype(str)], dtype=object)
    down_tokens_all = np.array([f"{g}_DOWN" for g in gene_ids[valid].astype(str)], dtype=object)
    q_lower_v, q_upper_v = q_lower[valid], q_upper[valid]
    print(f"      {valid.sum():,} of {len(gene_ids):,} genes carry thresholds", flush=True)

    print("[5/6] reading counts for the pooled cells ...", flush=True)
    needed = sorted({int(c) for _, _, cs in pools for c in cs})
    import scipy.sparse as sp
    if args.use_raw:
        X, pos = read_raw_rows(args.h5ad, needed)
        print(f"      loaded {X.shape[0]:,} cells from raw/X (counts, uniform across studies)",
              flush=True)
    else:
        pos = {c: i for i, c in enumerate(needed)}
        X = adata[needed].to_memory().X
        X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(X)
        print(f"      loaded {X.shape[0]:,} cells from .X "
              f"(WARNING: mixed scales across source files)", flush=True)
    probe = X.data[:200000]
    print(f"      value check: min={probe.min():.4f} max={probe.max():.2f} "
          f"integer={bool(np.allclose(probe, np.round(probe)))}", flush=True)

    print("[6/6] pooling, normalising, tokenising ...", flush=True)
    rng_shuffle = np.random.default_rng(args.seed + 1)
    f_sent = open(out / "heldout_sentences.txt", "w")
    f_ids = open(out / "heldout_cell_ids.txt", "w")
    f_meta = open(out / "heldout_metadata.csv", "w", newline="")
    f_man = open(out / "heldout_manifest.csv", "w", newline="")
    w_meta = csv.writer(f_meta); w_meta.writerow(["cell_id", "tissue"])
    w_man = csv.writer(f_man); w_man.writerow(["pseudobulk_id", "cell_index_in_h5ad"])

    n_written = n_skipped = n_trunc = 0
    up_per, down_per = [], []
    written_ct = collections.Counter()
    for pb_id, label, cells in pools:
        rows = [pos[int(c)] for c in cells]
        pool_sum = np.asarray(X[rows].sum(axis=0)).ravel()
        lib = pool_sum.sum()
        if lib <= 0:
            n_skipped += 1
            continue
        norm = np.log1p(pool_sum / lib * args.target_sum)
        v = norm[valid_idx]
        expressed = v > 0
        up = up_tokens_all[expressed & (v > q_upper_v)]
        down = down_tokens_all[expressed & (v < q_lower_v)]
        if len(up) + len(down) < args.min_tokens:
            n_skipped += 1
            continue
        tokens = np.concatenate([up, down])
        rng_shuffle.shuffle(tokens)
        if len(tokens) > args.max_tokens:
            tokens = tokens[:args.max_tokens]
            n_trunc += 1
        u = int(sum(1 for t in tokens if t.endswith("_UP")))
        up_per.append(u); down_per.append(len(tokens) - u)
        f_sent.write(" ".join(tokens) + "\n")
        f_ids.write(pb_id + "\n")
        w_meta.writerow([pb_id, label])
        for c in cells:
            w_man.writerow([pb_id, int(c)])
        written_ct[label] += 1
        n_written += 1
    for f in (f_sent, f_ids, f_meta, f_man):
        f.close()

    tot = np.array(up_per) + np.array(down_per)
    summary = {
        "held_out_pseudobulks": n_written,
        "pools_drawn": len(pools),
        "skipped_below_min_tokens_or_empty": n_skipped,
        "truncated_at_max_tokens": n_trunc,
        "cell_types_covered": len(written_ct),
        "per_cell_type_pools": dict(sorted(written_ct.items(), key=lambda kv: -kv[1])),
        "cells_used": len(needed),
        "cells_never_seen_in_training": len(unseen),
        "cells_pooled_total": len(pooled),
        "cells_seen_in_training": len(seen),
        "k": args.k,
        "pools_disjoint": True,
        "tokens_per_pb": {
            "mean": float(tot.mean()), "median": float(np.median(tot)),
            "min": int(tot.min()), "max": int(tot.max()),
        },
        "up_down_ratio": float(np.sum(up_per) / max(1, np.sum(down_per))),
        "groups_with_fewer_than_k_unseen_cells": too_small,
        "split_seed_reproduced": args.seed,
        "pool_seed": args.pool_seed,
        "expression_source": "raw/X (counts)" if args.use_raw else "adata.X (mixed scales)",
        "caveats": [
            "PB-intrinsic thresholds and the vocabulary were estimated on the full "
            "181,660-pseudo-bulk corpus, which includes training pseudo-bulks; the cells "
            "are held out, the preprocessing statistics are not.",
            "Cell types with fewer than k unseen cells in a source study contribute no "
            "held-out pseudo-bulk.",
        ],
    }
    (out / "heldout_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in
                      ("held_out_pseudobulks", "cell_types_covered", "cells_used",
                       "tokens_per_pb", "up_down_ratio")}, indent=2))
    print(f"\nwrote -> {out}")


if __name__ == "__main__":
    main()
