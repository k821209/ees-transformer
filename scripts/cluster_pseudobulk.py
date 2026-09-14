"""Pseudo-bulk a held-out study by UNSUPERVISED CLUSTER, not by its true labels.

WHY. Every evaluation so far pools cells within their annotated cell type, so an
evaluation pseudo-bulk is a pure pool of one type. That is how the training
corpus was built, and it keeps training and testing consistent, but it is not
what deployment looks like: on a new dataset the cell type is the unknown, so the
pool has to come from clustering, and a cluster is not pure.

This builds the honest version. Cells of one study are clustered without ever
seeing a label, pools are drawn within a cluster, and each cluster is given an
arbitrary name (its index). The model then labels the clusters. Whether those
labels are right is judged afterwards, against the study's own annotation, which
is used for scoring only and never for pooling.

The clustering is PCA + KMeans rather than the neighbourhood-graph methods the
field prefers, because those are not installed here and the point of the
experiment does not rest on which unsupervised method is used. k is swept,
including values above and below the number of types the study annotates, since
a real analyst does not know that number either.
"""
import argparse, csv, os, sys
from collections import Counter, defaultdict

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--h5ad", required=True)
    p.add_argument("--clean_metadata", required=True,
                   help="cell_id,tissue for the cells kept after label cleanup")
    p.add_argument("--study", required=True)
    p.add_argument("--reference", required=True, help="gene_percentiles_pb.csv")
    p.add_argument("--ks", type=int, nargs="+", default=[8, 16, 24, 32])
    p.add_argument("--n_hvg", type=int, default=2000)
    p.add_argument("--n_pcs", type=int, default=50)
    p.add_argument("--pool_k", type=int, default=10)
    p.add_argument("--n_pools_div", type=int, default=2)
    p.add_argument("--target_sum", type=float, default=1e4)
    p.add_argument("--min_tokens", type=int, default=10)
    p.add_argument("--max_tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_prefix", required=True)
    return p.parse_args()


def main():
    a = parse_args()
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans

    ref = pd.read_csv(a.reference).dropna(subset=["q_lower", "q_upper"])
    ref_map = dict(zip(ref.gene_id.astype(str),
                       zip(ref.q_lower.to_numpy(float), ref.q_upper.to_numpy(float))))
    print(f"reference: {len(ref_map):,} genes", flush=True)

    meta = pd.read_csv(a.clean_metadata)
    lab = dict(zip(meta.iloc[:, 0].astype(str), meta.iloc[:, 1].astype(str)))

    adata = ad.read_h5ad(a.h5ad, backed="r")
    obs = np.asarray(adata.obs_names, dtype=str)
    # The study is encoded in the source-file column of obs, not in the barcode,
    # so select on whichever obs column carries it.
    src_col = None
    for c in adata.obs.columns:
        vals = set(map(str, adata.obs[c].unique()[:50]))
        if any(a.study == v for v in vals):
            src_col = c
            break
    if src_col is None:
        sys.exit(f"no obs column contains {a.study!r}; columns: {list(adata.obs.columns)}")
    sel = np.where(np.asarray(adata.obs[src_col], dtype=str) == a.study)[0]
    sel = np.array([i for i in sel if obs[i] in lab])
    print(f"{a.study}: {len(sel):,} cells retained after label cleanup "
          f"(obs column {src_col!r})", flush=True)
    y_true = np.array([lab[obs[i]] for i in sel])
    print(f"  annotated cell types: {len(set(y_true))}", flush=True)

    gene_ids = np.asarray(adata.var_names, dtype=str)
    if adata.raw is None:
        sys.exit("no .raw layer; the thresholds assume raw counts")
    assert adata.raw.n_vars == adata.n_vars, "raw/var gene axes differ"

    # Backed h5ad slicing needs increasing row indices, so sel is sorted ONCE
    # here and the labels are carried through the same permutation. Sorting per
    # chunk instead would silently pair each cell with another cell's label.
    ordr = np.argsort(sel)
    sel = sel[ordr]
    y_true = y_true[ordr]

    print("reading counts...", flush=True)
    chunks = []
    step = 2000
    for s0 in range(0, len(sel), step):
        chunks.append(sp.csr_matrix(adata.raw.X[sel[s0:s0 + step]]))
        print(f"  {min(s0+step, len(sel)):,}/{len(sel):,}", flush=True)
    X = sp.vstack(chunks).tocsr()
    assert X.shape[0] == len(y_true), "rows and labels fell out of step"
    print(f"  counts {X.shape}", flush=True)

    # --- per-cell normalisation for clustering only -----------------------
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1
    Xn = X.multiply((a.target_sum / lib)[:, None]).tocsr()
    Xn.data = np.log1p(Xn.data)

    v = np.asarray(Xn.power(2).mean(axis=0)).ravel() - np.asarray(Xn.mean(axis=0)).ravel() ** 2
    hvg = np.argsort(-v)[: a.n_hvg]
    print(f"clustering on {len(hvg)} highly variable genes", flush=True)
    D = np.asarray(Xn[:, hvg].todense())
    D = (D - D.mean(0)) / (D.std(0) + 1e-8)
    pcs = PCA(n_components=a.n_pcs, random_state=a.seed).fit_transform(D)
    del D

    up_all, dn_all, keep, qlo, qhi = [], [], [], [], []
    for pos, g in enumerate(gene_ids):
        h = ref_map.get(g)
        if h is not None:
            keep.append(pos); qlo.append(h[0]); qhi.append(h[1])
            up_all.append(f"{g}_UP"); dn_all.append(f"{g}_DOWN")
    keep = np.asarray(keep); qlo = np.asarray(qlo); qhi = np.asarray(qhi)
    up_all = np.array(up_all, dtype=object); dn_all = np.array(dn_all, dtype=object)
    print(f"matched {len(keep):,} genes onto the reference", flush=True)

    rng = np.random.default_rng(a.seed)
    rng_s = np.random.default_rng(a.seed + 1)
    summary = []
    for k in a.ks:
        km = KMeans(n_clusters=k, random_state=a.seed, n_init=10).fit(pcs)
        cl = km.labels_
        pre = f"{a.out_prefix}_k{k}"
        f_s = open(f"{pre}_sentences.txt", "w")
        f_i = open(f"{pre}_cell_ids.txt", "w")
        f_m = open(f"{pre}_metadata.csv", "w", newline="")
        w = csv.writer(f_m); w.writerow(["cell_id", "tissue"])
        f_t = open(f"{pre}_truth.csv", "w", newline="")
        wt = csv.writer(f_t); wt.writerow(["pb_id", "cluster", "majority_true", "purity"])
        n_pb = 0
        for c in range(k):
            idx = np.where(cl == c)[0]
            if len(idx) < a.pool_k:
                continue
            maj = Counter(y_true[idx]).most_common(1)[0]
            purity = maj[1] / len(idx)
            for pool_i in range(max(1, len(idx) // a.n_pools_div)):
                take = rng.choice(idx, size=a.pool_k, replace=False)
                ps = np.asarray(X[take].sum(axis=0)).ravel()
                tot = ps.sum()
                if tot <= 0:
                    continue
                nv = np.log1p(ps / tot * a.target_sum)[keep]
                e = nv > 0
                toks = np.concatenate([up_all[e & (nv > qhi)], dn_all[e & (nv < qlo)]])
                if len(toks) < a.min_tokens:
                    continue
                rng_s.shuffle(toks)
                toks = toks[: a.max_tokens]
                pb = f"PB_cluster{c:03d}_{a.study}_{pool_i:06d}"
                f_s.write(" ".join(toks) + "\n"); f_i.write(pb + "\n")
                # the metadata carries the CLUSTER name, which is all a deployer
                # would have; the true label travels in a separate file used only
                # for scoring
                w.writerow([pb, f"cluster{c:03d}"])
                pool_maj = Counter(y_true[take]).most_common(1)[0][0]
                wt.writerow([pb, f"cluster{c:03d}", pool_maj,
                             f"{Counter(y_true[take]).most_common(1)[0][1]/a.pool_k:.2f}"])
                n_pb += 1
        for f in (f_s, f_i, f_m, f_t):
            f.close()
        # cluster-level purity against the study's own annotation
        pur = []
        for c in range(k):
            idx = np.where(cl == c)[0]
            if len(idx):
                pur.append(Counter(y_true[idx]).most_common(1)[0][1] / len(idx))
        summary.append((k, n_pb, float(np.mean(pur)), float(np.median(pur))))
        print(f"k={k:>3}: {n_pb:,} pseudo-bulks, mean cluster purity "
              f"{np.mean(pur)*100:.1f}%, median {np.median(pur)*100:.1f}%", flush=True)

    import json
    json.dump({"study": a.study, "n_cells": int(len(sel)),
               "n_annotated_types": len(set(y_true)),
               "sweep": [{"k": k, "pseudobulks": n, "mean_purity": m,
                          "median_purity": md} for k, n, m, md in summary]},
              open(f"{a.out_prefix}_summary.json", "w"), indent=2)
    print(f"\nwrote {a.out_prefix}_k*_{{sentences,cell_ids,metadata,truth}} and _summary.json")


if __name__ == "__main__":
    main()
