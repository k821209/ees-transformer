#!/usr/bin/env python3
"""Annotate cell clusters in a NEW scRNA-seq dataset with EES-Transformer V2.

What this does
--------------
Training pooled cells by (cell_type, source_study). At inference the cell type
is exactly what you are asking for, so that grouping is unavailable. You supply
the grouping instead: cluster the new dataset with whatever tool you normally
use (Seurat, scanpy/Leiden, ...), store the cluster id in `adata.obs`, and pass
its column name as --group_key. The model then annotates CLUSTERS, not
individual cells.

That is the matched use of this model, not a workaround: the training labels
are themselves cluster-level annotations carried over from the source studies.

Everything downstream of the grouping is identical to the training corpus
builder (scripts/build_pseudobulk_ees_v2.py):

    sum raw counts over k cells
    -> log1p(count / library_size * 1e4)
    -> compare against the STORED per-gene 5th/95th percentiles
    -> gene_UP / gene_DOWN tokens, shuffle, truncate
    -> classify

The percentile table is a frozen model artifact, like a fitted scaler. It is
NOT re-estimated on your data. This is why --h5ad must hold RAW COUNTS: the
thresholds live in log1p-CPM(1e4) space and mean nothing against a matrix that
has already been normalized.

Requirements and limits, all enforced or reported below
-------------------------------------------------------
* raw integer counts in adata.X
* Araport11 GENE-level ids (AT1G01010), not transcript ids (AT1G01010.1)
* at least k cells per cluster, otherwise that cluster is skipped
* the label set is CLOSED: 31 cell types. A cluster whose true identity is not
  among them is still forced into one of the 31; there is no abstention or
  out-of-distribution rejection.
* no batch correction anywhere in the pipeline. Accuracy on a study that was
  not in training is unmeasured (see the manuscript's leave-one-study-out
  limitation), so treat predictions on new studies as hypotheses to check
  against marker genes, not as settled annotations.

Outputs
-------
  <out_prefix>_pseudobulks.csv   one row per pseudo-bulk
  <out_prefix>_clusters.csv      one row per cluster (majority vote)
  <out_prefix>_qc.json           gene overlap, dropped clusters, token stats
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

# the corpus builder's constants; changing these invalidates the stored thresholds
TARGET_SUM = 1e4
MIN_EXPRESSING_PBS = 50
MIN_TOKENS = 10
CORPUS_MAX_TOKENS = 2048   # cap applied when the training corpus was written
MODEL_MAX_LENGTH = 1024    # sequence length the model was trained to read


def parse_args():
    p = argparse.ArgumentParser(
        description="Annotate clusters in a new scRNA-seq dataset with EES-Transformer V2.")
    p.add_argument("--h5ad", required=True,
                   help="new dataset, RAW COUNTS in .X, Araport11 gene-level ids in .var_names")
    p.add_argument("--group_key", required=True,
                   help="column in adata.obs holding the cluster id (you cluster first)")
    p.add_argument("--model", required=True, help="best_model.pt")
    p.add_argument("--percentiles", required=True,
                   help="gene_percentiles_pb.csv (frozen thresholds; do not regenerate)")
    p.add_argument("--vocab", required=True, help="ees_vocab.txt (63,121 lines)")
    p.add_argument("--celltype_vocab", required=True, help="celltype_vocab_clean.txt (31 lines)")
    p.add_argument("--out_prefix", default="ees_prediction")
    p.add_argument("--k", type=int, default=10,
                   help="cells per pseudo-bulk; 10 matches training and should not be changed lightly")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0,
                   help="controls which cells land in which pseudo-bulk and token shuffling")
    p.add_argument("--min_gene_overlap", type=float, default=0.5,
                   help="abort if fewer than this fraction of reference genes are present")
    p.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    p.add_argument("--allow_noninteger", action="store_true",
                   help="proceed even if .X does not look like raw counts (you are on your own)")
    return p.parse_args()


def load_thresholds(path):
    """Reference gene order, thresholds and the valid-gene mask, as in training."""
    genes, q_lo, q_hi, expressing = [], [], [], []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            genes.append(r["gene_id"])
            expressing.append(int(float(r["expressing_pbs"])))
            if r["q_lower"] in ("", "nan"):
                q_lo.append(np.nan); q_hi.append(np.nan)
            else:
                q_lo.append(float(r["q_lower"])); q_hi.append(float(r["q_upper"]))
    genes = np.asarray(genes, dtype=object)
    q_lo = np.asarray(q_lo, dtype=np.float32)
    q_hi = np.asarray(q_hi, dtype=np.float32)
    expressing = np.asarray(expressing, dtype=np.int64)
    valid = (expressing >= MIN_EXPRESSING_PBS) & ~np.isnan(q_lo) & ~np.isnan(q_hi)
    return genes, q_lo, q_hi, valid


def main():
    args = parse_args()
    import torch
    import anndata as ad
    import scipy.sparse as sp

    # find the repo root by walking up until src/model/ees_transformer_v2.py appears,
    # so this script works whether it sits in scripts/ or anywhere else in the tree
    here = Path(__file__).resolve()
    root = next((p for p in [here.parent, *here.parents]
                 if (p / "src" / "model" / "ees_transformer_v2.py").exists()), None)
    if root is None:
        sys.exit("could not locate src/model/ees_transformer_v2.py above this script; "
                 "run it from inside the EES-Transformer repository")
    sys.path.insert(0, str(root))
    from src.model.ees_transformer_v2 import create_ees_v2_model

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    qc = {}

    # ---------------------------------------------------------------- artifacts
    print("[1/6] loading frozen artifacts ...", flush=True)
    ref_genes, q_lo, q_hi, valid = load_thresholds(args.percentiles)
    print(f"      reference gene space: {len(ref_genes):,} genes, "
          f"{int(valid.sum()):,} carry thresholds", flush=True)

    token2id = {}
    with open(args.vocab) as fh:
        for i, line in enumerate(fh):
            token2id[line.strip()] = i
    unk_id = token2id["[UNK]"]
    pad_id = token2id["[PAD]"]
    celltypes = [l.strip() for l in open(args.celltype_vocab) if l.strip()]
    print(f"      vocabulary {len(token2id):,} tokens, {len(celltypes)} cell types", flush=True)

    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if cfg["vocab_size"] != len(token2id):
        sys.exit(f"vocab mismatch: checkpoint {cfg['vocab_size']} vs file {len(token2id)}")
    if cfg["num_tissues"] != len(celltypes):
        sys.exit(f"class mismatch: checkpoint {cfg['num_tissues']} vs file {len(celltypes)}")
    model = create_ees_v2_model(vocab_size=cfg["vocab_size"], num_tissues=cfg["num_tissues"],
                                model_size=cfg.get("model_size", "large"),
                                output_attentions=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"      checkpoint epoch {ckpt.get('epoch')} on {device}", flush=True)

    # ---------------------------------------------------------------- new data
    print("[2/6] loading and validating the new dataset ...", flush=True)
    adata = ad.read_h5ad(args.h5ad)
    if args.group_key not in adata.obs.columns:
        sys.exit(f"--group_key '{args.group_key}' not in adata.obs "
                 f"(available: {list(adata.obs.columns)[:20]})")
    new_genes = np.asarray(adata.var_names.values, dtype=object)
    print(f"      {adata.shape[0]:,} cells x {adata.shape[1]:,} genes", flush=True)

    if any("." in str(g) for g in new_genes[:200]):
        print("      WARNING: gene ids look transcript-level (AT1G01010.1). This model uses\n"
              "               GENE-level Araport11 ids; strip the suffix first.", flush=True)

    X = adata.X
    X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(X)
    probe = X[:min(500, X.shape[0])].data
    is_counts = probe.size == 0 or np.allclose(probe, np.round(probe))
    if not is_counts:
        msg = ("adata.X does not look like raw counts (non-integer values). The stored "
               "thresholds assume raw counts normalized by this script.")
        if args.allow_noninteger:
            print(f"      WARNING: {msg} Proceeding because --allow_noninteger was given.", flush=True)
        else:
            sys.exit(f"ERROR: {msg} Re-run with raw counts, or pass --allow_noninteger.")
    qc["input_looks_like_raw_counts"] = bool(is_counts)

    # map the new matrix into the reference gene space (missing reference gene -> 0)
    new_pos = {g: i for i, g in enumerate(new_genes)}
    col_of = np.array([new_pos.get(g, -1) for g in ref_genes], dtype=np.int64)
    present = col_of >= 0
    overlap = float(present.mean())
    total_counts = float(X.sum())
    kept_counts = float(X[:, col_of[present]].sum()) if present.any() else 0.0
    print(f"      reference genes present in your data: {int(present.sum()):,}/{len(ref_genes):,} "
          f"({overlap:.1%})", flush=True)
    print(f"      of your total counts, {kept_counts/max(total_counts,1):.1%} fall on reference genes",
          flush=True)
    qc.update(reference_genes=len(ref_genes), reference_genes_present=int(present.sum()),
              reference_gene_overlap=overlap,
              count_fraction_on_reference_genes=kept_counts / max(total_counts, 1))
    if overlap < args.min_gene_overlap:
        sys.exit(f"ERROR: only {overlap:.1%} of reference genes are present. Check that your "
                 f"annotation is Araport11 gene-level. Override with --min_gene_overlap.")

    # ---------------------------------------------------------------- grouping
    print("[3/6] forming pseudo-bulks within each cluster ...", flush=True)
    groups = collections.defaultdict(list)
    for i, g in enumerate(adata.obs[args.group_key].astype(str).values):
        groups[g].append(i)
    pools, dropped = [], {}
    for gname, cells in sorted(groups.items()):
        cells = np.array(cells)
        rng.shuffle(cells)
        n_pools = len(cells) // args.k
        if n_pools == 0:
            dropped[gname] = len(cells)
            continue
        for j in range(n_pools):
            pools.append((f"{gname}__pb{j:04d}", gname, cells[j * args.k:(j + 1) * args.k]))
    print(f"      {len(pools):,} pseudo-bulks from {len(groups) - len(dropped)} clusters", flush=True)
    for gname, n in dropped.items():
        print(f"      SKIPPED cluster '{gname}': {n} cells, fewer than k={args.k}", flush=True)
    qc["clusters_total"] = len(groups)
    qc["clusters_skipped_too_few_cells"] = dropped
    if not pools:
        sys.exit(f"ERROR: no cluster has at least k={args.k} cells.")

    # ---------------------------------------------------------- tokenize
    print("[4/6] pooling, normalizing, tokenizing ...", flush=True)
    valid_ref_idx = np.flatnonzero(valid)
    up_tok = np.array([f"{g}_UP" for g in ref_genes[valid].astype(str)], dtype=object)
    down_tok = np.array([f"{g}_DOWN" for g in ref_genes[valid].astype(str)], dtype=object)
    q_lo_v, q_hi_v = q_lo[valid], q_hi[valid]

    rows, encoded, tok_lens, n_short, n_unk, n_tok = [], [], [], 0, 0, 0
    for pb_id, gname, cells in pools:
        sub = X[cells]
        pooled_new = np.asarray(sub.sum(axis=0)).ravel()
        # project into reference gene space; genes absent from the new data stay 0
        pooled = np.zeros(len(ref_genes), dtype=np.float64)
        pooled[present] = pooled_new[col_of[present]]
        lib = pooled.sum()
        if lib <= 0:
            continue
        norm = np.log1p(pooled / lib * TARGET_SUM)
        v = norm[valid_ref_idx]
        expressed = v > 0
        tokens = np.concatenate([up_tok[expressed & (v > q_hi_v)],
                                 down_tok[expressed & (v < q_lo_v)]])
        if len(tokens) < MIN_TOKENS:
            n_short += 1
            continue
        # two-stage truncation, exactly as in training: corpus cap, then model window
        rng.shuffle(tokens)
        if len(tokens) > CORPUS_MAX_TOKENS:
            tokens = tokens[:CORPUS_MAX_TOKENS]
        full_len = len(tokens)
        rng.shuffle(tokens)
        if len(tokens) > MODEL_MAX_LENGTH:
            tokens = tokens[:MODEL_MAX_LENGTH]
        ids = [token2id.get(t, unk_id) for t in tokens]
        n_unk += sum(1 for i in ids if i == unk_id)
        n_tok += len(ids)
        tok_lens.append(full_len)
        rows.append({"pseudobulk_id": pb_id, "cluster": gname,
                     "n_cells": len(cells), "n_tokens": full_len})
        encoded.append(ids)
    if not rows:
        sys.exit(f"ERROR: every pseudo-bulk fell below {MIN_TOKENS} tokens.")
    print(f"      {len(rows):,} pseudo-bulks tokenized, median {int(np.median(tok_lens))} tokens; "
          f"{n_short} dropped below {MIN_TOKENS} tokens", flush=True)
    print(f"      out-of-vocabulary rate: {n_unk/max(n_tok,1):.3%}", flush=True)
    qc.update(pseudobulks=len(rows), dropped_below_min_tokens=n_short,
              median_tokens=int(np.median(tok_lens)), oov_rate=n_unk / max(n_tok, 1))

    # ---------------------------------------------------------------- classify
    print("[5/6] classifying ...", flush=True)
    preds, confs = [], []
    with torch.no_grad():
        for s in range(0, len(encoded), args.batch_size):
            chunk = encoded[s:s + args.batch_size]
            ii = torch.full((len(chunk), MODEL_MAX_LENGTH), pad_id, dtype=torch.long)
            am = torch.zeros((len(chunk), MODEL_MAX_LENGTH), dtype=torch.long)
            for r, ids in enumerate(chunk):
                ii[r, :len(ids)] = torch.tensor(ids, dtype=torch.long)
                am[r, :len(ids)] = 1
            out = model(input_ids=ii.to(device), attention_mask=am.to(device))
            p = torch.softmax(out["tissue_logits"], dim=-1)
            c, a = p.max(dim=-1)
            preds.extend(a.cpu().numpy().tolist())
            confs.extend(c.cpu().numpy().tolist())
            if s % (args.batch_size * 25) == 0:
                print(f"      {s}/{len(encoded)}", flush=True)
    for r, pi, ci in zip(rows, preds, confs):
        r["predicted_cell_type"] = celltypes[pi]
        r["confidence"] = round(float(ci), 6)

    # ---------------------------------------------------------------- aggregate
    print("[6/6] writing results ...", flush=True)
    by_cluster = collections.defaultdict(list)
    for r in rows:
        by_cluster[r["cluster"]].append(r)
    summary = []
    for gname, rs in sorted(by_cluster.items()):
        votes = collections.Counter(r["predicted_cell_type"] for r in rs)
        win, nwin = votes.most_common(1)[0]
        mean_conf = float(np.mean([r["confidence"] for r in rs if r["predicted_cell_type"] == win]))
        summary.append({
            "cluster": gname,
            "n_pseudobulks": len(rs),
            "n_cells_used": sum(r["n_cells"] for r in rs),
            "predicted_cell_type": win,
            "vote_fraction": round(nwin / len(rs), 4),
            "mean_confidence": round(mean_conf, 6),
            "runner_up": votes.most_common(2)[1][0] if len(votes) > 1 else "",
        })
    summary.sort(key=lambda r: -r["n_pseudobulks"])

    out = Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}_pseudobulks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(f"{out}_clusters.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    Path(f"{out}_qc.json").write_text(json.dumps(qc, indent=2))

    print()
    print("=" * 74)
    print(f"{'cluster':<22}{'n_pb':>6}{'predicted cell type':>28}{'vote':>7}{'conf':>9}")
    for r in summary:
        print(f"{r['cluster'][:21]:<22}{r['n_pseudobulks']:>6}"
              f"{r['predicted_cell_type'][:27]:>28}{r['vote_fraction']:>7.2f}{r['mean_confidence']:>9.4f}")
    print("=" * 74)
    print(f"wrote {out}_pseudobulks.csv, {out}_clusters.csv, {out}_qc.json")
    print()
    print("Read before using these labels:")
    print("  * The label set is closed (31 types). A cluster whose true identity is not among")
    print("    them is still assigned one of the 31; high confidence does not rule this out.")
    print("  * No batch correction is applied and accuracy on a study absent from training is")
    print("    unmeasured. Confirm each call against known marker genes.")


if __name__ == "__main__":
    main()
