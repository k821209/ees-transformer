#!/usr/bin/env python3
"""Carve one source study out of the combined h5ad to smoke-test predict.py.

SRP292306 is a 5,947-cell leaf atlas: the smallest single study in the corpus
and the only source of the Hydathodes label. Using it as a stand-in for "a new
dataset" checks the plumbing end to end, and the source study's own Celltype
column stands in for the cluster ids the user would supply.

This is NOT a generalization test. These cells are in training, so the
agreement it reports is an upper bound and says nothing about a new study.
"""
import csv
import gzip
import sys

import anndata as ad
import numpy as np

STUDY = sys.argv[1] if len(sys.argv) > 1 else "SRP292306"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"/tmp/smoke_{STUDY}.h5ad"

label, keep = {}, []
with gzip.open("data/combined_quality40_metadata.csv.gz", "rt") as fh:
    for r in csv.DictReader(fh):
        if r["source_file"] == STUDY:
            label[r[""]] = r["Celltype"]

adata = ad.read_h5ad("data/combined_quality40.h5ad", backed="r")
ids = np.asarray(adata.obs.index.values, dtype=object)
rows = [i for i, c in enumerate(ids) if c in label]
print(f"{STUDY}: {len(rows):,} cells")

sub = adata[rows].to_memory()
sub.obs["source_cluster"] = [label[c] for c in ids[rows]]
sub.write_h5ad(OUT)
print(f"wrote {OUT}")
print(sub.obs["source_cluster"].value_counts().to_string())
