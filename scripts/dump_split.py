"""Materialize the 80/10/10 split as an artifact.

The split is torch.utils.data.random_split(range(n), seed=42) -- a randperm from
torch's RNG, which cannot be reproduced in numpy. Every evaluation script
re-derives it from n alone; writing it to a file once lets the plotting scripts
(which have no torch) hold the model to the same held-out set.
"""
import numpy as np, torch, sys

n = sum(1 for _ in open(sys.argv[1]))
n_tr, n_va = int(n * 0.8), int(n * 0.1)
g = torch.Generator().manual_seed(42)
tr, va, te = torch.utils.data.random_split(
    range(n), [n_tr, n_va, n - n_tr - n_va], generator=g)
np.savez_compressed(sys.argv[2],
                    train=np.array(sorted(tr.indices), dtype=np.int64),
                    val=np.array(sorted(va.indices), dtype=np.int64),
                    test=np.array(sorted(te.indices), dtype=np.int64),
                    n=np.array(n), seed=np.array(42))
print(f"n={n}  train={len(tr)}  val={len(va)}  test={len(te)}")
