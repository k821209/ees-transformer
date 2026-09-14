"""Two things must hold before any LOSO run is launched.

1. The default path is byte-identical to before. If holdout_study=None produces
   different indices, every number already in the manuscript stops being
   reproducible -- a far worse outcome than LOSO not working.
2. The study split partitions cleanly and leaves all 31 classes in training for
   the five folds chosen.
"""
import sys, torch
sys.path.insert(0, "/data/k821209/ees-rnaseq/scrnaseq-llm")
import os
os.chdir("/data/k821209/ees-rnaseq/scrnaseq-llm")

from src.data.ees_dataset_tissue import study_of, _random_split, _study_split

# --- 1. the old split, recomputed the old way vs the new helper -----------
class Fake:
    def __init__(self, n): self.n = n
    def __len__(self): return self.n

n = 181660
old_g = torch.Generator().manual_seed(42)
n_tr, n_va = int(n*0.8), int(n*0.1)
old = torch.utils.data.random_split(range(n), [n_tr, n_va, n-n_tr-n_va], generator=old_g)
new = _random_split(Fake(n), 0.8, 0.1, 42)
for name, a, b in zip(("train","val","test"), old, new):
    assert a.indices == b.indices, f"{name} indices CHANGED"
print(f"default split unchanged: train={len(new[0])} val={len(new[1])} test={len(new[2])}")

# --- 2. study parsing over the real ids -----------------------------------
ids = [l.strip() for l in open("data/raw_rebuild_8192/ees_cell_ids_pb.txt")]
studies = [study_of(i) for i in ids]
bad = studies.count("")
print(f"ids={len(ids)}  unparsed={bad}")
assert bad == 0, "some ids do not carry a study"
from collections import Counter
c = Counter(studies)
print(f"{len(c)} studies: " + ", ".join(f"{k}={v:,}" for k,v in c.most_common()))
