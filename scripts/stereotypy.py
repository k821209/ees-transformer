"""How stereotyped is a cell type's extreme-expression set?

The class-frequency baseline can only score well if pseudo-bulks of the same
cell type keep drawing the same genes. This measures that directly, so the
baseline's 7.70% has an explanation rather than being a bare number.

  distinct   genes ever extreme in that class's training pseudo-bulks
  in>=90%    genes extreme in nearly every one -- the reliable core
  Jaccard    overlap between two random pseudo-bulks of the same class
"""
import csv, random
from collections import Counter, defaultdict

import numpy as np
import torch

D = "data/raw_rebuild_8192"
ids = [l.strip() for l in open(f"{D}/ees_cell_ids_pb.txt")]
lab = {}
with open(f"{D}/cell_metadata_pb.csv", newline="") as fh:
    rd = csv.reader(fh); next(rd)
    for r in rd:
        lab[r[0]] = r[1]

n = len(ids); ntr, nva = int(n * .8), int(n * .1)
g = torch.Generator().manual_seed(42)
tr, va, te = torch.utils.data.random_split(range(n), [ntr, nva, n - ntr - nva], generator=g)
tridx = set(tr.indices)

by = defaultdict(list)
with open(f"{D}/ees_sentences_pb.txt") as fh:
    for i, line in enumerate(fh):
        ct = lab.get(ids[i])
        if ct and i in tridx:
            by[ct].append(line.split())

rng = random.Random(0)
hdr = ("cell type", "n_PB", "len", "distinct", "in>=90%", "in>=50%", "Jaccard")
print("{:<26}{:>7}{:>6}{:>10}{:>9}{:>9}{:>9}".format(*hdr))
rows = []
for ct, S in sorted(by.items()):
    N = len(S)
    L = int(np.median([len(s) for s in S]))
    cnt = Counter()
    for s in S:
        cnt.update(set(s))
    c90 = sum(1 for v in cnt.values() if v >= 0.9 * N)
    c50 = sum(1 for v in cnt.values() if v >= 0.5 * N)
    js = []
    for _ in range(min(300, max(2, N * 2))):
        if N > 1:
            a, b = rng.sample(S, 2)
        else:
            a = b = S[0]
        A, B = set(a), set(b)
        js.append(len(A & B) / len(A | B))
    J = float(np.mean(js))
    rows.append((ct, N, L, len(cnt), c90, c50, J))
    print("{:<26}{:>7,}{:>6}{:>10,}{:>9,}{:>9,}{:>9.3f}".format(ct, N, L, len(cnt), c90, c50, J))

print()
print("{:<26}{:>7}{:>6}{:>10,}{:>9,}{:>9,}{:>9.3f}".format(
    "MEDIAN over 31 classes", "", int(np.median([r[2] for r in rows])),
    int(np.median([r[3] for r in rows])), int(np.median([r[4] for r in rows])),
    int(np.median([r[5] for r in rows])), float(np.median([r[6] for r in rows]))))
