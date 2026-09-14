"""Turn the cluster run's truth file into a scoring metadata file.

Pooling already happened without any label: cells were clustered, pools drawn
inside a cluster, and each cluster named by its index. The true cell type enters
only here, to say what a pool should have been called, and the predictor needs
it in the cell_id,tissue shape the rest of the pipeline uses.
"""
import csv, sys
src, dst = sys.argv[1], sys.argv[2]
n = 0
with open(src, newline="") as fi, open(dst, "w", newline="") as fo:
    rd = csv.DictReader(fi); w = csv.writer(fo)
    w.writerow(["cell_id", "tissue"])
    for r in rd:
        w.writerow([r["pb_id"], r["majority_true"]]); n += 1
print(f"{n} pools -> {dst}")
