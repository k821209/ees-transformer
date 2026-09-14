"""Weight of the mislabelled negatives against the positive signal.

Each hidden token carries pos_weight lambda in the loss; each mislabelled
out-of-window member carries 1. The ratio says how much of the gradient is
pushing the model to deny genes that are present.
"""
import numpy as np
LAM, W = 30.0, 1024
L = np.array([l.count(" ") + 1 for l in open("data/raw_rebuild_8192/ees_sentences_pb.txt")])
win = np.minimum(L, W)
M = np.maximum(1, (win * 0.15).astype(int))
out = np.maximum(0, L - W)
pos_mass, bad_mass = M * LAM, out.astype(float)
r = bad_mass / pos_mass

print(f"per sentence, mislabelled-negative mass / positive mass (lambda={LAM:.0f})")
for q in (50, 70, 90, 95, 99, 100):
    print(f"  p{q:<3} {np.percentile(r, q):7.2f}")
print(f"  mean {r.mean():7.2f}")
print()
for t in (0.5, 1.0):
    n = (r > t).sum()
    print(f"  sentences where it exceeds {t:>4.1f}x the positive signal: {n:,} ({100*n/len(r):.1f}%)")
print()
print(f"corpus totals per epoch:  positive {pos_mass.sum():,.0f}   mislabelled negative {bad_mass.sum():,.0f}"
      f"   ratio {bad_mass.sum()/pos_mass.sum():.3f}")
