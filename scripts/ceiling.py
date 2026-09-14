"""The best recall@M any model could reach, sentence by sentence.

A perfect model ranks every unseen member of the set above every non-member.
It cannot do better, because nothing in the input distinguishes one unseen
member from another: the hidden subset is drawn uniformly at random.

  U = unseen members = L - visible
  top-M then holds M of those U, arbitrarily chosen
  expected hits = M x (M / U)   ->   ceiling on recall@M = M / U

For a sentence that fits the window, U = M and the ceiling is 1. For a
truncated one the tokens outside the window are unseen members too, so U grows
with L while M stays at 153, and the ceiling falls.
"""
import numpy as np
W = 1024
L = np.array([l.count(" ") + 1 for l in open("data/raw_rebuild_8192/ees_sentences_pb.txt")])
win = np.minimum(L, W)
M = np.maximum(1, (win * 0.15).astype(int))
vis = win - M
U = L - vis                      # unseen members: hidden + everything past the window
ceil = M / U

cut = L > W
print(f"{'':22}{'n':>10}{'ceiling mean':>15}{'median':>10}{'min':>9}")
print(f"{'fits the window':22}{(~cut).sum():>10,}{ceil[~cut].mean():>15.3f}{np.median(ceil[~cut]):>10.3f}{ceil[~cut].min():>9.3f}")
print(f"{'truncated':22}{cut.sum():>10,}{ceil[cut].mean():>15.3f}{np.median(ceil[cut]):>10.3f}{ceil[cut].min():>9.3f}")
print(f"{'ALL':22}{len(L):>10,}{ceil.mean():>15.3f}{np.median(ceil):>10.3f}{ceil.min():>9.3f}")
print()
print("truncated group, ceiling by original length:")
for lo, hi in [(1024, 1500), (1500, 2000), (2000, 3000), (3000, 4000), (4000, 7100)]:
    m = (L > lo) & (L <= hi)
    if m.sum():
        print(f"  {lo:>5}-{hi:<5} n={m.sum():>7,}   ceiling {ceil[m].mean():.3f}")
print()
print(f"measured recall@M was 0.1715, against a corpus ceiling of {ceil.mean():.3f}"
      f"  ->  {100*0.1715/ceil.mean():.1f}% of what is attainable")
