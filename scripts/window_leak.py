"""How many true set members fall outside the 1,024-token window each epoch?

The loss treats every vocabulary token that is neither hidden nor visible as a
negative. For a sentence longer than the model input, the tokens left outside
this epoch's window are genuinely members of the pseudo-bulk's extreme set, but
they are neither hidden nor visible, so they are scored as negatives -- the
model is told they are absent when they are present.
"""
import numpy as np

L = []
with open("data/raw_rebuild_8192/ees_sentences_pb.txt") as fh:
    for line in fh:
        L.append(line.count(" ") + 1)
L = np.array(L)

W = 1024
win = np.minimum(L, W)                 # tokens the model sees this epoch
M = np.maximum(1, (win * 0.15).astype(int))   # hidden
vis = win - M                          # visible, excluded from the loss
out = np.maximum(0, L - W)             # true members outside the window

over = L > W
print(f"sentences                     {len(L):,}")
print(f"  longer than {W}            {over.sum():,}  ({100*over.mean():.1f}%)")
print()
print(f"per sentence, means over ALL:")
print(f"  true set size               {L.mean():8.1f}")
print(f"  hidden   (target = 1)       {M.mean():8.1f}")
print(f"  visible  (dropped)          {vis.mean():8.1f}")
print(f"  OUT OF WINDOW (negative!)   {out.mean():8.1f}")
print()
print(f"among the {over.sum():,} sentences longer than {W}:")
print(f"  true set size               {L[over].mean():8.1f}  median {int(np.median(L[over]))}")
print(f"  out of window               {out[over].mean():8.1f}  median {int(np.median(out[over]))}")
print(f"  share of the set mislabeled {100*(out[over]/L[over]).mean():7.1f}%   worst {100*(out/L).max():.1f}%")
print()
tot_members = L.sum()
print(f"corpus-wide, per epoch:")
print(f"  true members                {tot_members:,}")
print(f"  scored as NEGATIVE          {out.sum():,}  ({100*out.sum()/tot_members:.1f}% of all members)")
print(f"  hidden (the target)         {M.sum():,}")
print(f"  visible (dropped)           {vis.sum():,}")
