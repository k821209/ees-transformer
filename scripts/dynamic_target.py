"""What the target set looks like if it is every unseen member, not just the masked ones."""
import numpy as np
W, V, LAM = 1024, 63121, 30.0
L = np.array([l.count(" ") + 1 for l in open("data/raw_rebuild_8192/ees_sentences_pb.txt")])
win = np.minimum(L, W)
Mcur = np.maximum(1, (win * 0.15).astype(int))
vis = win - Mcur
Mnew = L - vis                      # every member not shown this epoch
cand = V - vis - 5
rnd_cur, rnd_new = Mcur / (V - vis - 5), Mnew / cand
cut = L > W

def row(name, m):
    print(f"  {name:<20}{m.mean():>10.0f}{np.median(m):>10.0f}{m.min():>9.0f}{m.max():>10.0f}")

print("target size |H|")
print(f"  {'':<20}{'mean':>10}{'median':>10}{'min':>9}{'max':>10}")
row("current", Mcur); row("proposed", Mnew)
print()
print("random-draw baseline for recall@|H|  (|H| / candidates)")
print(f"  current   mean {rnd_cur.mean()*100:6.2f}%   fits {rnd_cur[~cut].mean()*100:5.2f}%   truncated {rnd_cur[cut].mean()*100:5.2f}%")
print(f"  proposed  mean {rnd_new.mean()*100:6.2f}%   fits {rnd_new[~cut].mean()*100:5.2f}%   truncated {rnd_new[cut].mean()*100:5.2f}%")
print()
print("positive gradient mass per sentence (|H| x lambda), relative to the median sentence")
pm = Mnew * LAM
print(f"  proposed: median {np.median(pm):,.0f}   p99 {np.percentile(pm,99):,.0f}"
      f"   max {pm.max():,.0f}   max/median {pm.max()/np.median(pm):.0f}x")
pmc = Mcur * LAM
print(f"  current : median {np.median(pmc):,.0f}   p99 {np.percentile(pmc,99):,.0f}"
      f"   max {pmc.max():,.0f}   max/median {pmc.max()/np.median(pmc):.0f}x")
