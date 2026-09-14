import numpy as np
L = np.array([l.count(" ") + 1 for l in open("data/raw_rebuild_8192/ees_sentences_pb.txt")])
print("  max_length   truncated   tokens outside the window")
for W in (1024, 1536, 2048, 3072, 4096, 8192):
    cut = L > W
    out = np.maximum(0, L - W)
    print(f"  {W:>10,}{100*cut.mean():>11.1f}%{100*out.sum()/L.sum():>16.1f}%")
