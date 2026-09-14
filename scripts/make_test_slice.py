"""Carve a small metadata slice so the reference tokenizer can be exercised
end-to-end without rebuilding the whole corpus. Cells outside the slice carry no
label and the tokenizer skips them, which is the documented behaviour."""
import csv, sys
src, dst = sys.argv[1], sys.argv[2]
want = set(sys.argv[3:])
n = 0
with open(src, newline="") as fi, open(dst, "w", newline="") as fo:
    rd = csv.reader(fi); w = csv.writer(fo)
    hdr = next(rd); w.writerow(hdr)
    for r in rd:
        if len(r) >= 2 and r[1] in want:
            w.writerow(r); n += 1
print(f"wrote {n} cells for {sorted(want)}")
