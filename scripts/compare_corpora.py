#!/usr/bin/env python3
"""Compare the .X-built corpus against the raw-count rebuild.

The decisive question is not whether the totals moved. It is whether the
per-source-study spread in UP:DOWN collapses. On the .X corpus that ratio runs
0.128-2.076 across the ten source files, a 16-fold spread that tracks which
files happened to store counts and which stored log-normalized values. Because
a pseudo-bulk is always drawn from a single (cell_type, source_study) group and
seven of the 31 cell types come from exactly one study, a study-linked token
signature is a shortcut the classifier can take instead of learning biology.

If the spread narrows sharply after the rebuild, the scale bug was driving it.
If it does not, the spread is mostly sequencing depth and chemistry, the fix is
cosmetic for this purpose, and the leave-one-study-out experiment carries the
whole argument.

Usage:
  python compare_corpora.py --old_dir data --new_dir data/raw_rebuild
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


def safe_token(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def load_corpus(d: Path):
    """Return per-pseudo-bulk (study, label, n_up, n_down) plus threshold stats."""
    labels = {}
    with open(d / "cell_metadata_pb.csv", newline="") as fh:
        rd = csv.reader(fh); next(rd)
        for row in rd:
            labels[row[0]] = row[1]
    ids = [l.strip() for l in open(d / "ees_cell_ids_pb.txt")]

    per_study, per_label, tok_lens = {}, {}, []
    n_up_total = n_down_total = 0
    with open(d / "ees_sentences_pb.txt") as fh:
        for pb_id, line in zip(ids, fh):
            label = labels.get(pb_id, "")
            # pb_id = PB_{safe(label)}_{safe(study)}_{pool:06d}
            prefix = f"PB_{safe_token(label)}_"
            study = pb_id[len(prefix):-7] if pb_id.startswith(prefix) else "?"
            toks = line.split()
            u = sum(1 for t in toks if t.endswith("_UP"))
            d_ = len(toks) - u
            n_up_total += u; n_down_total += d_
            tok_lens.append(len(toks))
            for key, store in ((study, per_study), (label, per_label)):
                a = store.setdefault(key, [0, 0, 0])
                a[0] += 1; a[1] += u; a[2] += d_

    q_lo, q_hi, expressing = [], [], []
    with open(d / "gene_percentiles_pb.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            expressing.append(int(float(r["expressing_pbs"])))
            if r["q_lower"] not in ("", "nan"):
                q_lo.append(float(r["q_lower"])); q_hi.append(float(r["q_upper"]))
    tok_lens = np.asarray(tok_lens)
    return {
        "pseudobulks": len(ids),
        "up_total": n_up_total,
        "down_total": n_down_total,
        "up_down": n_up_total / max(n_down_total, 1),
        "tokens_mean": float(tok_lens.mean()),
        "tokens_median": int(np.median(tok_lens)),
        "frac_at_2048": float((tok_lens >= 2048).mean()),
        "frac_over_1024": float((tok_lens > 1024).mean()),
        "genes_with_thresholds": len(q_lo),
        "q_upper_min": float(np.min(q_hi)), "q_upper_max": float(np.max(q_hi)),
        "per_study": per_study,
        "per_label": per_label,
    }


def ratio_spread(per_study):
    r = {s: v[1] / max(v[2], 1) for s, v in per_study.items()}
    vals = np.array(list(r.values()))
    return r, float(vals.max() / max(vals.min(), 1e-9))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old_dir", default="data")
    p.add_argument("--new_dir", default="data/raw_rebuild")
    p.add_argument("--out", default="data/raw_rebuild/corpus_comparison.json")
    a = p.parse_args()

    old = load_corpus(Path(a.old_dir))
    new = load_corpus(Path(a.new_dir))
    r_old, spread_old = ratio_spread(old["per_study"])
    r_new, spread_new = ratio_spread(new["per_study"])

    print(f"{'metric':<28}{'.X corpus':>16}{'raw rebuild':>16}")
    for k, fmt in (("pseudobulks", "{:,.0f}"), ("up_down", "{:.3f}"),
                   ("tokens_mean", "{:.0f}"), ("tokens_median", "{:.0f}"),
                   ("frac_at_2048", "{:.1%}"), ("frac_over_1024", "{:.1%}"),
                   ("genes_with_thresholds", "{:,.0f}"),
                   ("q_upper_min", "{:.3f}"), ("q_upper_max", "{:.3f}")):
        print(f"{k:<28}{fmt.format(old[k]):>16}{fmt.format(new[k]):>16}")

    print()
    print("UP:DOWN by source study  (RAW = the two files whose .X already held counts)")
    print(f"{'source_file':<16}{'':>6}{'.X corpus':>12}{'raw rebuild':>14}")
    RAWFILES = {"CRA002977_1", "SRP253497"}
    for s in sorted(set(r_old) | set(r_new)):
        tag = "RAW" if s in RAWFILES else ""
        print(f"{s:<16}{tag:>6}{r_old.get(s, float('nan')):>12.3f}{r_new.get(s, float('nan')):>14.3f}")
    print()
    print(f"max/min spread across studies:  .X {spread_old:.1f}x   ->   raw {spread_new:.1f}x")
    if spread_new < spread_old / 2:
        print("  -> the spread collapses: the scale bug was driving most of it.")
    else:
        print("  -> the spread persists: it is mostly depth/chemistry, not the scale bug.")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({
        "old": {k: v for k, v in old.items() if k not in ("per_study", "per_label")},
        "new": {k: v for k, v in new.items() if k not in ("per_study", "per_label")},
        "up_down_by_study_old": r_old, "up_down_by_study_new": r_new,
        "spread_old": spread_old, "spread_new": spread_new,
        "up_down_by_celltype_old": {k: v[1] / max(v[2], 1) for k, v in old["per_label"].items()},
        "up_down_by_celltype_new": {k: v[1] / max(v[2], 1) for k, v in new["per_label"].items()},
    }, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
