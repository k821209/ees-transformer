"""Separate diversity from volume, which the first curve could not.

WHAT WENT WRONG THE FIRST TIME. Holding the total training size constant and
raising the number of studies necessarily shrinks the per-study quota, from
8,000 at m=2 to 2,000 at m=8. The greedy nesting also added studies in
decreasing order of class overlap with the held-out study. So the later points
diluted the most relevant studies to make room for the least relevant ones, and
the resulting fall (62.0% at m=4 to 44.7% at m=8) cannot be read as diversity
failing to help.

THE DESIGN HERE. Two arms crossed against total training volume, so that at
every volume the only difference between arms is how the pseudo-bulks are spread
across studies.

  diversity arm   per-study quota FIXED at 2,000; m studies
                  m=2 -> 4,000   m=4 -> 8,000   m=8 -> 16,000
  depth arm       exactly 2 studies, quota raised to match
                  2,000 -> 4,000   4,000 -> 8,000   8,000 -> 16,000

Nothing is ever diluted in the diversity arm: each added study is pure addition.
Comparing the two arms at a matched total isolates the value of the spread.

OPTIMISATION IS HELD CONSTANT, NOT EPOCHS. The points differ fourfold in size,
so a fixed epoch count would give them very different numbers of gradient steps.
Epochs are therefore set per point to a common step budget.
"""
import argparse, csv, json, os, re
from collections import defaultdict
import numpy as np

STU = re.compile(r"^PB_(.+)_([A-Z]{3}\d+(?:_\d+)?)_\d+$")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", required=True)
    p.add_argument("--holdout", default="SRP235541")
    p.add_argument("--quota", type=int, default=2000, help="per-study, diversity arm")
    p.add_argument("--ms", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--min_per_class", type=int, default=30)
    p.add_argument("--steps", type=int, default=12000, help="common step budget")
    p.add_argument("--eff_batch", type=int, default=80)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()

    rows = []
    with open(a.metadata, newline="") as fh:
        rd = csv.reader(fh); hdr = next(rd)
        for r in rd:
            m = STU.match(r[0])
            if m:
                rows.append((r[0], r[1], m.group(2)))
    by_study = defaultdict(list)
    cnt = defaultdict(int)
    for pb, lab, s in rows:
        by_study[s].append((pb, lab)); cnt[(lab, s)] += 1
    studies = sorted(by_study)
    labels = sorted({l for _, l, _ in rows})
    has = {s: {c for c in labels if cnt[(c, s)] >= a.min_per_class} for s in studies}

    H = a.holdout
    others = [s for s in studies if s != H]
    target = has[H]

    # Same greedy order as the first curve, so the diversity arm's m=8 point is
    # the identical study set and the two curves can be read together.
    order, rem = [], set(others)
    while rem:
        pick = max(rem, key=lambda s: (len(target & has[s]), len(by_study[s])))
        order.append(pick); rem.discard(pick)

    plan = []
    for m in a.ms:
        sel = sorted(order[:m])
        if any(len(by_study[s]) < a.quota for s in sel):
            raise SystemExit(f"diversity m={m}: a study cannot supply {a.quota}")
        plan.append(("div", m, sel, a.quota, a.quota * m))
    # depth arm: the two most relevant studies, quota raised to hit the same totals
    two = sorted(order[:2])
    for m in a.ms:
        total = a.quota * m
        q = total // 2
        if any(len(by_study[s]) < q for s in two):
            raise SystemExit(f"depth total={total}: a study cannot supply {q}")
        plan.append(("dep", m, two, q, total))

    scored = set(target)
    for _, _, sel, _, _ in plan:
        scored &= set.union(*[has[s] for s in sel])
    scored = sorted(scored)

    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    man = {"holdout": H, "quota": a.quota, "scored_classes": scored,
           "step_budget": a.steps, "points": {}}
    for arm, m, sel, q, total in plan:
        keep = []
        for s in sel:
            pool = by_study[s]
            idx = rng.choice(len(pool), size=q, replace=False)
            keep.extend(pool[i] for i in sorted(idx))
        keep.extend(by_study[H])
        tag = f"{arm}{m}"
        out = f"{a.out_dir}/meta_{tag}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(hdr)
            for pb, lab in keep:
                w.writerow([pb, lab])
        # train is 90% of the non-held-out rows; epochs chosen for a common
        # number of gradient steps rather than a common number of passes
        n_train = int(total * 0.9)
        spe = max(1, n_train // a.eff_batch)
        epochs = max(1, round(a.steps / spe))
        man["points"][tag] = {"arm": arm, "n_studies": len(sel), "studies": sel,
                              "per_study_quota": q, "total": total,
                              "epochs": epochs, "steps_per_epoch": spe,
                              "metadata": out}
        print(f"{tag:6s} {arm:3s} {len(sel)} studies x {q:>6,} = {total:>6,} PBs "
              f"-> {epochs:>4} epochs x {spe:>4} steps")
    with open(f"{a.out_dir}/curve2_manifest.json", "w") as fh:
        json.dump(man, fh, indent=2)
    print(f"\nscored classes ({len(scored)}): {scored}")
    print(f"manifest -> {a.out_dir}/curve2_manifest.json")


if __name__ == "__main__":
    main()
