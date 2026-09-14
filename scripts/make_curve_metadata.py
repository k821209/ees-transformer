"""Build the metadata files for a volume-controlled study-count learning curve.

THE QUESTION. Leave-one-study-out shows accuracy on an unseen experiment falling
from 99.87% to 57%. The reading we want to test is that this reflects sparse
coverage of experimental-condition space rather than a ceiling of the method: if
so, training on MORE studies should transfer better. Simply adding studies
confounds that with adding data, so every point here trains on the SAME number
of pseudo-bulks, N, drawn evenly from m studies (N/m each). Rising accuracy with
m at fixed N is diversity doing the work.

MECHANISM. No new training code. The dataset drops any pseudo-bulk absent from
the metadata file, so restricting the metadata restricts the training set; the
held-out study is written in full and `--holdout_study` routes it to test.

THE SCORED CLASS SET IS CONSTANT. A class missing from the m=2 subset cannot be
scored at any point without the points ceasing to be comparable, so the scored
set is fixed to the classes present in the held-out study AND covered at every m.
"""
import argparse, csv, json, re
from collections import defaultdict
import numpy as np

STU = re.compile(r"^PB_(.+)_([A-Z]{3}\d+(?:_\d+)?)_\d+$")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", required=True)
    p.add_argument("--holdout", default="SRP235541")
    p.add_argument("--total", type=int, default=16000, help="N, held constant")
    p.add_argument("--ms", type=int, nargs="+", default=[2, 4, 6, 8])
    p.add_argument("--min_per_class", type=int, default=30)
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
    for pb, lab, s in rows:
        by_study[s].append((pb, lab))
    cnt = defaultdict(int)
    for pb, lab, s in rows:
        cnt[(lab, s)] += 1
    studies = sorted(by_study)
    labels = sorted({lab for _, lab, _ in rows})
    has = {s: {c for c in labels if cnt[(c, s)] >= a.min_per_class}
           for s in studies}

    H = a.holdout
    if H not in studies:
        raise SystemExit(f"{H} not in corpus; have {studies}")
    others = [s for s in studies if s != H]
    target = has[H]

    # Per m, take the m eligible studies covering the most of the held-out
    # classes; eligibility is having enough pseudo-bulks to fill the quota.
    picks, quotas = {}, {}
    for m in a.ms:
        q = a.total // m
        elig = [s for s in others if len(by_study[s]) >= q]
        if len(elig) < m:
            raise SystemExit(f"m={m}: only {len(elig)} studies can supply {q} PBs")
        picks[m] = sorted(sorted(elig, key=lambda s: -len(target & has[s]))[:m])
        quotas[m] = q

    scored = set(target)
    for m in a.ms:
        scored &= set.union(*[has[s] for s in picks[m]])
    scored = sorted(scored)
    if not scored:
        raise SystemExit("no class survives at every m; lower --total or drop the smallest m")

    rng = np.random.default_rng(a.seed)
    import os
    os.makedirs(a.out_dir, exist_ok=True)
    manifest = {"holdout": H, "total_per_point": a.total,
                "scored_classes": scored, "points": {}}
    for m in a.ms:
        keep = []
        for s in picks[m]:
            pool = by_study[s]
            idx = rng.choice(len(pool), size=quotas[m], replace=False)
            keep.extend(pool[i] for i in sorted(idx))
        # the held-out study goes in whole; the split routes it to test
        keep.extend(by_study[H])
        out = f"{a.out_dir}/meta_m{m}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(hdr)
            for pb, lab in keep:
                w.writerow([pb, lab])
        n_train = len(keep) - len(by_study[H])
        manifest["points"][str(m)] = {
            "studies": picks[m], "per_study_quota": quotas[m],
            "train_pbs": n_train, "heldout_pbs": len(by_study[H]),
            "metadata": out}
        print(f"m={m}: {n_train:,} train PBs ({quotas[m]:,} x {m}) from {picks[m]}")

    with open(f"{a.out_dir}/curve_manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nscored classes ({len(scored)}): {scored}")
    print(f"held-out {H}: {len(by_study[H]):,} pseudo-bulks")
    print(f"manifest -> {a.out_dir}/curve_manifest.json")


if __name__ == "__main__":
    main()
