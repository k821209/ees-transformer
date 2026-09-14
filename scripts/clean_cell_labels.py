#!/usr/bin/env python3
"""Conservative cell-type label cleanup for V2 training.

Drops cells whose label is a cell-cycle / stress / unknown state (these are
orthogonal to cell-type identity and create label conflicts), and merges one
unambiguous duplicate. Hierarchical labels (Root cap / Lateral root cap /
Columella root cap, Pericycle / Phloem pole pericycle / Xylem pole pericycle,
Vascular tissue / Phloem / Xylem / ...) are preserved as-is to avoid
over-merging across studies.

Inputs (defaults match the existing data/ layout):
    data/cell_metadata.csv    -- cell_id,tissue
    data/ees_sentences.txt    -- one EES sentence per cell
    data/ees_cell_ids.txt     -- cell_id, parallel to sentences

Outputs:
    data/cell_metadata_clean.csv
    data/ees_sentences_clean.txt
    data/ees_cell_ids_clean.txt
    data/celltype_vocab_clean.txt
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

# Labels to drop entirely (not cell types)
DROP_LABELS = {
    'G2/M phase',
    'S phase',
    'G1/G0 phase',
    'Stress response',
    'Unknow',
}

# Unambiguous label remaps
LABEL_REMAP = {
    'Leaf guard cell': 'Guard cell',
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input_metadata', default='data/cell_metadata.csv')
    p.add_argument('--input_sentences', default='data/ees_sentences.txt')
    p.add_argument('--input_cell_ids', default='data/ees_cell_ids.txt')
    p.add_argument('--output_metadata', default='data/cell_metadata_clean.csv')
    p.add_argument('--output_sentences', default='data/ees_sentences_clean.txt')
    p.add_argument('--output_cell_ids', default='data/ees_cell_ids_clean.txt')
    p.add_argument('--output_vocab', default='data/celltype_vocab_clean.txt')
    args = p.parse_args()

    # Load metadata: cell_id -> raw label
    raw = {}
    with open(args.input_metadata, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header[:2] == ['cell_id', 'tissue'], f"unexpected header: {header}"
        for row in reader:
            if len(row) < 2:
                continue
            raw[row[0]] = row[1]

    drop_counts = Counter()
    remap_counts = Counter()
    keep = {}
    for cid, label in raw.items():
        if label in DROP_LABELS:
            drop_counts[label] += 1
            continue
        new_label = LABEL_REMAP.get(label, label)
        if new_label != label:
            remap_counts[f'{label} -> {new_label}'] += 1
        keep[cid] = new_label

    print(f'Total cells in metadata: {len(raw)}')
    print(f'Dropped (non-celltype): {sum(drop_counts.values())}')
    for k, v in drop_counts.most_common():
        print(f'  - {k}: {v}')
    print(f'Remapped: {sum(remap_counts.values())}')
    for k, v in remap_counts.items():
        print(f'  - {k}: {v}')
    print(f'Kept: {len(keep)}')

    # Filter sentences/cell_ids in lockstep
    n_total = 0
    n_kept = 0
    Path(args.output_sentences).parent.mkdir(parents=True, exist_ok=True)
    with open(args.input_sentences) as fs, \
         open(args.input_cell_ids) as fi, \
         open(args.output_sentences, 'w') as fos, \
         open(args.output_cell_ids, 'w') as foi:
        for sent, cid in zip(fs, fi):
            n_total += 1
            cid = cid.rstrip('\n')
            if cid in keep:
                fos.write(sent)
                foi.write(cid + '\n')
                n_kept += 1
    if n_total != len(raw):
        print(f'WARN: sentences ({n_total}) != metadata ({len(raw)})')
    print(f'Sentences: {n_total} -> {n_kept}')

    # Re-emit clean metadata in the same order as kept cell_ids
    with open(args.output_cell_ids) as fi, \
         open(args.output_metadata, 'w', newline='') as fom:
        w = csv.writer(fom)
        w.writerow(['cell_id', 'tissue'])
        for line in fi:
            cid = line.rstrip('\n')
            w.writerow([cid, keep[cid]])

    # Vocab: sorted unique kept labels (deterministic)
    vocab = sorted(set(keep.values()))
    with open(args.output_vocab, 'w') as f:
        for v in vocab:
            f.write(v + '\n')

    print(f'Vocab size: {len(vocab)}')
    print('Per-class counts (descending):')
    by_label = Counter(keep.values())
    for k, v in by_label.most_common():
        print(f'  {v:>6}  {k}')


if __name__ == '__main__':
    main()
