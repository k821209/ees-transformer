#!/usr/bin/env python3
"""Split the reported MLM accuracy by which of BERT's three masking cases produced it.

The model has no positional encoding and the dataset reshuffles token order at
every access, so it is permutation invariant over the token set. Every position
holding [MASK] therefore has the same input embedding AND the same visible
context, so it produces the same hidden state and the same predicted
distribution as every other [MASK] position in that sentence. EES tokens are
unique within a sentence (each gene contributes at most one token), so at most
one of those positions can be correct.

That predicts the headline number without any reference to what the model
learned:

    0.80 x (1 / n_masked)   from the [MASK] positions      ~ 0.5%
    0.10 x ~0               from the random-token positions  ~ 0%
    0.10 x ~1               from the keep-original positions ~ 10%
                                                     total ~ 10.5%

against a reported 10.21%. This script measures the three separately instead of
arguing about them, and also counts how many DISTINCT tokens the model predicts
across the [MASK] positions of a single sentence — which is the direct test of
the permutation-invariance claim.

Evaluated on the validation split of the corpus the published model was trained
on (data/ees_sentences_pb.txt), reproducing the split with seed 42.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path",
                   default="output/ees_v2_run_20260514_004211/best_model.pt")
    p.add_argument("--sentences", default="data/ees_sentences_pb.txt")
    p.add_argument("--vocab", default="data/ees_vocab.txt")
    p.add_argument("--celltype_vocab", default="data/celltype_vocab_clean.txt")
    p.add_argument("--metadata", default="data/cell_metadata_pb.csv")
    p.add_argument("--cell_ids", default="data/ees_cell_ids_pb.txt")
    p.add_argument("--n_samples", type=int, default=600)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--mask_ratio", type=float, default=0.15)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="/tmp/mlm_breakdown.json")
    return p.parse_args()


def main():
    a = parse_args()
    from src.model.ees_transformer_v2 import create_ees_v2_model
    from src.data.ees_dataset_tissue import EESTokenizerWithTissue

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = EESTokenizerWithTissue(a.vocab, a.celltype_vocab)

    ck = torch.load(a.model_path, map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = create_ees_v2_model(vocab_size=cfg["vocab_size"],
                                num_tissues=cfg["num_tissues"],
                                model_size=cfg.get("model_size", "large"),
                                output_attentions=False).to(dev)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    print(f"checkpoint epoch {ck.get('epoch')} on {dev}", flush=True)

    # reproduce the recorded split, then take validation pseudo-bulks
    ids = [l.strip() for l in open(a.cell_ids)]
    n = len(ids)
    n_tr, n_va = int(n * 0.8), int(n * 0.1)
    g = torch.Generator().manual_seed(a.seed)
    tr, va, te = torch.utils.data.random_split(
        range(n), [n_tr, n_va, n - n_tr - n_va], generator=g)
    val_idx = set(va.indices)

    lab = {}
    import csv
    with open(a.metadata, newline="") as fh:
        rd = csv.reader(fh); next(rd)
        for r in rd:
            lab[r[0]] = r[1]

    sents = []
    with open(a.sentences) as fh:
        for i, line in enumerate(fh):
            if i in val_idx:
                t = line.split()
                if t and tok.encode_tissue(lab.get(ids[i], "")) >= 0:
                    sents.append(t)
            if len(sents) >= a.n_samples:
                break
    print(f"{len(sents)} validation pseudo-bulks", flush=True)

    rng = random.Random(0)
    MASK, RANDOM, KEEP = 0, 1, 2
    hits = np.zeros(3, dtype=np.int64)
    echo = np.zeros(3, dtype=np.int64)
    seen = np.zeros(3, dtype=np.int64)
    distinct_per_sentence = []

    with torch.no_grad():
        for s in range(0, len(sents), a.batch_size):
            chunk = sents[s:s + a.batch_size]
            B = len(chunk)
            ii = torch.full((B, a.max_length), tok.pad_token_id, dtype=torch.long)
            am = torch.zeros((B, a.max_length), dtype=torch.long)
            lb = torch.full((B, a.max_length), -100, dtype=torch.long)
            cat = torch.full((B, a.max_length), -1, dtype=torch.long)
            shown = torch.full((B, a.max_length), -1, dtype=torch.long)

            for b, toks in enumerate(chunk):
                t = toks[:]
                rng.shuffle(t)
                if len(t) > a.max_length:
                    t = t[:a.max_length]
                tid = tok.encode(t)
                L = len(tid)
                inp = tid[:]
                k = max(1, int(L * a.mask_ratio))
                for pos in rng.sample(range(L), k):
                    lb[b, pos] = tid[pos]
                    r = rng.random()
                    if r < 0.8:
                        inp[pos] = tok.mask_token_id; cat[b, pos] = MASK
                    elif r < 0.9:
                        inp[pos] = rng.randint(5, tok.vocab_size - 1)
                        cat[b, pos] = RANDOM
                    else:
                        cat[b, pos] = KEEP
                    shown[b, pos] = inp[pos]
                ii[b, :L] = torch.tensor(inp, dtype=torch.long)
                am[b, :L] = 1

            out = model(input_ids=ii.to(dev), attention_mask=am.to(dev),
                        labels=lb.to(dev))
            logits = out.get("mlm_logits", out.get("prediction_logits"))
            pred = logits.argmax(-1).cpu()

            for c in (MASK, RANDOM, KEEP):
                m = cat == c
                seen[c] += int(m.sum())
                hits[c] += int((pred[m] == lb[m]).sum())
                echo[c] += int((pred[m] == shown[m]).sum())
            for b in range(B):
                m = cat[b] == MASK
                if m.any():
                    distinct_per_sentence.append(int(len(torch.unique(pred[b][m]))))
            if s % (a.batch_size * 20) == 0:
                print(f"  {s}/{len(sents)}", flush=True)

    tot_hit, tot_seen = hits.sum(), seen.sum()
    names = ["[MASK] (80%)", "random token (10%)", "keep original (10%)"]
    print()
    print("=" * 66)
    print(f"{'masking case':<24}{'positions':>11}{'= label':>10}{'= input':>10}")
    for c in range(3):
        print(f"{names[c]:<24}{seen[c]:>11,}"
              f"{100*hits[c]/max(seen[c],1):>9.2f}%{100*echo[c]/max(seen[c],1):>9.2f}%")
    print(f"{'OVERALL':<24}{tot_seen:>12,}{tot_hit:>10,}"
          f"{100*tot_hit/tot_seen:>11.2f}%")
    print("=" * 66)
    d = np.array(distinct_per_sentence)
    print(f"distinct predictions across the [MASK] positions of one sentence:")
    print(f"  mean {d.mean():.2f}   median {int(np.median(d))}   "
          f"max {d.max()}   (positions per sentence ~ {int(0.8*0.15*1024)})")
    print(f"  sentences predicting a single token at every [MASK]: "
          f"{100*(d==1).mean():.1f}%")

    json.dump({"names": names,
               "seen": seen.tolist(), "hits": hits.tolist(),
               "overall": float(tot_hit / tot_seen),
               "distinct_mean": float(d.mean()),
               "distinct_median": float(np.median(d)),
               "frac_single_token": float((d == 1).mean()),
               "n_sentences": len(sents)}, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
