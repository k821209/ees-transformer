#!/usr/bin/env python3
"""Score the MLM branch as the set-completion task it actually is.

Per-position accuracy cannot measure this model. It has no positional encoding
and the corpus is reshuffled at every access, so every [MASK] position in a
sentence carries the same input and the same context and therefore emits ONE
distribution. The loss then asks that single distribution to be 122 different
specific genes at once. Argmax can be right at most 1/122 of the time no matter
what the model learned, which is why the headline 10.21% turned out to be 99.8%
copying of positions BERT leaves unmasked.

The task the architecture is actually posing is: given a visible subset of a
cell's extreme-expression gene set, put mass on the members that were hidden.
That is set completion, and it is scored by asking whether the hidden members
rank highly once the visible ones are removed from contention.

Reported here, on the validation split:

  loss per masking case   — how much of the training signal is the copy path
  recall@M                — of the top M candidates (M = number hidden), how
                            many are actually hidden members
  recall@M, marginal      — the same, ranking by training-set token frequency
                            instead of by the model, i.e. what context buys
  leak@M                  — how much of the top M is visible tokens the model
                            is merely echoing, before they are excluded
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.text_io import open_text


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path",
                   default="output/ees_v2_run_20260514_004211/best_model.pt")
    p.add_argument("--sentences", default="data/ees_sentences_pb.txt")
    p.add_argument("--vocab", default="data/ees_vocab.txt")
    p.add_argument("--celltype_vocab", default="data/celltype_vocab_clean.txt")
    p.add_argument("--metadata", default="data/cell_metadata_pb.csv")
    p.add_argument("--cell_ids", default="data/ees_cell_ids_pb.txt")
    p.add_argument("--n_samples", type=int, default=400)
    p.add_argument("--freq_samples", type=int, default=4000)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--mask_ratio", type=float, default=0.15)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="/tmp/mlm_set_recall.json")
    return p.parse_args()


def main():
    a = parse_args()
    from src.model.ees_transformer_v2 import create_ees_v2_model
    from src.data.ees_dataset_tissue import EESTokenizerWithTissue

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = EESTokenizerWithTissue(a.vocab, a.celltype_vocab)
    V = tok.vocab_size

    ck = torch.load(a.model_path, map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = create_ees_v2_model(vocab_size=cfg["vocab_size"],
                                num_tissues=cfg["num_tissues"],
                                model_size=cfg.get("model_size", "large"),
                                output_attentions=False).to(dev)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    print(f"checkpoint epoch {ck.get('epoch')} on {dev}", flush=True)

    ids = [l.strip() for l in open_text(a.cell_ids)]
    n = len(ids)
    n_tr, n_va = int(n * 0.8), int(n * 0.1)
    g = torch.Generator().manual_seed(a.seed)
    tr, va, te = torch.utils.data.random_split(
        range(n), [n_tr, n_va, n - n_tr - n_va], generator=g)
    val_idx, train_idx = set(va.indices), set(tr.indices)

    lab = {}
    with open_text(a.metadata, newline="") as fh:
        rd = csv.reader(fh); next(rd)
        for r in rd:
            lab[r[0]] = r[1]

    # marginal token frequency, estimated on training pseudo-bulks
    freq = np.zeros(V, dtype=np.float64)
    val_sents, seen_tr = [], 0
    with open_text(a.sentences) as fh:
        for i, line in enumerate(fh):
            if i in train_idx and seen_tr < a.freq_samples:
                for t in line.split():
                    freq[tok.token2id.get(t, tok.unk_token_id)] += 1
                seen_tr += 1
            elif i in val_idx and len(val_sents) < a.n_samples:
                t = line.split()
                if t and tok.encode_tissue(lab.get(ids[i], "")) >= 0:
                    val_sents.append(t)
            if seen_tr >= a.freq_samples and len(val_sents) >= a.n_samples:
                break
    freq_rank = np.argsort(-freq)
    print(f"{len(val_sents)} validation sentences, marginal from {seen_tr} training "
          f"sentences", flush=True)

    rng = random.Random(0)
    loss_sum = np.zeros(3); loss_n = np.zeros(3)
    rec_model, rec_freq, leak, rec_rand = [], [], [], []

    with torch.no_grad():
        for si, toks in enumerate(val_sents):
            t = toks[:]
            rng.shuffle(t)
            if len(t) > a.max_length:
                t = t[:a.max_length]
            tid = tok.encode(t)
            L = len(tid)
            inp = tid[:]
            k = max(1, int(L * a.mask_ratio))
            positions = rng.sample(range(L), k)
            cats, labels_at = [], []
            for pos in positions:
                r = rng.random()
                if r < 0.8:
                    inp[pos] = tok.mask_token_id; cats.append(0)
                elif r < 0.9:
                    inp[pos] = rng.randint(5, V - 1); cats.append(1)
                else:
                    cats.append(2)
                labels_at.append(tid[pos])

            ii = torch.full((1, a.max_length), tok.pad_token_id, dtype=torch.long)
            am = torch.zeros((1, a.max_length), dtype=torch.long)
            ii[0, :L] = torch.tensor(inp); am[0, :L] = 1
            out = model(input_ids=ii.to(dev), attention_mask=am.to(dev))
            logits = out.get("mlm_logits", out.get("prediction_logits"))[0].float()

            # per-case loss
            for pos, c, y in zip(positions, cats, labels_at):
                l = F.cross_entropy(logits[pos:pos + 1],
                                    torch.tensor([y], device=dev)).item()
                loss_sum[c] += l; loss_n[c] += 1

            # set completion, judged on the [MASK] positions' shared distribution
            mpos = [p for p, c in zip(positions, cats) if c == 0]
            if not mpos:
                continue
            hidden = set(y for y, c in zip(labels_at, cats) if c == 0)
            visible = set(tid) - set(labels_at)
            M = len(hidden)
            p = logits[mpos[0]]                       # they are all identical
            order = torch.argsort(p, descending=True).cpu().numpy()

            topM_raw = order[:M]
            leak.append(np.isin(topM_raw, list(visible)).mean())

            keep = [x for x in order if x not in visible][:M]
            rec_model.append(len(hidden & set(keep)) / M)
            kf = [x for x in freq_rank if x not in visible][:M]
            rec_freq.append(len(hidden & set(kf)) / M)
            # drawing M candidates blindly from the tokens still in contention
            rec_rand.append(M / max(V - len(visible), 1))

            if si % 100 == 0:
                print(f"  {si}/{len(val_sents)}", flush=True)

    names = ["[MASK] (80%)", "random token (10%)", "keep original (10%)"]
    print()
    print("=" * 70)
    print("cross-entropy loss by masking case")
    for c in range(3):
        m = loss_sum[c] / max(loss_n[c], 1)
        print(f"  {names[c]:<22} loss {m:6.3f}   perplexity {np.exp(m):10,.0f}")
    overall = loss_sum.sum() / loss_n.sum()
    print(f"  {'OVERALL':<22} loss {overall:6.3f}   perplexity {np.exp(overall):10,.0f}")
    print(f"  {'uniform over vocab':<22} loss {np.log(V):6.3f}   perplexity {V:10,.0f}")
    print("=" * 70)
    rm, rf, lk = map(np.array, (rec_model, rec_freq, leak))
    print("set completion on the hidden members (M = number hidden per sentence)")
    print(f"  recall@M, model             {100*rm.mean():6.2f}%")
    print(f"  recall@M, marginal frequency{100*rf.mean():6.2f}%")
    print(f"  lift over marginal          {rm.mean()/max(rf.mean(),1e-9):6.2f}x")
    rr = np.array(rec_rand)
    print(f"  recall@M, blind draw        {100*rr.mean():6.3f}%")
    print(f"  lift over blind draw        {rm.mean()/max(rr.mean(),1e-12):6.0f}x")
    print(f"  top-M occupied by visible tokens before exclusion  {100*lk.mean():5.1f}%")
    print("=" * 70)

    json.dump({"loss_by_case": (loss_sum / np.maximum(loss_n, 1)).tolist(),
               "loss_overall": float(overall),
               "recall_model": float(rm.mean()),
               "recall_marginal": float(rf.mean()),
               "recall_random": float(np.mean(rec_rand)),
               "leak_visible": float(lk.mean()),
               "n_sentences": len(rm)}, open(a.out, "w"), indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
