"""Score any checkpoint as set completion, under one fixed protocol.

WHY THIS EXISTS. Two recall@M numbers were in circulation and they are not the
same measurement. `mlm_set_recall.py`, which produced the 18.72% attributed to
Run 3, masks with BERT's 80/10/10 and counts only the [MASK] positions as
hidden, so M is about 12% of the sentence; it also leaves the true tokens of the
random-token and keep-original positions in contention, and the keep-original
ones are visible in the input, so a copying model spends its top-M slots on
tokens that earn no credit. The in-training metric added for the set-completion
run masks everything it scores, so M is 15%, and it removes every visible token
from contention. Comparing 17.04% against 18.72% would have compared a model
against a different question.

This script fixes one protocol and applies it to every checkpoint:

  * mask_prob = 1.0 -- every scored position becomes [MASK], so no answer is
    left sitting in the input and the hidden set is exactly the scored set
  * M = number hidden in that sentence, 15% of its length
  * every visible token and every special token removed from contention
  * the same set_recall_at_m implementation the training loop uses

Pooling the masked positions before the output head is valid for checkpoints
trained under either objective: the encoder has no positional encoding and every
[MASK] position carries the same context, so those hidden states are identical
and the mean is one of them.

EACH CHECKPOINT IS SCORED ON THE CORPUS IT WAS TRAINED ON. Scoring Run 3 on the
raw-count corpus would measure a domain shift rather than the model. The
headline comparison is therefore the two checkpoints that share a corpus --
corpus-fix (old objective) against set-completion (new objective) -- where the
objective is the only thing that differs. Run 3 is reported for context, and its
number replaces the 18.72% in the manuscript.

The marginal-frequency baseline is re-estimated per corpus from training
sentences, because it is a property of the corpus rather than of the model.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

# scripts/ live beside src/, not inside it; every sibling script does this
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model.set_completion import NUM_SPECIAL_TOKENS, set_recall_at_m


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--sentences", required=True)
    p.add_argument("--cell_ids", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--vocab", default="data/ees_vocab.txt")
    p.add_argument("--celltype_vocab", default="data/celltype_vocab_clean.txt")
    p.add_argument("--label", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--n_sent", type=int, default=2000)
    p.add_argument("--freq_samples", type=int, default=20000)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--mask_ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="/tmp/eval_setcompletion.json")
    return p.parse_args()


def main():
    a = parse_args()
    from src.data.ees_dataset_tissue import EESTokenizerWithTissue
    from src.model.ees_transformer_v2 import create_ees_v2_model

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = EESTokenizerWithTissue(a.vocab, a.celltype_vocab)
    V = tok.vocab_size

    ck = torch.load(a.model_path, map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = create_ees_v2_model(
        vocab_size=cfg["vocab_size"], num_tissues=cfg["num_tissues"],
        model_size=cfg.get("model_size", "large"), output_attentions=False
    ).to(dev)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    print(f"[{a.label}] checkpoint epoch {ck.get('epoch')} on {dev}", flush=True)

    # The split is reproduced exactly as training made it, so the held-out
    # sentences here are the ones this checkpoint never trained on.
    n = sum(1 for _ in open(a.cell_ids))
    n_tr, n_va = int(n * 0.8), int(n * 0.1)
    g = torch.Generator().manual_seed(a.seed)
    tr, va, te = torch.utils.data.random_split(
        range(n), [n_tr, n_va, n - n_tr - n_va], generator=g)
    eval_idx = set((va if a.split == "val" else te).indices)
    train_idx = set(tr.indices)

    lab = {}
    with open(a.metadata, newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        for r in rd:
            lab[r[0]] = r[1]
    ids = [l.strip() for l in open(a.cell_ids)]

    freq = np.zeros(V, dtype=np.float64)
    sents, seen_tr = [], 0
    with open(a.sentences) as fh:
        for i, line in enumerate(fh):
            if i in train_idx and seen_tr < a.freq_samples:
                for t in line.split():
                    j = tok.token2id.get(t)
                    if j is not None:
                        freq[j] += 1
                seen_tr += 1
            elif i in eval_idx and len(sents) < a.n_sent:
                t = lab.get(ids[i])
                if t is not None:
                    sents.append((line.split(), t))
    print(f"[{a.label}] {len(sents)} {a.split} sentences; marginal from {seen_tr} "
          f"training sentences", flush=True)

    freq[:NUM_SPECIAL_TOKENS] = -1.0
    freq_order = np.argsort(-freq)

    rng = np.random.default_rng(a.seed)
    rec_model, rec_freq, rec_rand = [], [], []

    for tokens, celltype in sents:
        t = list(tokens)
        rng.shuffle(t)
        t = t[: a.max_length]
        tid = tok.encode(t)
        L = len(tid)
        k = max(1, int(L * a.mask_ratio))
        pos = rng.choice(L, size=k, replace=False)

        inp = list(tid)
        labels = [-100] * L
        for p in pos:
            labels[p] = tid[p]
            inp[p] = tok.mask_token_id          # mask_prob = 1.0, no copy path

        pad = a.max_length - L
        ii = torch.tensor([inp + [tok.pad_token_id] * pad], device=dev)
        ll = torch.tensor([labels + [-100] * pad], device=dev)
        am = torch.tensor([[1] * L + [0] * pad], device=dev)
        ti = torch.tensor([tok.encode_tissue(celltype)], device=dev)

        with torch.no_grad():
            out = model(input_ids=ii, attention_mask=am, labels=ll,
                        tissue_labels=ti, set_completion=True)
        rec_model.append(set_recall_at_m(out["set_logits"].float(), ii, ll, am)["recall_at_m"])

        hidden = set(tid[p] for p in pos)
        visible = set(tid) - hidden
        M = len(hidden)
        # the same exclusion the model is held to, so the baseline answers the
        # same question rather than an easier one
        kf = [x for x in freq_order if x not in visible][:M]
        rec_freq.append(len(hidden & set(kf)) / M)
        rec_rand.append(M / max(V - len(visible) - NUM_SPECIAL_TOKENS, 1))

    res = {
        "label": a.label,
        "checkpoint": a.model_path,
        "corpus": a.sentences,
        "split": a.split,
        "n_sentences": len(sents),
        "recall_at_m_model": float(np.mean(rec_model)),
        "recall_at_m_marginal": float(np.mean(rec_freq)),
        "recall_at_m_random": float(np.mean(rec_rand)),
        "lift_over_marginal": float(np.mean(rec_model) / np.mean(rec_freq)),
        "protocol": "mask_prob=1.0, mask_ratio=0.15, visible+special excluded from contention",
    }
    print(json.dumps(res, indent=2), flush=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
