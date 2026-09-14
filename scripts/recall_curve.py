"""recall@K over a range of K, not just at K = M.

recall@M asks for exactly as many candidates as there are answers, which makes
precision and recall the same number and is the strictest single point on the
curve. It says nothing about how the ranking degrades: a model that puts every
hidden member at rank 100-200 scores the same at M as one that scatters them
through the whole vocabulary.

Widening K answers the question a user of the model would actually ask -- how
many candidates must I look at to recover most of the hidden set -- and the
denominator stays M throughout, so the numbers remain fractions of the answer
set rather than of the guess budget.

The class-conditional marginal is carried along at every K, because a curve that
rises with K is not evidence of anything unless the baseline's curve rises more
slowly. Random expectation is (K - overlap with visible) / candidates, reported
as the floor.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model.set_completion import NUM_SPECIAL_TOKENS, build_set_targets

KS = [50, 100, 200, 400, 800, 1600, 3200]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--sentences", required=True)
    p.add_argument("--cell_ids", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--vocab", default="data/ees_vocab.txt")
    p.add_argument("--celltype_vocab", default="data/celltype_vocab_clean.txt")
    p.add_argument("--label", required=True)
    p.add_argument("--n_sent", type=int, default=1500)
    p.add_argument("--freq_samples", type=int, default=60000)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--mask_ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="/tmp/recall_curve.json")
    return p.parse_args()


def main():
    a = parse_args()
    from collections import defaultdict

    from src.data.ees_dataset_tissue import EESTokenizerWithTissue
    from src.model.ees_transformer_v2 import create_ees_v2_model

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = EESTokenizerWithTissue(a.vocab, a.celltype_vocab)
    V = tok.vocab_size

    ck = torch.load(a.model_path, map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = create_ees_v2_model(
        vocab_size=cfg["vocab_size"], num_tissues=cfg["num_tissues"],
        model_size=cfg.get("model_size", "large"), output_attentions=False).to(dev)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    n = sum(1 for _ in open(a.cell_ids))
    n_tr, n_va = int(n * 0.8), int(n * 0.1)
    g = torch.Generator().manual_seed(a.seed)
    tr, va, te = torch.utils.data.random_split(
        range(n), [n_tr, n_va, n - n_tr - n_va], generator=g)
    test_idx, train_idx = set(te.indices), set(tr.indices)

    lab = {}
    with open(a.metadata, newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        for r in rd:
            lab[r[0]] = r[1]
    ids = [l.strip() for l in open(a.cell_ids)]

    # The corpus is written in cell-type order, so taking the first n_sent test
    # lines samples the alphabetically-early classes and nothing else. Choose the
    # evaluation lines up front, at random across the whole test split, and scan
    # every training line for the frequency table rather than the first N.
    rsel = np.random.default_rng(a.seed)
    test_sorted = np.array(sorted(test_idx))
    pick = set(rsel.choice(test_sorted,
                           size=min(a.n_sent, len(test_sorted)),
                           replace=False).tolist())

    freq_by_class = defaultdict(lambda: np.zeros(V, dtype=np.float64))
    sents, seen = [], 0
    with open(a.sentences) as fh:
        for i, line in enumerate(fh):
            ct = lab.get(ids[i])
            if ct is None:
                continue
            if i in train_idx:
                arr = freq_by_class[ct]
                for t in line.split():
                    j = tok.token2id.get(t)
                    if j is not None:
                        arr[j] += 1
                seen += 1
            elif i in pick:
                sents.append((line.split(), ct))
    print(f"[{a.label}] {len(sents)} test sentences, per-class marginal from {seen}",
          flush=True)

    order_by_class = {}
    for ct, arr in freq_by_class.items():
        arr = arr.copy()
        arr[:NUM_SPECIAL_TOKENS] = -1.0
        order_by_class[ct] = np.argsort(-arr)

    rng = np.random.default_rng(a.seed)
    hit_m = {k: [] for k in KS}
    hit_f = {k: [] for k in KS}
    hit_r = {k: [] for k in KS}
    at_m_model, at_m_freq, Ms = [], [], []

    for tokens, ct in sents:
        t = list(tokens)
        rng.shuffle(t)
        overflow = t[a.max_length:]          # members the window cannot hold
        t = t[: a.max_length]
        tid = tok.encode(t)
        extra = tok.encode(overflow) if overflow else []
        ex_t = (torch.tensor([extra], device=dev) if extra
                else torch.full((1, 1), -1, dtype=torch.long, device=dev))
        L = len(tid)
        k = max(1, int(L * a.mask_ratio))
        pos = rng.choice(L, size=k, replace=False)

        inp, labels = list(tid), [-100] * L
        for p in pos:
            labels[p] = tid[p]
            inp[p] = tok.mask_token_id

        pad = a.max_length - L
        ii = torch.tensor([inp + [tok.pad_token_id] * pad], device=dev)
        ll = torch.tensor([labels + [-100] * pad], device=dev)
        am = torch.tensor([[1] * L + [0] * pad], device=dev)
        ti = torch.tensor([tok.encode_tissue(ct)], device=dev)

        with torch.no_grad():
            out = model(input_ids=ii, attention_mask=am, labels=ll,
                        tissue_labels=ti, set_completion=True, extra_ids=ex_t)
        logits = out["set_logits"].float()
        target, weight = build_set_targets(ii, ll, am, V, ex_t)
        # weight == 0 marks visible tokens and specials: out of contention
        scores = logits.masked_fill(weight == 0, float("-inf"))[0]

        hidden_ids = set(tid[p] for p in pos) | set(extra)
        visible = set(tid) - set(tid[p] for p in pos)
        M = len(hidden_ids)
        Ms.append(M)
        n_cand = max(V - len(visible) - NUM_SPECIAL_TOKENS, 1)

        oc = order_by_class.get(ct)
        kf_all = [x for x in oc if x not in visible] if oc is not None else []

        order = torch.argsort(scores, descending=True).tolist()
        at_m_model.append(len(hidden_ids & set(order[:M])) / M)
        if kf_all:
            at_m_freq.append(len(hidden_ids & set(kf_all[:M])) / M)

        for K in KS:
            hit_m[K].append(len(hidden_ids & set(order[:K])) / M)
            if kf_all:
                hit_f[K].append(len(hidden_ids & set(kf_all[:K])) / M)
            # a blind draw of K from the candidates recovers K/n_cand of them
            hit_r[K].append(min(1.0, K / n_cand))

    def mean(x):
        return float(np.mean(x)) if x else None

    res = {
        "label": a.label,
        "checkpoint": a.model_path,
        "n_sentences": len(sents),
        "M_mean": float(np.mean(Ms)),
        "M_median": float(np.median(Ms)),
        "recall_at_M": {"model": mean(at_m_model), "marginal_given_class": mean(at_m_freq)},
        "curve": {
            str(K): {
                "model": mean(hit_m[K]),
                "marginal_given_class": mean(hit_f[K]),
                "random": mean(hit_r[K]),
            }
            for K in KS
        },
    }
    print(json.dumps(res, indent=2), flush=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
