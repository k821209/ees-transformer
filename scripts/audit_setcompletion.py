"""Is the set-completion score measuring set completion, or a cell-type prior?

THE PROBLEM WITH THE FIRST EVALUATION. The MLM branch is cell-type-conditioned:
a learned embedding for the true class is added at every token position. So the
model is told the answer's context. The marginal-frequency baseline it was
compared against was corpus-wide and knew no class. A 6.14x lift over a baseline
denied information the model was given is not a measurement of anything.

THE DEEPER WORRY, which is about the loss rather than the evaluation. The hidden
set is a uniformly random 15% of the sentence, and visible tokens carry weight 0
in the loss. Conditioned on the class, the target is therefore the same in
expectation whichever subset happens to be hidden, so nothing in the objective
requires the model to read the visible tokens at all. Its optimal solution may
be exactly p(gene is extreme | cell type) -- a class prior, not a completion.

Four measurements on the same sentences, same M, same exclusion rule:

  model            the checkpoint, full sentence, true class    (what we reported)
  ctx-ablated      every visible token replaced by [MASK], true class kept, so
                   only sentence length and the class survive
  wrong-class      full sentence, class labels permuted across sentences
  marginal|class   no model: rank by token frequency among TRAINING pseudo-bulks
                   of that same class, which is the baseline that knows what the
                   model knows

Reading:
  ctx-ablated near model      -> the sentence contributes nothing; not completion
  marginal|class near model   -> the model learned the class prior and no more
  both well below model       -> context genuinely carries the score
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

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
    p.add_argument("--n_sent", type=int, default=1500)
    p.add_argument("--freq_samples", type=int, default=60000)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--mask_ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="/tmp/audit_setcompletion.json")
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
        model_size=cfg.get("model_size", "large"), output_attentions=False).to(dev)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    print(f"[{a.label}] epoch {ck.get('epoch')} on {dev}", flush=True)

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

    # Per-class token frequency from TRAINING pseudo-bulks. This is the baseline
    # that knows the class, which is what the model is handed.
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
    print(f"[{a.label}] {len(sents)} test sentences; per-class marginal from "
          f"{seen} training sentences over {len(freq_by_class)} classes", flush=True)

    order_by_class = {}
    for ct, arr in freq_by_class.items():
        arr = arr.copy()
        arr[:NUM_SPECIAL_TOKENS] = -1.0
        order_by_class[ct] = np.argsort(-arr)

    rng = np.random.default_rng(a.seed)
    # class labels permuted across sentences, so every sentence gets some other
    # sentence's class; a derangement is not required, the shuffle is enough
    perm = list(range(len(sents)))
    rng.shuffle(perm)

    r_model, r_ablate, r_wrong, r_marg, r_rand = [], [], [], [], []

    for si, (tokens, ct) in enumerate(sents):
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
        posset = set(pos.tolist())

        labels = [-100] * L
        inp = list(tid)
        for p in pos:
            labels[p] = tid[p]
            inp[p] = tok.mask_token_id

        # context ablation: the visible tokens go too, so length and class remain
        inp_ab = [tok.mask_token_id] * L

        pad = a.max_length - L
        mk = lambda v: torch.tensor([v + [tok.pad_token_id] * pad], device=dev)
        ll = torch.tensor([labels + [-100] * pad], device=dev)
        am = torch.tensor([[1] * L + [0] * pad], device=dev)
        ti = torch.tensor([tok.encode_tissue(ct)], device=dev)
        ti_wrong = torch.tensor([tok.encode_tissue(sents[perm[si]][1])], device=dev)

        with torch.no_grad():
            for store, ii, tt in ((r_model, mk(inp), ti),
                                  (r_ablate, mk(inp_ab), ti),
                                  (r_wrong, mk(inp), ti_wrong)):
                out = model(input_ids=ii, attention_mask=am, labels=ll,
                            tissue_labels=tt, set_completion=True, extra_ids=ex_t)
                store.append(set_recall_at_m(out["set_logits"].float(), ii, ll, am,
                                             ex_t)["recall_at_m"])

        hidden = set(tid[p] for p in pos) | set(extra)
        visible = set(tid) - set(tid[p] for p in pos)
        M = len(hidden)
        oc = order_by_class.get(ct)
        if oc is not None:
            kf = [x for x in oc if x not in visible][:M]
            r_marg.append(len(hidden & set(kf)) / M)
        r_rand.append(M / max(V - len(visible) - NUM_SPECIAL_TOKENS, 1))

    def m(x):
        return float(np.mean(x)) if x else None

    res = {
        "label": a.label,
        "checkpoint": a.model_path,
        "corpus": a.sentences,
        "n_sentences": len(sents),
        "recall_model": m(r_model),
        "recall_context_ablated": m(r_ablate),
        "recall_wrong_class": m(r_wrong),
        "recall_marginal_given_class": m(r_marg),
        "recall_random": m(r_rand),
    }
    res["context_share"] = (
        None if not r_ablate else (m(r_model) - m(r_ablate)) / m(r_model))
    res["lift_over_class_marginal"] = (
        None if not r_marg else m(r_model) / m(r_marg))
    print(json.dumps(res, indent=2), flush=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
