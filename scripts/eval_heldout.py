"""Classify the held-out-cell pseudo-bulks with a trained checkpoint.

These pseudo-bulks are built only from cells that enter no training pseudo-bulk,
pooled disjointly so no cell is shared with training or with another held-out
pseudo-bulk. The ordinary test split cannot answer this question: because each
cell is pooled about five times, a test pseudo-bulk almost always contains cells
that also occur in training.

Inference matches training except that nothing is masked and token order is not
shuffled -- the classification branch never sees a label under either setting,
so the only thing being measured is whether the expression pattern is enough.

The Wilson interval is reported rather than the normal approximation because it
stays informative when the observed accuracy is 1.
"""
import argparse, csv, json, math, os, sys
from collections import Counter, defaultdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--heldout_dir", required=True)
    ap.add_argument("--vocab", default="data/ees_vocab.txt")
    ap.add_argument("--celltype_vocab", default="data/celltype_vocab_clean.txt")
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--batch_size", type=int, default=1,
                    help="Samples per forward. With a correct attention mask this "
                         "should not change any prediction; it is exposed so that "
                         "can be checked rather than assumed.")
    ap.add_argument("--exact_attention", action="store_true",
                    help="Build the model so every layer materialises the attention "
                         "matrix. Numerically this is the pre-SDPA path; use it to "
                         "check whether a result depends on the fused kernel.")
    ap.add_argument("--out", default="/tmp/eval_heldout.json")
    a = ap.parse_args()

    from src.data.ees_dataset_tissue import EESTokenizerWithTissue
    from src.model.ees_transformer_v2 import create_ees_v2_model

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = EESTokenizerWithTissue(a.vocab, a.celltype_vocab)
    ck = torch.load(a.model_path, map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = create_ees_v2_model(vocab_size=cfg["vocab_size"], num_tissues=cfg["num_tissues"],
                                model_size=cfg.get("model_size", "large"),
                                output_attentions=a.exact_attention).to(dev)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    print(f"checkpoint epoch {ck.get('epoch')} on {dev}", flush=True)

    lab = {}
    with open(os.path.join(a.heldout_dir, "heldout_metadata.csv"), newline="") as fh:
        rd = csv.reader(fh); next(rd)
        for r in rd:
            lab[r[0]] = r[1]

    ids = [l.strip() for l in open(os.path.join(a.heldout_dir, "heldout_cell_ids.txt"))]
    sents = [l.split() for l in open(os.path.join(a.heldout_dir, "heldout_sentences.txt"))]
    assert len(ids) == len(sents), f"{len(ids)} ids vs {len(sents)} sentences"

    items = []
    for pid, toks in zip(ids, sents):
        truth = lab.get(pid)
        if truth is None:
            continue
        y = tok.encode_tissue(truth)
        if y < 0:
            continue
        items.append((pid, truth, y, tok.encode(toks)[: a.max_length]))

    per = defaultdict(lambda: [0, 0])
    confs, wrong = [], []
    n_ok = n = 0
    for s0 in range(0, len(items), a.batch_size):
        chunk = items[s0: s0 + a.batch_size]
        ii = torch.tensor([t + [tok.pad_token_id] * (a.max_length - len(t))
                           for _, _, _, t in chunk], device=dev)
        am = torch.tensor([[1] * len(t) + [0] * (a.max_length - len(t))
                           for _, _, _, t in chunk], device=dev)
        with torch.no_grad():
            out = model(input_ids=ii, attention_mask=am)
        probs = torch.softmax(out["tissue_logits"].float(), -1)
        for j, (pid, truth, y, _) in enumerate(chunk):
            pr = probs[j]
            pred = int(pr.argmax())
            confs.append(float(pr[pred]))
            n += 1
            per[truth][1] += 1
            if pred == y:
                n_ok += 1; per[truth][0] += 1
            else:
                name = tok.id2tissue.get(pred, pred)
                wrong.append((pid, truth, name))

    lo, hi = wilson(n_ok, n)
    perfect = sum(1 for c in per.values() if c[0] == c[1])
    res = {
        "checkpoint": a.model_path,
        "heldout_dir": a.heldout_dir,
        "n": n, "correct": n_ok,
        "accuracy": n_ok / n if n else 0.0,
        "wilson95": [lo, hi],
        "mean_confidence": sum(confs) / len(confs) if confs else 0.0,
        "cell_types": len(per),
        "cell_types_perfect": perfect,
        "per_cell_type": {k: {"correct": v[0], "n": v[1]} for k, v in sorted(per.items())},
        "misclassified": wrong[:20],
    }
    print(f"\n  {n_ok}/{n} correct = {100*res['accuracy']:.2f}%   Wilson95 "
          f"[{100*lo:.1f}, {100*hi:.1f}]   mean confidence {res['mean_confidence']:.4f}")
    print(f"  {perfect} of {len(per)} cell types with no error")
    if wrong:
        print("  misclassified:")
        for w in wrong[:10]:
            print(f"    {w[0]}  true={w[1]}  pred={w[2]}")
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
