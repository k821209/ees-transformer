"""Per-class cell-type accuracy for a checkpoint, over a chosen split.

Reports the figures the Results section quotes: overall accuracy, how many
classes are error-free, the weakest class, and the mean softmax confidence.
Inference is unmasked and unshuffled; the classification branch never sees a
label under any setting, so what is measured is whether the expression pattern
alone separates the classes.
"""
import argparse, csv, json, os, sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ap = argparse.ArgumentParser()
ap.add_argument("--model_path", required=True)
ap.add_argument("--sentences", required=True)
ap.add_argument("--cell_ids", required=True)
ap.add_argument("--metadata", required=True)
ap.add_argument("--vocab", default="data/ees_vocab.txt")
ap.add_argument("--celltype_vocab", default="data/celltype_vocab_clean.txt")
ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
ap.add_argument("--max_length", type=int, default=2048)
ap.add_argument("--batch_size", type=int, default=16)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--mask_ratio", type=float, default=0.0,
                help="Fraction of a sentence's tokens replaced by [MASK] before "
                     "inference. 0 means none at all.")
ap.add_argument("--force_one_mask", action="store_true",
                help="Mask exactly one token even when mask_ratio is 0. This "
                     "reproduces the dataset's max(1, int(L*ratio)) rule, which "
                     "masks a token during runs whose stated setting is no "
                     "masking; the recorded Figure 2/3 and held-out numbers were "
                     "produced under it.")
ap.add_argument("--mask_seed", type=int, default=0,
                help="Seed for the mask positions. The original path used an "
                     "unseeded random.sample, so its masked positions could not "
                     "be reproduced between runs.")
ap.add_argument("--out", default="/tmp/eval_classify.json")
a = ap.parse_args()

from src.data.ees_dataset_tissue import EESTokenizerWithTissue
from src.model.ees_transformer_v2 import create_ees_v2_model
from src.data.text_io import open_text

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = EESTokenizerWithTissue(a.vocab, a.celltype_vocab)
ck = torch.load(a.model_path, map_location=dev, weights_only=False)
cfg = ck["config"]
model = create_ees_v2_model(vocab_size=cfg["vocab_size"], num_tissues=cfg["num_tissues"],
                            model_size=cfg.get("model_size", "large"),
                            output_attentions=False).to(dev).eval()
model.load_state_dict(ck["model_state_dict"])
print(f"checkpoint epoch {ck.get('epoch')} on {dev}, split={a.split}", flush=True)

n = sum(1 for _ in open_text(a.cell_ids))
n_tr, n_va = int(n * 0.8), int(n * 0.1)
g = torch.Generator().manual_seed(a.seed)
tr, va, te = torch.utils.data.random_split(range(n), [n_tr, n_va, n - n_tr - n_va], generator=g)
want = {"train": set(tr.indices), "val": set(va.indices),
        "test": set(te.indices), "all": set(range(n))}[a.split]

lab = {}
with open_text(a.metadata, newline="") as fh:
    rd = csv.reader(fh); next(rd)
    for r in rd:
        lab[r[0]] = r[1]
ids = [l.strip() for l in open_text(a.cell_ids)]

items = []
with open_text(a.sentences) as fh:
    for i, line in enumerate(fh):
        if i not in want:
            continue
        ct = lab.get(ids[i])
        if ct is None:
            continue
        y = tok.encode_tissue(ct)
        if y >= 0:
            items.append((ct, y, tok.encode(line.split())[: a.max_length]))
print(f"  {len(items):,} samples", flush=True)

import random
rng = random.Random(a.mask_seed)
MASK = tok.mask_token_id
n_masked_total = 0

def apply_mask(t):
    global n_masked_total
    k = int(len(t) * a.mask_ratio)
    if a.force_one_mask:
        k = max(1, k)
    if k <= 0:
        return t
    t = list(t)
    for q in rng.sample(range(len(t)), min(k, len(t))):
        t[q] = MASK
    n_masked_total += min(k, len(t))
    return t

per = defaultdict(lambda: [0, 0])
conf_sum = 0.0
ok = 0
for s0 in range(0, len(items), a.batch_size):
    ch = items[s0: s0 + a.batch_size]
    masked = [apply_mask(t) for _, _, t in ch]
    ii = torch.tensor([t + [tok.pad_token_id] * (a.max_length - len(t)) for t in masked], device=dev)
    am = torch.tensor([[1] * len(t) + [0] * (a.max_length - len(t)) for _, _, t in ch], device=dev)
    with torch.no_grad():
        p = torch.softmax(model(input_ids=ii, attention_mask=am)["tissue_logits"].float(), -1)
    top = p.max(-1)
    for j, (ct, y, _) in enumerate(ch):
        per[ct][1] += 1
        conf_sum += float(top.values[j])
        if int(top.indices[j]) == y:
            ok += 1; per[ct][0] += 1
    if (s0 // a.batch_size) % 200 == 0:
        print(f"    {s0:,}/{len(items):,}", flush=True)

acc = {k: v[0] / v[1] for k, v in per.items()}
perfect = [k for k, v in per.items() if v[0] == v[1]]
weakest = min(acc, key=acc.get)
res = {
    "checkpoint": a.model_path, "split": a.split, "n": len(items), "correct": ok,
    "mask_ratio": a.mask_ratio, "force_one_mask": a.force_one_mask,
    "mask_seed": a.mask_seed, "tokens_masked_total": n_masked_total,
    "accuracy": ok / len(items), "mean_confidence": conf_sum / len(items),
    "classes": len(per), "classes_error_free": len(perfect),
    "weakest_class": weakest, "weakest_accuracy": acc[weakest],
    "weakest_n": per[weakest][1],
    "per_class": {k: {"correct": v[0], "n": v[1], "acc": v[0] / v[1]} for k, v in sorted(per.items())},
}
print(f"\n  masking: ratio={a.mask_ratio} force_one={a.force_one_mask} "
      f"-> {n_masked_total:,} tokens masked over {len(items):,} samples")
print(f"  {ok:,}/{len(items):,} = {100*res['accuracy']:.4f}%   mean confidence {res['mean_confidence']:.4f}")
print(f"  {len(perfect)} of {len(per)} classes error-free")
print(f"  weakest: {weakest} (n={per[weakest][1]}) at {100*acc[weakest]:.2f}%")
json.dump(res, open(a.out, "w"), indent=2)
print(f"wrote {a.out}")
