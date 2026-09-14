"""Top-3 posterior for named held-out pseudo-bulks, under one checkpoint.

A single misclassification says little on its own. What it can say is whether
the call was marginal -- the true class a close second -- or whether the model
was confidently wrong, which would be the more interesting failure.
"""
import argparse, csv, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ap = argparse.ArgumentParser()
ap.add_argument("--model_path", required=True)
ap.add_argument("--heldout_dir", required=True)
ap.add_argument("--ids", nargs="+", required=True)
ap.add_argument("--max_length", type=int, default=2048)
ap.add_argument("--vocab", default="data/ees_vocab.txt")
ap.add_argument("--celltype_vocab", default="data/celltype_vocab_clean.txt")
a = ap.parse_args()

from src.data.ees_dataset_tissue import EESTokenizerWithTissue
from src.model.ees_transformer_v2 import create_ees_v2_model

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = EESTokenizerWithTissue(a.vocab, a.celltype_vocab)
ck = torch.load(a.model_path, map_location=dev, weights_only=False)
cfg = ck["config"]
m = create_ees_v2_model(vocab_size=cfg["vocab_size"], num_tissues=cfg["num_tissues"],
                        model_size=cfg.get("model_size", "large"),
                        output_attentions=False).to(dev).eval()
m.load_state_dict(ck["model_state_dict"])

lab = {}
with open(os.path.join(a.heldout_dir, "heldout_metadata.csv"), newline="") as fh:
    rd = csv.reader(fh); next(rd)
    for r in rd:
        lab[r[0]] = r[1]
ids = [l.strip() for l in open(os.path.join(a.heldout_dir, "heldout_cell_ids.txt"))]
sents = [l.split() for l in open(os.path.join(a.heldout_dir, "heldout_sentences.txt"))]
by = dict(zip(ids, sents))

for pid in a.ids:
    if pid not in by:
        print(f"  {pid}: not in this held-out set"); continue
    t = tok.encode(by[pid])[: a.max_length]
    pad = a.max_length - len(t)
    ii = torch.tensor([t + [tok.pad_token_id] * pad], device=dev)
    am = torch.tensor([[1] * len(t) + [0] * pad], device=dev)
    with torch.no_grad():
        p = torch.softmax(m(input_ids=ii, attention_mask=am)["tissue_logits"].float(), -1)[0]
    top = torch.topk(p, 3)
    truth = lab.get(pid, "?")
    verdict = "correct" if tok.id2tissue.get(int(top.indices[0])) == truth else "WRONG"
    print(f"  {pid}")
    print(f"    truth {truth}   tokens {len(t)}   -> {verdict}")
    for v, i in zip(top.values.tolist(), top.indices.tolist()):
        mark = " <- truth" if tok.id2tissue.get(i) == truth else ""
        print(f"      {v:9.6f}  {tok.id2tissue.get(i)}{mark}")
