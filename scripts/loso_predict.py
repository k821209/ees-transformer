"""Per-fold predictions on the held-out study, so the LOSO drop can be read.

The training loop reports one aggregate accuracy per fold. That number cannot
distinguish two very different failures:

  the model does not transfer          -- predictions scatter across the space
  the studies disagree on annotation   -- predictions land on a SIBLING label,
                                          e.g. Root cap read as Columella root
                                          cap, which is the same tissue named at
                                          a different granularity

Only the confusion structure separates them, and only the second would mean the
LOSO number understates the model. This writes true vs predicted per pseudo-bulk
so both can be counted.
"""
import argparse
import csv
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.text_io import open_text

_STUDY = re.compile(r"^PB_.+_([A-Z]{3}\d+(?:_\d+)?)_\d+$")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--holdout_study", required=True)
    p.add_argument("--sentences", required=True)
    p.add_argument("--cell_ids", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--vocab", default="data/ees_vocab.txt")
    p.add_argument("--celltype_vocab", default="data/celltype_vocab_clean.txt")
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--restrict_to_present", action="store_true",
                   help="Allow only the cell types the held-out study annotates "
                        "to win, by masking every other logit.")
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    a = parse_args()
    from src.data.ees_dataset_tissue import EESTokenizerWithTissue
    from src.model.ees_transformer_v2 import create_ees_v2_model

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = EESTokenizerWithTissue(a.vocab, a.celltype_vocab)

    ck = torch.load(a.model_path, map_location=dev, weights_only=False)
    # Periodic checkpoints (checkpoint_epoch_N.pt) carry weights and optimiser
    # state but no config block; the run directory's config.json holds the same
    # architecture, so read it from there rather than failing.
    if "config" in ck:
        cfg = ck["config"]
    else:
        import json as _json
        cfg_path = os.path.join(os.path.dirname(a.model_path), "config.json")
        if not os.path.exists(cfg_path):
            sys.exit(f"{a.model_path} has no config block and {cfg_path} is absent")
        cfg = _json.load(open(cfg_path))
        print(f"  (architecture read from {cfg_path}; checkpoint epoch "
              f"{ck.get('epoch')})", flush=True)
    model = create_ees_v2_model(
        vocab_size=cfg["vocab_size"], num_tissues=cfg["num_tissues"],
        model_size=cfg.get("model_size", "large"), output_attentions=False).to(dev)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    lab = {}
    with open_text(a.metadata, newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        for r in rd:
            lab[r[0]] = r[1]

    ids = [l.strip() for l in open_text(a.cell_ids)]
    names = list(tok.tissue_vocab) if hasattr(tok, "tissue_vocab") else None

    # Which class ids the held-out study actually annotates. Built from the
    # scoring metadata, which is the study's own annotation and nothing else.
    allowed_mask = None
    if a.restrict_to_present:
        present = sorted({v for k, v in lab.items()
                          if _STUDY.match(k) and _STUDY.match(k).group(1) == a.holdout_study})
        # NOT `ids`: that name already holds the sample identifiers read from
        # --cell_ids, and rebinding it here replaced them with integers.
        allowed_ids = [tok.encode_tissue(n) for n in present]
        allowed_ids = [i for i in allowed_ids if i >= 0]
        allowed_mask = torch.zeros(cfg["num_tissues"], dtype=torch.bool, device=dev)
        allowed_mask[torch.tensor(allowed_ids, device=dev)] = True
        print(f"  restricted to the {len(allowed_ids)} cell types this study "
              f"annotates", flush=True)

    rows = []
    batch_tok, batch_meta = [], []

    def flush():
        if not batch_tok:
            return
        L = min(a.max_length, max(len(t) for t in batch_tok))
        ii = torch.full((len(batch_tok), L), tok.pad_token_id, dtype=torch.long)
        am = torch.zeros((len(batch_tok), L), dtype=torch.long)
        for r, t in enumerate(batch_tok):
            t = t[:L]
            ii[r, : len(t)] = torch.tensor(t)
            am[r, : len(t)] = 1
        with torch.no_grad():
            out = model(input_ids=ii.to(dev), attention_mask=am.to(dev))
        logits = out["tissue_logits"].float()
        if allowed_mask is not None:
            logits = logits.masked_fill(~allowed_mask, float("-inf"))
        prob = torch.softmax(logits, dim=-1)
        conf, pred = prob.max(dim=-1)
        for (sid, true_name), p, c in zip(batch_meta, pred.tolist(), conf.tolist()):
            rows.append((sid, true_name, p, c))
        batch_tok.clear()
        batch_meta.clear()

    # No masking: this is inference, the setting the model would be used in.
    rng = np.random.default_rng(42)
    with open_text(a.sentences) as fh:
        for i, line in enumerate(fh):
            sid = ids[i]
            m = _STUDY.match(sid)
            if not m or m.group(1) != a.holdout_study:
                continue
            true_name = lab.get(sid)
            if true_name is None:
                continue
            toks = line.split()
            if len(toks) > a.max_length:
                # same rule the dataset uses: shuffle, then cut to the window
                rng.shuffle(toks)
                toks = toks[: a.max_length]
            batch_tok.append(tok.encode(toks))
            batch_meta.append((sid, true_name))
            if len(batch_tok) >= a.batch_size:
                flush()
    flush()

    inv = {}
    for name in {r[1] for r in rows}:
        inv[tok.encode_tissue(name)] = name
    # the head can predict classes absent from the held-out study, so the id
    # list has to come from the vocabulary, not from what was observed
    for name in open(a.celltype_vocab):
        name = name.strip()
        if name:
            j = tok.encode_tissue(name)
            if j >= 0:
                inv[j] = name

    n_ok = 0
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "true_cell_type", "predicted_cell_type",
                    "confidence", "correct"])
        for sid, true_name, p, c in rows:
            pname = inv.get(p, f"<id{p}>")
            ok = int(pname == true_name)
            n_ok += ok
            w.writerow([sid, true_name, pname, f"{c:.4f}", ok])

    print(f"[{a.holdout_study}] {n_ok}/{len(rows)} = "
          f"{100*n_ok/max(len(rows),1):.2f}%  -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
