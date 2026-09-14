"""Extract the SHARED encoder's representation, before either branch.

WHAT THIS IS FOR. Asking whether the generative branch improves cell-type
transfer conflates two things: the quality of the shared representation, and the
classification head that was trained end-to-end on top of it. A model can have a
better representation and a worse head. The claim under test -- that the dual
path broadens what the shared encoder learns -- is about the representation, so
it has to be read off the fork point (layer 4 output, mean-pooled over real
tokens) rather than off the class logits.

The probe that follows is deliberately linear and fitted on a study NEITHER
model trained on: if the generative objective leaves the shared encoder carrying
more usable structure, a linear readout of that structure should be better, in a
setting where neither model's own head has any advantage.
"""
import argparse, csv, os, re, sys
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
    p.add_argument("--complement", action="store_true",
                   help="Extract the TRAINING studies instead of the held-out "
                        "one, i.e. every study except --holdout_study. This is "
                        "what a probe must be fitted on for a leave-one-study-"
                        "out test: the held-out study then supplies no labels "
                        "at all, exactly as it supplies none to the trained "
                        "head.")
    p.add_argument("--max_samples", type=int, default=0,
                   help="cap the number extracted (0 = no cap); a linear probe "
                        "on 768 dimensions saturates long before the full set")
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    a = parse_args()
    from src.data.ees_dataset_tissue import EESTokenizerWithTissue
    from src.model.ees_transformer_v2 import create_ees_v2_model

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = EESTokenizerWithTissue(a.vocab, a.celltype_vocab)
    ck = torch.load(a.model_path, map_location=dev, weights_only=False)
    if "config" in ck:
        cfg = ck["config"]
    else:
        import json
        cfg = json.load(open(os.path.join(os.path.dirname(a.model_path), "config.json")))
    model = create_ees_v2_model(
        vocab_size=cfg["vocab_size"], num_tissues=cfg["num_tissues"],
        model_size=cfg.get("model_size", "large"), output_attentions=False).to(dev)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    lab = {}
    with open_text(a.metadata, newline="") as fh:
        rd = csv.reader(fh); next(rd)
        for r in rd:
            lab[r[0]] = r[1]
    ids = [l.strip() for l in open_text(a.cell_ids)]

    def shared_pooled(ii, am):
        """Run the embedding and the four shared layers, then mean-pool.

        Stops at the fork: neither branch's layers and neither head is applied,
        so what comes out is what both branches were handed.
        """
        e = model.token_embeddings(ii)
        h = model.embedding_dropout(model.embedding_norm(e))
        for layer in model.shared_layers:
            h, _ = layer(h, am, False)
        m = am.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)

    rng = np.random.default_rng(42)
    picked = 0
    stride = 1
    if a.max_samples:
        n_side = sum(1 for sid in ids
                     if _STUDY.match(sid)
                     and ((_STUDY.match(sid).group(1) == a.holdout_study)
                          != bool(a.complement)))
        stride = max(1, n_side // a.max_samples)
        print(f"  sampling every {stride} th of {n_side:,} eligible lines",
              flush=True)
    X, Y, S = [], [], []
    batch, meta = [], []

    def flush():
        if not batch:
            return
        L = min(a.max_length, max(len(t) for t in batch))
        ii = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
        am = torch.zeros((len(batch), L), dtype=torch.long)
        for r, t in enumerate(batch):
            t = t[:L]
            ii[r, :len(t)] = torch.tensor(t); am[r, :len(t)] = 1
        with torch.no_grad():
            v = shared_pooled(ii.to(dev), am.to(dev)).float().cpu().numpy()
        X.append(v)
        for sid, l in meta:
            Y.append(l); S.append(sid)
        batch.clear(); meta.clear()

    with open_text(a.sentences) as fh:
        for i, line in enumerate(fh):
            sid = ids[i]
            m = _STUDY.match(sid)
            if not m:
                continue
            in_holdout = (m.group(1) == a.holdout_study)
            if a.complement == in_holdout:
                continue
            if a.max_samples and stride > 1 and (i % stride):
                # The corpus is written in cell-type order, so taking the first
                # N lines samples the alphabetically-early classes and nothing
                # else -- an earlier run of this script got 10 of the 31 types
                # that way. Step through the file instead of truncating it.
                continue
            l = lab.get(sid)
            if l is None:
                continue
            t = line.split()
            if len(t) > a.max_length:
                rng.shuffle(t); t = t[:a.max_length]
            batch.append(tok.encode(t)); meta.append((sid, l)); picked += 1
            if len(batch) >= a.batch_size:
                flush()
    flush()

    X = np.concatenate(X, axis=0)
    np.savez_compressed(a.out, X=X, y=np.array(Y, dtype=object),
                        sample_id=np.array(S, dtype=object))
    print(f"shared-encoder representations: {X.shape} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
