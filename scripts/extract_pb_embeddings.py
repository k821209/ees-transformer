"""Extract per-pseudo-bulk encoder embeddings from the trained EES-Transformer V2.

Unlike scripts/extract_tissue_features.py — which only reads the 31×768 cell-type
embedding *parameter* table (one vector per cell type, no data) — this script runs
real forward inference on each of the 181,660 pseudo-bulks and saves the 768-dim
mean-pooled output of the tissue (cell-type) classification branch:

    tokens -> shared encoder (4 layers) -> tissue branch (2 layers) -> mean-pool -> 768-dim

These are the sample-level representations that the linear classification head
uses to predict cell type. Visualizing them is what produces the proper
"single-cell tissue UMAP" with biological grouping.

Inputs:
    --model_path        output/.../best_model.pt
    --vocab_file        data/ees_vocab.txt
    --tissue_vocab_file data/celltype_vocab_clean.txt
    --sentences_file    data/ees_sentences_pb.txt
    --sample_ids_file   data/ees_cell_ids_pb.txt
    --tissue_file       data/cell_metadata_pb.csv
    --output_dir        output/.../pb_embeddings/
    --batch_size        default 32
    --max_length        default 1024 (matches training)
    --max_samples       optional cap (debug)

Outputs (in output_dir):
    pb_embeddings.npz   {"embeddings": (N, 768), "cell_types": (N,), "sample_ids": (N,)}
    pb_predictions.csv  per-PB predicted vs true cell type + confidence (Fig 2 data)
    summary.txt         per-cell-type sample counts, accuracy, etc.

Run via the harness submit_remote_job (handles nohup + analysis_runs tracking).
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Project root (contains src/) is the parent of scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--vocab_file", required=True)
    p.add_argument("--tissue_vocab_file", required=True)
    p.add_argument("--sentences_file", required=True)
    p.add_argument("--sample_ids_file", required=True)
    p.add_argument("--tissue_file", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--max_samples", type=int, default=None,
                   help="Cap for debug; None = all")
    p.add_argument("--num_workers", type=int, default=2)
    args = p.parse_args()

    from src.model.ees_transformer_v2 import create_ees_v2_model
    from src.data.ees_dataset_tissue import (
        EESTokenizerWithTissue, EESDatasetWithTissue,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ---- Model (use factory; checkpoint config has extra training-args fields) ----
    print(f"\nLoading model from {args.model_path}...")
    ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
    raw_cfg = ckpt["config"]
    model = create_ees_v2_model(
        vocab_size=raw_cfg["vocab_size"],
        num_tissues=raw_cfg["num_tissues"],
        model_size=raw_cfg["model_size"],
        output_attentions=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    cfg = model.config
    print(f"  Params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
    print(f"  Vocab: {cfg.vocab_size}, num_tissues: {cfg.num_tissues}, hidden_size: {cfg.hidden_size}")

    # ---- Tokenizer + dataset (no masking) ----
    print(f"\nLoading tokenizer + dataset...")
    tok = EESTokenizerWithTissue(args.vocab_file, args.tissue_vocab_file)
    print(f"  Tokenizer: {tok.vocab_size} tokens, {tok.num_tissues} cell types")
    ds = EESDatasetWithTissue(
        sentences_file=args.sentences_file,
        sample_ids_file=args.sample_ids_file,
        tissue_file=args.tissue_file,
        tokenizer=tok,
        max_length=args.max_length,
        mask_ratio=0.0,           # NO MASKING during inference
        shuffle_tokens=False,     # keep token order stable
    )
    n_total = len(ds)
    if args.max_samples is not None and args.max_samples < n_total:
        # Truncate the dataset to first N samples (deterministic)
        ds.sentences = ds.sentences[: args.max_samples]
        ds.tissue_labels = ds.tissue_labels[: args.max_samples]
        print(f"  Capped to {len(ds)} of {n_total} samples (debug)")
    print(f"  Total PBs: {len(ds)}")

    # ---- Build sample_id list (parallel to sentences) ----
    sample_ids = []
    with open(args.sample_ids_file) as f_ids, open(args.sentences_file) as f_sent:
        for sid, sent in zip(f_ids, f_sent):
            if sent.strip():
                sample_ids.append(sid.strip())
    if args.max_samples is not None and args.max_samples < len(sample_ids):
        sample_ids = sample_ids[: args.max_samples]
    # NOTE: EESDatasetWithTissue drops sentences with no tissue match; sample_ids
    # may not match 1:1. Re-derive sample_ids from the dataset by re-pairing.
    # Simpler: build sample_ids in same order as ds.sentences via the same logic.
    print(f"  Sample IDs loaded: {len(sample_ids)} (may differ from len(ds) if some were filtered)")

    # If counts differ, fall back to integer indices.
    if len(sample_ids) != len(ds):
        print(f"  WARN: sample_id count ({len(sample_ids)}) != dataset size ({len(ds)}).")
        print(f"        Using PB_<idx> placeholders for sample_ids.")
        sample_ids = [f"PB_{i}" for i in range(len(ds))]

    # Custom collate: pad to max length in batch, no masking artefacts
    pad_id = cfg.pad_token_id

    def collate(batch):
        # Use the dataset's own attention mask. Rebuilding it from the tensor
        # length marks every position real, and the dataset has already padded
        # to max_length, so every [PAD] would be attended to and pooled over --
        # at a 2,048 window and a mean sentence of 996 tokens, half the input
        # the model saw would be padding.
        input_ids = torch.stack([item["input_ids"] for item in batch])
        attn_mask = torch.stack([item["attention_mask"] for item in batch])
        tissue_lbl = torch.stack([item["tissue_label"] for item in batch])
        keep = int(attn_mask.sum(dim=1).max().item())
        return {"input_ids": input_ids[:, :keep],
                "attention_mask": attn_mask[:, :keep],
                "tissue_label": tissue_lbl}

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate, pin_memory=True,
    )

    # ---- Inference ----
    n_samples = len(ds)
    hidden_dim = cfg.hidden_size
    embeddings = np.empty((n_samples, hidden_dim), dtype=np.float32)
    cell_types_idx = np.empty(n_samples, dtype=np.int32)
    pred_idx = np.empty(n_samples, dtype=np.int32)
    pred_conf = np.empty(n_samples, dtype=np.float32)

    print(f"\nRunning inference on {n_samples} PBs (batch={args.batch_size}, L={args.max_length})...")
    cursor = 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn_mask = batch["attention_mask"].to(device, non_blocking=True)
            tissue_lbl = batch["tissue_label"]

            out = model(input_ids=input_ids, attention_mask=attn_mask)
            pooled = out["tissue_pooled"].cpu().numpy()          # (B, 768)
            logits = out["tissue_logits"]                        # (B, num_tissues)
            probs = F.softmax(logits, dim=-1)
            conf, pred = probs.max(dim=-1)

            B = pooled.shape[0]
            embeddings[cursor : cursor + B] = pooled
            cell_types_idx[cursor : cursor + B] = tissue_lbl.numpy()
            pred_idx[cursor : cursor + B] = pred.cpu().numpy()
            pred_conf[cursor : cursor + B] = conf.cpu().numpy()
            cursor += B

            # Free CUDA cache periodically to avoid fragmentation
            if bi % 100 == 99:
                torch.cuda.empty_cache()

            if bi % 50 == 0 or cursor == n_samples:
                pct = 100.0 * cursor / n_samples
                if device.type == "cuda":
                    mem_gb = torch.cuda.memory_allocated() / 1e9
                    mem_max = torch.cuda.max_memory_allocated() / 1e9
                    print(f"  [{cursor:>6}/{n_samples}] ({pct:5.1f}%)  GPU mem={mem_gb:.1f}/{mem_max:.1f} GiB", flush=True)
                else:
                    print(f"  [{cursor:>6}/{n_samples}] ({pct:5.1f}%)", flush=True)

    # ---- Save ----
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Decode cell-type names
    tissue_names = [tok.decode_tissue(i) for i in range(tok.num_tissues)]
    cell_types = np.array([tissue_names[i] for i in cell_types_idx])
    pred_names = np.array([tissue_names[i] for i in pred_idx])

    np.savez_compressed(
        out_dir / "pb_embeddings.npz",
        embeddings=embeddings,
        cell_types=cell_types,
        sample_ids=np.array(sample_ids, dtype=object),
        cell_type_index=cell_types_idx,
        pred_index=pred_idx,
        pred_confidence=pred_conf,
        tissue_vocab=np.array(tissue_names, dtype=object),
    )
    print(f"\nSaved embeddings: {out_dir / 'pb_embeddings.npz'}")
    print(f"  Shape: {embeddings.shape}, dtype={embeddings.dtype}")

    # Per-PB predictions CSV
    import csv
    pred_csv = out_dir / "pb_predictions.csv"
    with open(pred_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "true_cell_type", "predicted_cell_type", "confidence", "correct"])
        for sid, t, p, c in zip(sample_ids, cell_types, pred_names, pred_conf):
            w.writerow([sid, t, p, f"{c:.4f}", int(t == p)])
    print(f"Saved predictions: {pred_csv}")

    # Summary
    n_correct = int((cell_types == pred_names).sum())
    acc = n_correct / n_samples
    summary = out_dir / "summary.txt"
    with open(summary, "w") as f:
        print(f"Total PBs: {n_samples}", file=f)
        print(f"Overall accuracy: {acc:.4%} ({n_correct}/{n_samples})", file=f)
        print(f"\nPer-cell-type sample counts and accuracy:", file=f)
        for ti, name in enumerate(tissue_names):
            mask = cell_types_idx == ti
            n = int(mask.sum())
            if n == 0:
                continue
            ti_acc = float((pred_idx[mask] == ti).sum()) / n
            print(f"  {name:<32} n={n:>6}  acc={ti_acc:.4%}", file=f)
    print(f"Saved summary: {summary}")
    print(f"\nOverall accuracy: {acc:.4%}")


if __name__ == "__main__":
    main()
