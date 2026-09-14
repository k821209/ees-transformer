#!/usr/bin/env python3
"""
Training script for EES Transformer V2 with Dual-Path Architecture.

Key differences from V1 (train_ees_tissue_conditioned.py):
- Uses EESTransformerV2 with separate branches for tissue classification and MLM
- Tissue classifier NEVER sees tissue embedding (fixes circular evaluation issue)
- MLM branch still uses tissue conditioning (valid design)

Architecture:
    Gene Embeddings → Shared Encoder (4 layers)
                         ↓
           ┌─────────────┴─────────────┐
           ↓                           ↓
    Tissue Encoder (2 layers)    [+ Tissue Embedding]
           ↓                           ↓
    Tissue Head                  MLM Encoder (4 layers)
           ↓                           ↓
    Predict Tissue               MLM Head
    (from genes only!)           (tissue-conditioned)

Usage:
    python scripts/train_ees_v2.py \
        --sentences_file data/ees_sentences.txt \
        --sample_ids_file data/ees_sample_ids.txt \
        --tissue_file data/japonica_bulk_tissue.csv \
        --vocab_file data/ees_vocab_bulk.txt \
        --tissue_vocab_file data/tissue_vocab.txt \
        --output_dir ./output \
        --model_size large \
        --batch_size 4 \
        --num_epochs 100
"""

import argparse
import os
import sys
import json
import random
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast
from torch.cuda.amp import GradScaler

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.ees_transformer_v2 import (
    create_ees_v2_model,
    nt_xent_loss,
    EESV2Config
)
from src.data.ees_dataset_tissue import (
    create_ees_tissue_dataloaders,
    EESTokenizerWithTissue
)


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(
    model: nn.Module,
    train_loader,
    optimizer,
    scheduler,
    scaler,
    device: str,
    use_fp16: bool,
    use_contrastive: bool,
    mlm_weight: float,
    tissue_weight: float,
    contrastive_weight: float,
    log_steps: int,
    epoch: int
):
    """Train for one epoch with V2 dual-path model."""
    model.train()

    total_loss = 0
    total_mlm_loss = 0
    total_tissue_loss = 0
    total_contrastive_loss = 0
    total_mlm_correct = 0
    total_mlm_total = 0
    total_tissue_correct = 0
    total_tissue_total = 0

    for step, batch in enumerate(train_loader):
        if use_contrastive:
            # Two views for contrastive learning
            input_ids_1 = batch['input_ids_1'].to(device)
            attention_mask_1 = batch['attention_mask_1'].to(device)
            labels_1 = batch['labels_1'].to(device)
            input_ids_2 = batch['input_ids_2'].to(device)
            attention_mask_2 = batch['attention_mask_2'].to(device)
            labels_2 = batch['labels_2'].to(device)
            tissue_labels = batch['tissue_label'].to(device)

            with autocast('cuda', enabled=use_fp16):
                # Forward pass for both views
                outputs_1 = model(
                    input_ids=input_ids_1,
                    attention_mask=attention_mask_1,
                    labels=labels_1,
                    tissue_labels=tissue_labels,
                    return_contrastive=True
                )
                outputs_2 = model(
                    input_ids=input_ids_2,
                    attention_mask=attention_mask_2,
                    labels=labels_2,
                    tissue_labels=tissue_labels,
                    return_contrastive=True
                )

                # Losses (use .mean() for DataParallel compatibility)
                mlm_loss = (outputs_1['mlm_loss'].mean() + outputs_2['mlm_loss'].mean()) / 2
                tissue_loss = (outputs_1['tissue_loss'].mean() + outputs_2['tissue_loss'].mean()) / 2
                contrastive_loss = nt_xent_loss(
                    outputs_1['contrastive_emb'],
                    outputs_2['contrastive_emb']
                )

                loss = (
                    mlm_weight * mlm_loss +
                    tissue_weight * tissue_loss +
                    contrastive_weight * contrastive_loss
                )

            mlm_logits = outputs_1['mlm_logits']
            tissue_logits = outputs_1['tissue_logits']
            labels = labels_1
        else:
            # Standard training without contrastive
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            tissue_labels = batch['tissue_label'].to(device)

            with autocast('cuda', enabled=use_fp16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    tissue_labels=tissue_labels
                )

                # Use .mean() for DataParallel compatibility
                mlm_loss = outputs['mlm_loss'].mean()
                tissue_loss = outputs['tissue_loss'].mean()
                contrastive_loss = torch.tensor(0.0, device=device)

                loss = mlm_weight * mlm_loss + tissue_weight * tissue_loss

            mlm_logits = outputs['mlm_logits']
            tissue_logits = outputs['tissue_logits']

        # Backward pass
        optimizer.zero_grad()
        if use_fp16:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()

        # Track losses
        total_loss += loss.item()
        total_mlm_loss += mlm_loss.item()
        total_tissue_loss += tissue_loss.item()
        if use_contrastive:
            total_contrastive_loss += contrastive_loss.item()

        # MLM accuracy (masked positions only)
        mask = labels != -100
        if mask.sum() > 0:
            mlm_preds = mlm_logits.argmax(dim=-1)
            total_mlm_correct += (mlm_preds[mask] == labels[mask]).sum().item()
            total_mlm_total += mask.sum().item()

        # Tissue accuracy (FAIR - tissue classifier never sees tissue embedding!)
        tissue_preds = tissue_logits.argmax(dim=-1)
        total_tissue_correct += (tissue_preds == tissue_labels).sum().item()
        total_tissue_total += tissue_labels.size(0)

        # Log progress
        if (step + 1) % log_steps == 0:
            avg_loss = total_loss / (step + 1)
            mlm_acc = total_mlm_correct / max(total_mlm_total, 1)
            tissue_acc = total_tissue_correct / max(total_tissue_total, 1)
            lr = scheduler.get_last_lr()[0]
            print(f"  Step {step+1}/{len(train_loader)}: "
                  f"loss={avg_loss:.4f}, mlm_acc={mlm_acc:.4f}, "
                  f"tissue_acc(FAIR)={tissue_acc:.4f}, lr={lr:.2e}")

    # Return epoch stats
    num_steps = len(train_loader)
    return {
        'loss': total_loss / num_steps,
        'mlm_loss': total_mlm_loss / num_steps,
        'tissue_loss': total_tissue_loss / num_steps,
        'contrastive_loss': total_contrastive_loss / num_steps if use_contrastive else 0,
        'mlm_accuracy': total_mlm_correct / max(total_mlm_total, 1),
        'tissue_accuracy': total_tissue_correct / max(total_tissue_total, 1),
    }


@torch.no_grad()
def evaluate(model: nn.Module, val_loader, device: str, use_fp16: bool):
    """Evaluate on validation set with V2 model."""
    model.eval()

    total_mlm_loss = 0
    total_tissue_loss = 0
    total_mlm_correct = 0
    total_mlm_total = 0
    total_tissue_correct = 0
    total_tissue_total = 0

    for batch in val_loader:
        # Handle both contrastive and non-contrastive datasets
        if 'input_ids_1' in batch:
            input_ids = batch['input_ids_1'].to(device)
            attention_mask = batch['attention_mask_1'].to(device)
            labels = batch['labels_1'].to(device)
        else:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
        tissue_labels = batch['tissue_label'].to(device)

        with autocast('cuda', enabled=use_fp16):
            # V2: Tissue classifier evaluates WITHOUT tissue input (always fair)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                tissue_labels=tissue_labels  # Only used for MLM conditioning
            )

        # Use .mean() for DataParallel compatibility
        total_mlm_loss += outputs['mlm_loss'].mean().item()
        total_tissue_loss += outputs['tissue_loss'].mean().item()

        # MLM accuracy
        mask = labels != -100
        if mask.sum() > 0:
            mlm_preds = outputs['mlm_logits'].argmax(dim=-1)
            total_mlm_correct += (mlm_preds[mask] == labels[mask]).sum().item()
            total_mlm_total += mask.sum().item()

        # Tissue accuracy (FAIR in V2 - classifier never sees tissue!)
        tissue_preds = outputs['tissue_logits'].argmax(dim=-1)
        total_tissue_correct += (tissue_preds == tissue_labels).sum().item()
        total_tissue_total += tissue_labels.size(0)

    num_batches = len(val_loader)
    return {
        'mlm_loss': total_mlm_loss / num_batches,
        'tissue_loss': total_tissue_loss / num_batches,
        'mlm_accuracy': total_mlm_correct / max(total_mlm_total, 1),
        'tissue_accuracy': total_tissue_correct / max(total_tissue_total, 1),
    }


def main():
    parser = argparse.ArgumentParser(
        description='Train EES Transformer V2 with Dual-Path Architecture'
    )

    # Data arguments
    parser.add_argument('--sentences_file', type=str, required=True)
    parser.add_argument('--sample_ids_file', type=str, required=True)
    parser.add_argument('--tissue_file', type=str, required=True)
    parser.add_argument('--vocab_file', type=str, required=True)
    parser.add_argument('--tissue_vocab_file', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./output')

    # Model arguments
    parser.add_argument('--model_size', type=str, default='large',
                        choices=['small', 'medium', 'large'])

    # Training arguments
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--max_length', type=int, default=4096)
    parser.add_argument('--mask_ratio', type=float, default=0.15)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--warmup_steps', type=int, default=1000)

    # Loss weights (adjusted for V2)
    parser.add_argument('--mlm_weight', type=float, default=0.6,
                        help='Weight for MLM loss (default: 0.6)')
    parser.add_argument('--tissue_weight', type=float, default=0.3,
                        help='Weight for tissue classification loss (default: 0.3, increased from V1)')
    parser.add_argument('--contrastive_weight', type=float, default=0.1,
                        help='Weight for contrastive loss (default: 0.1)')
    parser.add_argument('--use_contrastive', action='store_true')

    # Other arguments
    parser.add_argument('--no_fp16', action='store_true')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--log_steps', type=int, default=50)
    parser.add_argument('--save_epochs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=str, default=None)

    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)

    # Create output directory with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(args.output_dir) / f'ees_v2_run_{timestamp}'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    log_file = output_dir / 'training.log'
    csv_log_file = output_dir / 'training_log.csv'

    def log(msg):
        print(msg)
        with open(log_file, 'a') as f:
            f.write(msg + '\n')

    log("=" * 70)
    log("EES Transformer V2: Dual-Path Architecture")
    log("=" * 70)
    log("Key improvement over V1:")
    log("  - Tissue classifier NEVER sees tissue embedding")
    log("  - Tissue accuracy is FAIR (expression-only)")
    log("  - MLM still uses tissue conditioning (valid design)")
    log("=" * 70)
    log(f"\nOutput directory: {output_dir}")
    log(f"Arguments: {vars(args)}")

    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    log(f"Device: {device}")
    if device == 'cuda':
        log(f"GPU: {torch.cuda.get_device_name(0)}")
        log(f"GPU count: {torch.cuda.device_count()}")

    # Create dataloaders
    log("Creating dataloaders...")
    train_loader, val_loader, test_loader, tokenizer = create_ees_tissue_dataloaders(
        sentences_file=args.sentences_file,
        sample_ids_file=args.sample_ids_file,
        tissue_file=args.tissue_file,
        vocab_file=args.vocab_file,
        tissue_vocab_file=args.tissue_vocab_file,
        batch_size=args.batch_size,
        max_length=args.max_length,
        mask_ratio=args.mask_ratio,
        num_workers=args.num_workers,
        use_contrastive=args.use_contrastive,
        seed=args.seed
    )

    log(f"Vocabulary size: {tokenizer.vocab_size}")
    log(f"Number of tissues: {tokenizer.num_tissues}")
    log(f"Train batches: {len(train_loader)}")
    log(f"Val batches: {len(val_loader)}")
    log(f"Test batches: {len(test_loader)}")

    # Create V2 model
    log(f"\nCreating {args.model_size} V2 DUAL-PATH model...")
    model = create_ees_v2_model(
        vocab_size=tokenizer.vocab_size,
        num_tissues=tokenizer.num_tissues,
        model_size=args.model_size,
        output_attentions=False
    )

    num_params = sum(p.numel() for p in model.parameters())
    log(f"Model parameters: {num_params:,}")
    log(f"Layer distribution:")
    log(f"  - Shared encoder: {model.config.num_shared_layers} layers")
    log(f"  - Tissue branch: {model.config.num_tissue_layers} layers")
    log(f"  - MLM branch: {model.config.num_mlm_layers} layers")

    # Multi-GPU
    if torch.cuda.device_count() > 1:
        log(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    model = model.to(device)

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    total_steps = len(train_loader) * args.num_epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.learning_rate,
        total_steps=total_steps,
        pct_start=args.warmup_steps / total_steps
    )

    scaler = GradScaler(enabled=not args.no_fp16)
    use_fp16 = not args.no_fp16

    # Resume if specified
    start_epoch = 0
    best_val_loss = float('inf')
    best_tissue_acc = 0.0

    if args.resume:
        log(f"Resuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        if hasattr(model, 'module'):
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        best_tissue_acc = checkpoint.get('best_tissue_acc', 0.0)

    # Initialize CSV log
    with open(csv_log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'epoch', 'train_loss', 'train_mlm_loss', 'train_tissue_loss',
            'train_mlm_acc', 'train_tissue_acc',
            'val_mlm_loss', 'val_tissue_loss', 'val_mlm_acc', 'val_tissue_acc'
        ])

    # Training loop
    log("\nStarting training...")
    log(f"Loss weights: MLM={args.mlm_weight}, Tissue={args.tissue_weight}, "
        f"Contrastive={args.contrastive_weight}")
    log("=" * 70)
    log("NOTE: Tissue accuracy is FAIR (from expression only, no tissue input)")
    log("=" * 70)

    for epoch in range(start_epoch, args.num_epochs):
        log(f"\n{'='*60}")
        log(f"Epoch {epoch+1}/{args.num_epochs}")
        log(f"{'='*60}")

        # Train
        train_stats = train_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            use_fp16=use_fp16,
            use_contrastive=args.use_contrastive,
            mlm_weight=args.mlm_weight,
            tissue_weight=args.tissue_weight,
            contrastive_weight=args.contrastive_weight,
            log_steps=args.log_steps,
            epoch=epoch
        )

        log(f"Train Loss: {train_stats['loss']:.4f}")
        log(f"Train MLM Loss: {train_stats['mlm_loss']:.4f}")
        log(f"Train Tissue Loss: {train_stats['tissue_loss']:.4f}")
        if args.use_contrastive:
            log(f"Train Contrastive Loss: {train_stats['contrastive_loss']:.4f}")
        log(f"Train MLM Accuracy: {train_stats['mlm_accuracy']:.4f}")
        log(f"Train Tissue Accuracy (FAIR): {train_stats['tissue_accuracy']:.4f}")

        # Validate
        val_stats = evaluate(model, val_loader, device, use_fp16)

        log(f"Val MLM Loss: {val_stats['mlm_loss']:.4f}")
        log(f"Val Tissue Loss: {val_stats['tissue_loss']:.4f}")
        log(f"Val MLM Accuracy: {val_stats['mlm_accuracy']:.4f}")
        log(f"Val Tissue Accuracy (FAIR): {val_stats['tissue_accuracy']:.4f}")

        # Log to CSV
        with open(csv_log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1,
                train_stats['loss'], train_stats['mlm_loss'], train_stats['tissue_loss'],
                train_stats['mlm_accuracy'], train_stats['tissue_accuracy'],
                val_stats['mlm_loss'], val_stats['tissue_loss'],
                val_stats['mlm_accuracy'], val_stats['tissue_accuracy']
            ])

        # Save best model (by combined loss)
        val_loss = val_stats['mlm_loss'] + val_stats['tissue_loss']
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = output_dir / 'best_model.pt'
            state = {
                'model_state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
                'config': {
                    'vocab_size': tokenizer.vocab_size,
                    'num_tissues': tokenizer.num_tissues,
                    'model_size': args.model_size,
                    'model_type': 'v2_dual_path',
                },
                'epoch': epoch,
                'val_mlm_loss': val_stats['mlm_loss'],
                'val_tissue_loss': val_stats['tissue_loss'],
                'val_mlm_accuracy': val_stats['mlm_accuracy'],
                'val_tissue_accuracy': val_stats['tissue_accuracy'],
            }
            torch.save(state, save_path)
            log(f"Saved best model (by loss) to {save_path}")

        # Also save best tissue accuracy model
        if val_stats['tissue_accuracy'] > best_tissue_acc:
            best_tissue_acc = val_stats['tissue_accuracy']
            save_path = output_dir / 'best_tissue_model.pt'
            state = {
                'model_state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
                'config': {
                    'vocab_size': tokenizer.vocab_size,
                    'num_tissues': tokenizer.num_tissues,
                    'model_size': args.model_size,
                    'model_type': 'v2_dual_path',
                },
                'epoch': epoch,
                'val_tissue_accuracy': val_stats['tissue_accuracy'],
            }
            torch.save(state, save_path)
            log(f"Saved best tissue model (acc={best_tissue_acc:.4f}) to {save_path}")

        # Save checkpoint periodically
        if (epoch + 1) % args.save_epochs == 0:
            save_path = output_dir / f'checkpoint_epoch_{epoch+1}.pt'
            state = {
                'model_state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch': epoch,
                'best_val_loss': best_val_loss,
                'best_tissue_acc': best_tissue_acc,
            }
            torch.save(state, save_path)
            log(f"Saved checkpoint to {save_path}")

    # Final evaluation on test set
    log("\n" + "=" * 70)
    log("Final Test Evaluation")
    log("=" * 70)

    test_stats = evaluate(model, test_loader, device, use_fp16)
    log(f"Test MLM Loss: {test_stats['mlm_loss']:.4f}")
    log(f"Test Tissue Loss: {test_stats['tissue_loss']:.4f}")
    log(f"Test MLM Accuracy: {test_stats['mlm_accuracy']:.4f}")
    log(f"Test Tissue Accuracy (FAIR): {test_stats['tissue_accuracy']:.4f}")

    # Save final model
    save_path = output_dir / 'final_model.pt'
    model_to_save = model.module if hasattr(model, 'module') else model
    state = {
        'model_state_dict': model_to_save.state_dict(),
        'config': {
            'vocab_size': tokenizer.vocab_size,
            'num_tissues': tokenizer.num_tissues,
            'model_size': args.model_size,
            'model_type': 'v2_dual_path',
            'num_shared_layers': model_to_save.config.num_shared_layers,
            'num_tissue_layers': model_to_save.config.num_tissue_layers,
            'num_mlm_layers': model_to_save.config.num_mlm_layers,
        },
        'test_stats': test_stats,
    }
    torch.save(state, save_path)
    log(f"Saved final model to {save_path}")

    # Save config as JSON
    config_dict = {
        'vocab_size': tokenizer.vocab_size,
        'num_tissues': tokenizer.num_tissues,
        'model_size': args.model_size,
        'hidden_size': model_to_save.config.hidden_size,
        'num_attention_heads': model_to_save.config.num_attention_heads,
        'num_shared_layers': model_to_save.config.num_shared_layers,
        'num_tissue_layers': model_to_save.config.num_tissue_layers,
        'num_mlm_layers': model_to_save.config.num_mlm_layers,
        'model_type': 'v2_dual_path',
        'training_args': vars(args),
        'test_stats': test_stats,
    }
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config_dict, f, indent=2)

    # Save token and tissue mappings for inference
    with open(output_dir / 'token_to_gene.json', 'w') as f:
        token_to_gene = {}
        for token, idx in tokenizer.token2id.items():
            if token.endswith('_UP') or token.endswith('_DOWN'):
                gene = token.rsplit('_', 1)[0]
                token_to_gene[str(idx)] = gene
        json.dump(token_to_gene, f)

    with open(output_dir / 'tissue_vocab.json', 'w') as f:
        json.dump(tokenizer.id2tissue, f)

    log("\n" + "=" * 70)
    log("Training complete!")
    log("=" * 70)
    log(f"\nBest validation loss: {best_val_loss:.4f}")
    log(f"Best tissue accuracy (FAIR): {best_tissue_acc:.4f}")
    log(f"\nV2 model key improvements:")
    log(f"  - Tissue classifier is FAIR (no tissue input)")
    log(f"  - MLM is tissue-conditioned (valid design)")
    log(f"  - Compare tissue accuracy with V1's fair evaluation (27.97%)")
    log(f"\nTo extract attention for analysis:")
    log(f"  model.get_attention_matrix(input_ids, attention_mask, branch='tissue')")


if __name__ == '__main__':
    main()
