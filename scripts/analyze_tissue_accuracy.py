#!/usr/bin/env python3
"""
Analyze per-tissue classification accuracy.

Shows accuracy for each tissue type and confusion patterns.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm

from src.model.ees_transformer_v2 import create_ees_v2_model
from src.data.ees_dataset_tissue import (
    EESTokenizerWithTissue,
    EESDatasetWithTissue,
    create_ees_tissue_dataloaders
)


def analyze_per_tissue_accuracy(
    model_path: str,
    data_dir: str = 'data/',
    batch_size: int = 4,
    max_length: int = 2048,
):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # Load model
    print(f"\nLoading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint['config']

    model = create_ees_v2_model(
        vocab_size=config['vocab_size'],
        num_tissues=config['num_tissues'],
        model_size=config['model_size']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"Model loaded from epoch {checkpoint.get('epoch', 'N/A')}")

    # Load data
    print("\nLoading data...")
    train_loader, val_loader, test_loader, tokenizer = create_ees_tissue_dataloaders(
        sentences_file=f'{data_dir}/ees_sentences.txt',
        sample_ids_file=f'{data_dir}/ees_sample_ids.txt',
        tissue_file=f'{data_dir}/arabi_tissues.csv',
        vocab_file=f'{data_dir}/ees_vocab_bulk.txt',
        tissue_vocab_file=f'{data_dir}/tissue_vocab.txt',
        batch_size=batch_size,
        max_length=max_length,
        num_workers=2,
        seed=42
    )

    # Collect predictions
    print("\nRunning inference on validation set...")
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            tissue_labels = batch['tissue_label'].to(device)

            outputs = model(input_ids, attention_mask)
            probs = torch.softmax(outputs['tissue_logits'], dim=-1)
            preds = probs.argmax(dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(tissue_labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Per-tissue accuracy
    print("\n" + "=" * 80)
    print("PER-TISSUE ACCURACY ANALYSIS")
    print("=" * 80)

    tissue_stats = []
    for tissue_id in range(tokenizer.num_tissues):
        tissue_name = tokenizer.id2tissue[tissue_id]
        mask = all_labels == tissue_id
        n_samples = mask.sum()

        if n_samples == 0:
            continue

        correct = (all_preds[mask] == tissue_id).sum()
        accuracy = correct / n_samples

        # Get average confidence for correct and incorrect predictions
        tissue_probs = all_probs[mask, tissue_id]
        avg_confidence = tissue_probs.mean()

        # Find most common misclassification
        incorrect_mask = mask & (all_preds != tissue_id)
        if incorrect_mask.sum() > 0:
            misclassified_as = all_preds[incorrect_mask]
            most_common_mistake = np.bincount(misclassified_as).argmax()
            mistake_name = tokenizer.id2tissue[most_common_mistake]
            mistake_count = (misclassified_as == most_common_mistake).sum()
        else:
            mistake_name = "-"
            mistake_count = 0

        tissue_stats.append({
            'tissue': tissue_name,
            'samples': n_samples,
            'correct': correct,
            'accuracy': accuracy,
            'avg_confidence': avg_confidence,
            'most_confused_with': mistake_name,
            'confusion_count': mistake_count
        })

    # Sort by accuracy
    tissue_stats.sort(key=lambda x: -x['accuracy'])

    # Print results
    print(f"\n{'Tissue':<35} {'Samples':>8} {'Accuracy':>10} {'Confidence':>12} {'Most Confused With':<25}")
    print("-" * 95)

    for stat in tissue_stats:
        confused = f"{stat['most_confused_with']} ({stat['confusion_count']})" if stat['confusion_count'] > 0 else "-"
        print(f"{stat['tissue']:<35} {stat['samples']:>8} {stat['accuracy']*100:>9.1f}% {stat['avg_confidence']*100:>11.1f}% {confused:<25}")

    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    accuracies = [s['accuracy'] for s in tissue_stats]
    samples = [s['samples'] for s in tissue_stats]

    print(f"\nOverall accuracy: {(all_preds == all_labels).mean()*100:.2f}%")
    print(f"Number of tissues: {len(tissue_stats)}")
    print(f"\nPer-tissue accuracy statistics:")
    print(f"  Mean: {np.mean(accuracies)*100:.1f}%")
    print(f"  Median: {np.median(accuracies)*100:.1f}%")
    print(f"  Min: {np.min(accuracies)*100:.1f}% ({tissue_stats[-1]['tissue']})")
    print(f"  Max: {np.max(accuracies)*100:.1f}% ({tissue_stats[0]['tissue']})")

    # Tissues with >90% accuracy
    high_acc = [s for s in tissue_stats if s['accuracy'] >= 0.9]
    print(f"\nTissues with ≥90% accuracy: {len(high_acc)}")

    # Tissues with <50% accuracy
    low_acc = [s for s in tissue_stats if s['accuracy'] < 0.5]
    print(f"Tissues with <50% accuracy: {len(low_acc)}")
    if low_acc:
        for s in low_acc:
            print(f"  - {s['tissue']}: {s['accuracy']*100:.1f}% ({s['samples']} samples)")

    # Save per-tissue stats to CSV
    df = pd.DataFrame(tissue_stats)
    output_path = Path(model_path).parent / 'tissue_accuracy_analysis.csv'
    df.to_csv(output_path, index=False)
    print(f"\nSaved detailed results to: {output_path}")

    # Save confusion matrix CSV
    present_tissue_ids = sorted(set(all_labels))
    n_present = len(present_tissue_ids)
    confusion = np.zeros((n_present, n_present), dtype=int)
    id_to_idx = {tid: idx for idx, tid in enumerate(present_tissue_ids)}

    for true_label, pred_label in zip(all_labels, all_preds):
        if true_label in id_to_idx and pred_label in id_to_idx:
            confusion[id_to_idx[true_label], id_to_idx[pred_label]] += 1

    confusion_names = [tokenizer.id2tissue[tid] for tid in present_tissue_ids]
    confusion_df = pd.DataFrame(confusion, index=confusion_names, columns=confusion_names)
    confusion_df.index.name = 'true_tissue'
    confusion_path = Path(model_path).parent / 'tissue_confusion_matrix.csv'
    confusion_df.to_csv(confusion_path)
    print(f"Saved confusion matrix to: {confusion_path}")

    return tissue_stats


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str,
                        default='output/ees_v2_run_20260122_180210/best_tissue_model.pt')
    parser.add_argument('--data_dir', type=str, default='data/')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--max_length', type=int, default=2048)
    args = parser.parse_args()

    analyze_per_tissue_accuracy(
        model_path=args.model_path,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        max_length=args.max_length
    )
