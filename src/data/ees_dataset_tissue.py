"""
Extreme Expression Set (EES) Dataset with Tissue Labels for Multi-Task Learning.

Extends EESDataset to also return tissue labels for auxiliary tissue prediction task.

Key features:
- Loads pre-computed extreme expression sentences with sample IDs
- Returns tissue labels alongside MLM inputs
- Supports contrastive learning with tissue-aware sampling
- BERT-style masking (15% mask ratio)
"""

import torch
from torch.utils.data import Dataset
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


class EESTokenizerWithTissue:
    """Tokenizer for EES vocabulary with tissue label support."""

    def __init__(self, vocab_file: str, tissue_vocab_file: str):
        """
        Initialize tokenizer from vocabulary files.

        Args:
            vocab_file: Path to gene+state token vocabulary file
            tissue_vocab_file: Path to tissue label vocabulary file
        """
        # Load token vocabulary
        self.token2id = {}
        self.id2token = {}

        with open(vocab_file, 'r') as f:
            for idx, line in enumerate(f):
                token = line.strip()
                self.token2id[token] = idx
                self.id2token[idx] = token

        # Special token IDs
        self.pad_token = '[PAD]'
        self.mask_token = '[MASK]'
        self.unk_token = '[UNK]'
        self.cls_token = '[CLS]'
        self.sep_token = '[SEP]'

        self.pad_token_id = self.token2id.get(self.pad_token, 0)
        self.mask_token_id = self.token2id.get(self.mask_token, 1)
        self.unk_token_id = self.token2id.get(self.unk_token, 2)
        self.cls_token_id = self.token2id.get(self.cls_token, 3)
        self.sep_token_id = self.token2id.get(self.sep_token, 4)

        self.vocab_size = len(self.token2id)

        # Load tissue vocabulary
        self.tissue2id = {}
        self.id2tissue = {}

        with open(tissue_vocab_file, 'r') as f:
            for idx, line in enumerate(f):
                tissue = line.strip()
                self.tissue2id[tissue] = idx
                self.id2tissue[idx] = tissue

        self.num_tissues = len(self.tissue2id)
        print(f"Loaded vocabulary: {self.vocab_size} tokens, {self.num_tissues} tissues")

    def encode(self, tokens: List[str]) -> List[int]:
        """Convert tokens to IDs."""
        return [self.token2id.get(t, self.unk_token_id) for t in tokens]

    def decode(self, ids: List[int]) -> List[str]:
        """Convert IDs to tokens."""
        return [self.id2token.get(i, self.unk_token) for i in ids]

    def encode_tissue(self, tissue: str) -> int:
        """Convert tissue name to ID."""
        return self.tissue2id.get(tissue, -1)

    def decode_tissue(self, tissue_id: int) -> str:
        """Convert tissue ID to name."""
        return self.id2tissue.get(tissue_id, 'unknown')


class EESDatasetWithTissue(Dataset):
    """
    Dataset for EES MLM training with tissue labels.

    Returns:
        - input_ids: Token IDs with [MASK] tokens
        - attention_mask: 1 for real tokens, 0 for padding
        - labels: Original token IDs for masked positions (-100 elsewhere)
        - tissue_label: Tissue class index
    """

    def __init__(
        self,
        sentences_file: str,
        sample_ids_file: str,
        tissue_file: str,
        tokenizer: EESTokenizerWithTissue,
        max_length: int = 2048,
        mask_ratio: float = 0.15,
        mask_prob: float = 0.8,
        random_prob: float = 0.1,
        shuffle_tokens: bool = True
    ):
        """
        Initialize EES dataset with tissue labels.

        Args:
            sentences_file: Path to sentences file (one per line)
            sample_ids_file: Path to sample IDs file (same order as sentences)
            tissue_file: Path to tissue CSV file
            tokenizer: EES tokenizer with tissue support
            max_length: Maximum sequence length
            mask_ratio: Fraction of tokens to mask (default 15%)
            mask_prob: Probability of replacing with [MASK] (default 80%)
            random_prob: Probability of replacing with random token (default 10%)
            shuffle_tokens: Whether to shuffle token order each access
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mask_ratio = mask_ratio
        self.mask_prob = mask_prob
        self.random_prob = random_prob
        self.shuffle_tokens = shuffle_tokens

        # Load tissue labels from CSV
        import pandas as pd
        print(f"Loading tissue labels from {tissue_file}...")
        tissue_df = pd.read_csv(tissue_file)

        # Handle different column naming conventions
        if 'Run' in tissue_df.columns:
            sample_col = 'Run'
        elif 'sample_id' in tissue_df.columns:
            sample_col = 'sample_id'
        else:
            sample_col = tissue_df.columns[0]

        if 'tissue' in tissue_df.columns:
            tissue_col = 'tissue'
        else:
            tissue_col = tissue_df.columns[1]

        tissue_map = dict(zip(tissue_df[sample_col], tissue_df[tissue_col]))

        # Load sentences and sample IDs
        print(f"Loading sentences from {sentences_file}...")
        print(f"Loading sample IDs from {sample_ids_file}...")

        self.sentences = []
        self.tissue_labels = []

        with open(sentences_file, 'r') as f_sent, open(sample_ids_file, 'r') as f_ids:
            for sentence_line, id_line in zip(f_sent, f_ids):
                tokens = sentence_line.strip().split()
                sample_id = id_line.strip()

                if not tokens:
                    continue

                # Get tissue label
                tissue = tissue_map.get(sample_id)
                if tissue is None:
                    continue

                tissue_id = tokenizer.encode_tissue(tissue)
                if tissue_id < 0:
                    continue

                self.sentences.append(tokens)
                self.tissue_labels.append(tissue_id)

        print(f"  Loaded {len(self.sentences)} samples with tissue labels")

        # Statistics
        lengths = [len(s) for s in self.sentences]
        print(f"  Tokens per sentence: {np.mean(lengths):.1f} +/- {np.std(lengths):.1f}")

        # Tissue distribution
        tissue_counts = np.bincount(self.tissue_labels, minlength=tokenizer.num_tissues)
        print(f"  Tissue distribution: min={tissue_counts.min()}, max={tissue_counts.max()}")

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training sample with BERT-style masking and tissue label.

        Returns:
            Dictionary with input_ids, attention_mask, labels, tissue_label
        """
        tokens = self.sentences[idx].copy()
        tissue_label = self.tissue_labels[idx]

        # Shuffle token order (no positional bias)
        if self.shuffle_tokens:
            random.shuffle(tokens)

        # Truncate if needed
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]

        # Convert to IDs
        token_ids = self.tokenizer.encode(tokens)
        seq_len = len(token_ids)

        # Apply BERT-style masking
        input_ids, labels = self._apply_masking(token_ids)

        # Pad to max_length
        padding_length = self.max_length - seq_len
        input_ids = input_ids + [self.tokenizer.pad_token_id] * padding_length
        labels = labels + [-100] * padding_length
        attention_mask = [1] * seq_len + [0] * padding_length

        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
            'tissue_label': torch.tensor(tissue_label, dtype=torch.long)
        }

    def _apply_masking(
        self,
        token_ids: List[int]
    ) -> Tuple[List[int], List[int]]:
        """
        Apply BERT-style masking to token IDs.

        80% of selected tokens -> [MASK]
        10% of selected tokens -> random token
        10% of selected tokens -> unchanged (but still predict)
        """
        input_ids = token_ids.copy()
        labels = [-100] * len(token_ids)  # -100 = ignore in loss

        # Select tokens for masking
        num_to_mask = max(1, int(len(token_ids) * self.mask_ratio))
        mask_indices = random.sample(range(len(token_ids)), num_to_mask)

        for idx in mask_indices:
            # Remember original token for prediction
            labels[idx] = token_ids[idx]

            rand = random.random()
            if rand < self.mask_prob:
                # 80%: Replace with [MASK]
                input_ids[idx] = self.tokenizer.mask_token_id
            elif rand < self.mask_prob + self.random_prob:
                # 10%: Replace with random token (excluding special tokens)
                input_ids[idx] = random.randint(5, self.tokenizer.vocab_size - 1)
            # else: 10% keep original (but still predict it)

        return input_ids, labels


class EESDatasetWithTissueContrastive(EESDatasetWithTissue):
    """
    EES Dataset with tissue labels and contrastive learning support.

    Creates two different masked views of the same sample for contrastive learning.
    """

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get training sample with two different masked views.

        Returns:
            Dictionary with input_ids_1/2, attention_mask_1/2, labels_1/2, tissue_label
        """
        tokens = self.sentences[idx].copy()
        tissue_label = self.tissue_labels[idx]

        # Create two different shuffled/masked versions
        result = {'tissue_label': torch.tensor(tissue_label, dtype=torch.long)}

        for view_idx in [1, 2]:
            view_tokens = tokens.copy()

            # Shuffle
            if self.shuffle_tokens:
                random.shuffle(view_tokens)

            # Truncate
            if len(view_tokens) > self.max_length:
                view_tokens = view_tokens[:self.max_length]

            # Convert to IDs
            token_ids = self.tokenizer.encode(view_tokens)
            seq_len = len(token_ids)

            # Apply masking
            input_ids, labels = self._apply_masking(token_ids)

            # Pad
            padding_length = self.max_length - seq_len
            input_ids = input_ids + [self.tokenizer.pad_token_id] * padding_length
            labels = labels + [-100] * padding_length
            attention_mask = [1] * seq_len + [0] * padding_length

            result[f'input_ids_{view_idx}'] = torch.tensor(input_ids, dtype=torch.long)
            result[f'attention_mask_{view_idx}'] = torch.tensor(attention_mask, dtype=torch.long)
            result[f'labels_{view_idx}'] = torch.tensor(labels, dtype=torch.long)

        return result


def create_ees_tissue_dataloaders(
    sentences_file: str,
    sample_ids_file: str,
    tissue_file: str,
    vocab_file: str,
    tissue_vocab_file: str,
    batch_size: int = 8,
    max_length: int = 2048,
    mask_ratio: float = 0.15,
    num_workers: int = 4,
    train_split: float = 0.8,
    val_split: float = 0.1,
    use_contrastive: bool = False,
    seed: int = 42
) -> Tuple:
    """
    Create train/val/test dataloaders for EES with tissue labels.

    Args:
        sentences_file: Path to sentences file
        sample_ids_file: Path to sample IDs file
        tissue_file: Path to tissue CSV file
        vocab_file: Path to token vocabulary file
        tissue_vocab_file: Path to tissue vocabulary file
        batch_size: Batch size
        max_length: Maximum sequence length
        mask_ratio: Fraction of tokens to mask
        num_workers: Number of dataloader workers
        train_split: Fraction for training
        val_split: Fraction for validation
        use_contrastive: Whether to use contrastive learning dataset
        seed: Random seed

    Returns:
        Tuple of (train_loader, val_loader, test_loader, tokenizer)
    """
    # Load tokenizer
    tokenizer = EESTokenizerWithTissue(vocab_file, tissue_vocab_file)

    # Create dataset
    DatasetClass = EESDatasetWithTissueContrastive if use_contrastive else EESDatasetWithTissue
    full_dataset = DatasetClass(
        sentences_file=sentences_file,
        sample_ids_file=sample_ids_file,
        tissue_file=tissue_file,
        tokenizer=tokenizer,
        max_length=max_length,
        mask_ratio=mask_ratio
    )

    # Split dataset
    total_size = len(full_dataset)
    train_size = int(total_size * train_split)
    val_size = int(total_size * val_split)
    test_size = total_size - train_size - val_size

    # Set seed for reproducible splits
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

    print(f"Dataset splits: train={train_size}, val={val_size}, test={test_size}")

    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, tokenizer
