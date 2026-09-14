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
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from .text_io import open_text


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
        elif 'cell_id' in tissue_df.columns:
            sample_col = 'cell_id'
        else:
            sample_col = tissue_df.columns[0]

        if 'tissue' in tissue_df.columns:
            tissue_col = 'tissue'
        elif 'Celltype' in tissue_df.columns:
            tissue_col = 'Celltype'
        else:
            tissue_col = tissue_df.columns[1]

        tissue_map = dict(zip(tissue_df[sample_col], tissue_df[tissue_col]))

        # Load sentences and sample IDs
        print(f"Loading sentences from {sentences_file}...")
        print(f"Loading sample IDs from {sample_ids_file}...")

        self.sentences = []
        self.tissue_labels = []
        # Retained for study-level hold-out: the source study is encoded in the
        # id (PB_{cell_type}_{study}_{index}) and appears nowhere else, so
        # dropping it here is what made LOSO impossible to express.
        self.sample_ids = []

        with open_text(sentences_file) as f_sent, open_text(sample_ids_file) as f_ids:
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
                self.sample_ids.append(sample_id)

        print(f"  Loaded {len(self.sentences)} samples with tissue labels")

        # Tokens past the model input are members of the set the model is not
        # shown this epoch. They travel with the sample as targets, padded to a
        # fixed width so the default collate can stack them.
        self.max_extra = max(0, max((len(s) for s in self.sentences), default=0) - max_length)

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

        # Truncate if needed, keeping what falls outside the window: those
        # tokens are part of this pseudo-bulk's set, so they belong in the
        # answer rather than among the negatives.
        overflow = []
        if len(tokens) > self.max_length:
            overflow = tokens[self.max_length:]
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

        extra = self.tokenizer.encode(overflow)[: self.max_extra] if overflow else []
        extra_ids = extra + [-1] * (self.max_extra - len(extra))

        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
            'extra_ids': torch.tensor(extra_ids, dtype=torch.long),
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

        # Select tokens for masking. max(1, ...) would mask a token even at
        # mask_ratio=0, which is how inference runs whose stated setting was
        # "no masking" ended up hiding one token per sample; the floor applies
        # only when masking is actually requested.
        num_to_mask = int(len(token_ids) * self.mask_ratio)
        if self.mask_ratio > 0:
            num_to_mask = max(1, num_to_mask)
        if num_to_mask == 0:
            return input_ids, labels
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


# PB_{cell_type}_{STUDY}_{index}. The cell type may itself contain
# underscores, so the study is anchored from the right: three capitals, digits,
# and an optional _1/_2 suffix for the two halves of CRA002977. Verified to
# match all 181,660 ids in the corpus.
_STUDY_RE = re.compile(r"^PB_.+_([A-Z]{3}\d+(?:_\d+)?)_\d+$")


def _random_split(dataset, train_split, val_split, seed):
    """The original 80/10/10 random split over pseudo-bulks, bit for bit.

    Same generator, same seed, same [train, val, test] length list, so the
    indices are identical to every run made before LOSO existed.
    """
    total = len(dataset)
    n_train = int(total * train_split)
    n_val = int(total * val_split)
    n_test = total - n_train - n_val
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.random_split(
        dataset, [n_train, n_val, n_test], generator=generator)


def study_of(sample_id: str) -> str:
    """Source study of a pseudo-bulk id, or '' when the id does not parse."""
    m = _STUDY_RE.match(sample_id)
    return m.group(1) if m else ""


def _study_split(dataset, holdout_study, val_split, seed):
    """Held-out study becomes the whole test set; the rest splits train/val.

    Validation is drawn from the TRAINING studies, not from the held-out one:
    checkpoint selection must not see the study being tested, or the number
    stops being a hold-out. Every pseudo-bulk of the held-out study is scored,
    since none of them was available at any point in training.
    """
    studies = [study_of(sid) for sid in dataset.sample_ids]
    unparsed = studies.count("")
    if unparsed:
        raise ValueError(
            f"{unparsed} sample ids do not carry a study; refusing to split "
            f"by study when the assignment would be silently wrong")

    present = sorted(set(studies))
    if holdout_study not in present:
        raise ValueError(
            f"holdout_study={holdout_study!r} is not in the corpus. "
            f"Available: {', '.join(present)}")

    test_idx = [i for i, s in enumerate(studies) if s == holdout_study]
    keep_idx = [i for i, s in enumerate(studies) if s != holdout_study]

    # The held-out classes are the ones this fold cannot be scored on. Report
    # them rather than letting the accuracy quietly average over classes the
    # model was never shown.
    train_labels = {dataset.tissue_labels[i] for i in keep_idx}
    test_labels = {dataset.tissue_labels[i] for i in test_idx}
    missing = sorted(test_labels - train_labels)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(keep_idx), generator=g).tolist()
    n_val = int(len(keep_idx) * val_split)
    val_sel = [keep_idx[p] for p in perm[:n_val]]
    train_sel = [keep_idx[p] for p in perm[n_val:]]

    print(f"LOSO hold-out study: {holdout_study}")
    print(f"  train={len(train_sel)}  val={len(val_sel)}  "
          f"test(held-out study)={len(test_idx)}")
    print(f"  classes in training: {len(train_labels)}, in held-out: "
          f"{len(test_labels)}")
    if missing:
        print(f"  WARNING: {len(missing)} class(es) appear ONLY in the held-out "
              f"study (label ids {missing}); the fold cannot score them and the "
              f"accuracy is over the surviving subset")

    Subset = torch.utils.data.Subset
    return Subset(dataset, train_sel), Subset(dataset, val_sel), Subset(dataset, test_idx)


def create_ees_tissue_dataloaders(
    sentences_file: str,
    sample_ids_file: str,
    tissue_file: str,
    vocab_file: str,
    tissue_vocab_file: str,
    batch_size: int = 8,
    max_length: int = 2048,
    mask_ratio: float = 0.15,
    mask_prob: float = 0.8,
    random_prob: float = 0.1,
    num_workers: int = 4,
    train_split: float = 0.8,
    val_split: float = 0.1,
    use_contrastive: bool = False,
    seed: int = 42,
    distributed: bool = False,
    holdout_study: Optional[str] = None
) -> Tuple:
    """
    Create train/val/test dataloaders for EES with tissue labels.

    Args:
        sentences_file: Path to sentences file
        sample_ids_file: Path to sample IDs file
        tissue_file: Path to tissue CSV file
        vocab_file: Path to token vocabulary file
        tissue_vocab_file: Path to tissue vocabulary file
        batch_size: Batch size (per GPU when distributed)
        max_length: Maximum sequence length
        mask_ratio: Fraction of tokens to mask
        num_workers: Number of dataloader workers
        train_split: Fraction for training
        val_split: Fraction for validation
        use_contrastive: Whether to use contrastive learning dataset
        seed: Random seed
        distributed: Whether to use DistributedSampler for DDP training

    Returns:
        Tuple of (train_loader, val_loader, test_loader, tokenizer, train_sampler)
        train_sampler is None when distributed=False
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
        mask_ratio=mask_ratio,
        mask_prob=mask_prob,
        random_prob=random_prob
    )

    # Split dataset. With holdout_study set the split is by source study
    # (LOSO); otherwise it is the original random split, unchanged, so the
    # published run stays reproducible.
    if holdout_study:
        train_dataset, val_dataset, test_dataset = _study_split(
            full_dataset, holdout_study, val_split, seed)
        train_size, val_size, test_size = (
            len(train_dataset), len(val_dataset), len(test_dataset))
    else:
        train_dataset, val_dataset, test_dataset = _random_split(
            full_dataset, train_split, val_split, seed)
        train_size, val_size, test_size = (
            len(train_dataset), len(val_dataset), len(test_dataset))

    total_size = len(full_dataset)
    print(f"Dataset splits: train={train_size}, val={val_size}, test={test_size}")

    # Create dataloaders
    train_sampler = None
    if distributed:
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True
        )
    else:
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

    return train_loader, val_loader, test_loader, tokenizer, train_sampler
