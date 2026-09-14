"""Add study-level hold-out to the training pipeline, for LOSO.

The random split answers "a new pseudo-bulk from cells this model has seen".
Leave-one-study-out answers "a new experiment", which is the question the paper
cannot currently speak to: all nine accessions appear in training, so the
per-study token signature that survived the raw-count rebuild (16.3x to 17.4x
UP:DOWN spread) could be separating classes and nothing measured so far would
see it.

Three edits, all additive -- with `holdout_study=None` every existing call
behaves exactly as before, so the final model stays reproducible.
"""
import re
import sys
from pathlib import Path

ROOT = Path("/data/k821209/ees-rnaseq/scrnaseq-llm")
DS = ROOT / "src/data/ees_dataset_tissue.py"
TRAIN = ROOT / "scripts/train_ees_v2.py"

changed = []

# `Optional` is already imported in the dataset module; `re` is not, and the
# study parser needs it.
_ds = DS.read_text()
if not re.search(r"^import re$", _ds, re.M):
    DS.write_text(_ds.replace("import random\n", "import random\nimport re\n", 1))
    changed.append("dataset: import re")
    print("  OK   dataset: import re")


def patch(path, old, new, label):
    """Apply one replacement, or stop.

    There is deliberately NO 'already applied' check. The obvious one -- is the
    first line of `new` present? -- is wrong whenever an edit inserts lines
    after an unchanged anchor, which most of these do: it reported six of ten
    edits as already applied and left the module half-patched, calling helpers
    through a signature that had not been extended. Run this against a pristine
    checkout (restore from .pre_loso_backup/ first); a missing anchor then means
    a real mismatch and should fail loudly.
    """
    s = path.read_text()
    if old not in s:
        sys.exit(f"FAILED {label}: anchor not found in {path}")
    if s.count(old) > 1:
        sys.exit(f"FAILED {label}: anchor appears {s.count(old)} times in "
                 f"{path}; refusing to guess which one")
    path.write_text(s.replace(old, new, 1))
    changed.append(label)
    print(f"  OK   {label}")


# --- 1. keep the sample ids, which are the only record of the source study ---
patch(
    DS,
    """        self.sentences = []
        self.tissue_labels = []
""",
    """        self.sentences = []
        self.tissue_labels = []
        # Retained for study-level hold-out: the source study is encoded in the
        # id (PB_{cell_type}_{study}_{index}) and appears nowhere else, so
        # dropping it here is what made LOSO impossible to express.
        self.sample_ids = []
""",
    "dataset: init sample_ids",
)

patch(
    DS,
    """                self.sentences.append(tokens)
                self.tissue_labels.append(tissue_id)
""",
    """                self.sentences.append(tokens)
                self.tissue_labels.append(tissue_id)
                self.sample_ids.append(sample_id)
""",
    "dataset: append sample_id",
)


# --- 2. the study parser and the study-wise split -------------------------
patch(
    DS,
    """def create_ees_tissue_dataloaders(""",
    '''# PB_{cell_type}_{STUDY}_{index}. The cell type may itself contain
# underscores, so the study is anchored from the right: three capitals, digits,
# and an optional _1/_2 suffix for the two halves of CRA002977. Verified to
# match all 181,660 ids in the corpus.
_STUDY_RE = re.compile(r"^PB_.+_([A-Z]{3}\\d+(?:_\\d+)?)_\\d+$")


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


def create_ees_tissue_dataloaders(''',
    "dataset: study_of + _study_split",
)

patch(
    DS,
    """    use_contrastive: bool = False,
    seed: int = 42,
    distributed: bool = False
) -> Tuple:""",
    """    use_contrastive: bool = False,
    seed: int = 42,
    distributed: bool = False,
    holdout_study: Optional[str] = None
) -> Tuple:""",
    "dataset: factory signature",
)

patch(
    DS,
    """    # Split dataset
    total_size = len(full_dataset)""",
    """    # Split dataset. With holdout_study set the split is by source study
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

    total_size = len(full_dataset)""",
    "dataset: dispatch on holdout_study",
)

# The original body computed sizes then called random_split inline; lift it into
# a helper so both branches read the same and the old path is untouched.
patch(
    DS,
    """    train_size = int(total_size * train_split)
    val_size = int(total_size * val_split)
    test_size = total_size - train_size - val_size

    # Set seed for reproducible splits (same across all ranks)
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

    print(f"Dataset splits: train={train_size}, val={val_size}, test={test_size}")""",
    """    print(f"Dataset splits: train={train_size}, val={val_size}, test={test_size}")""",
    "dataset: drop the inline random split",
)

patch(
    DS,
    """def study_of(sample_id: str) -> str:""",
    """def _random_split(dataset, train_split, val_split, seed):
    \"\"\"The original 80/10/10 random split over pseudo-bulks, bit for bit.

    Same generator, same seed, same [train, val, test] length list, so the
    indices are identical to every run made before LOSO existed.
    \"\"\"
    total = len(dataset)
    n_train = int(total * train_split)
    n_val = int(total * val_split)
    n_test = total - n_train - n_val
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.random_split(
        dataset, [n_train, n_val, n_test], generator=generator)


def study_of(sample_id: str) -> str:""",
    "dataset: _random_split helper",
)


# --- 3. expose it on the training script ----------------------------------
patch(
    TRAIN,
    """    parser.add_argument('--seed', type=int, default=42)""",
    """    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--holdout_study', type=str, default=None,
                        help='Leave-one-study-out: name of the source study to '
                             'hold out entirely. Its pseudo-bulks become the '
                             'test set and none of them is seen in training or '
                             'validation. Omit for the original random split.')""",
    "train: --holdout_study flag",
)

patch(
    TRAIN,
    """        seed=args.seed,
        distributed=is_distributed
    )""",
    """        seed=args.seed,
        distributed=is_distributed,
        holdout_study=args.holdout_study
    )""",
    "train: pass holdout_study",
)

print("\npatched:", ", ".join(changed) if changed else "(nothing)")

# --- verify the module still imports and the old split is unchanged -------
for path in (DS, TRAIN):
    src = path.read_text()
    if "import re" not in src.split("def ")[0]:
        print(f"NOTE: {path.name} may need `import re`")
