"""Build the LOSO dataloaders for each chosen fold, on CPU, and check the split.

Cheaper than a GPU smoke test and it checks the thing that can actually be
wrong: whether holding out a study leaves every class in training, and whether
the held-out study's pseudo-bulks all land in test and nowhere else.
"""
import os, sys
sys.path.insert(0, "/data/k821209/ees-rnaseq/scrnaseq-llm")
os.chdir("/data/k821209/ees-rnaseq/scrnaseq-llm")

from src.data.ees_dataset_tissue import (
    EESDatasetWithTissue, EESTokenizerWithTissue, _study_split, study_of)

FOLDS = ["SRP235541", "SRP330542", "CRA002977_1", "SRP173393", "SRP332285"]
D = "data/raw_rebuild_8192"

tok = EESTokenizerWithTissue("data/ees_vocab.txt", "data/celltype_vocab_clean.txt")
ds = EESDatasetWithTissue(
    sentences_file=f"{D}/ees_sentences_pb.txt",
    sample_ids_file=f"{D}/ees_cell_ids_pb.txt",
    tissue_file=f"{D}/cell_metadata_pb.csv",
    tokenizer=tok, max_length=2048, mask_ratio=0.15,
    mask_prob=1.0, random_prob=0.0)

assert len(ds.sample_ids) == len(ds.sentences) == len(ds.tissue_labels), \
    "sample_ids fell out of step with the sentences"
print(f"\ndataset {len(ds):,} samples, ids aligned\n")

for st in FOLDS:
    tr, va, te = _study_split(ds, st, 0.1, 42)
    # no held-out pseudo-bulk may appear in train or val
    te_set = set(te.indices)
    assert not (te_set & set(tr.indices)), f"{st}: test leaked into train"
    assert not (te_set & set(va.indices)), f"{st}: test leaked into val"
    # every test index must belong to the held-out study, and every one of that
    # study's samples must be in test
    assert all(study_of(ds.sample_ids[i]) == st for i in te.indices)
    all_of_study = {i for i in range(len(ds)) if study_of(ds.sample_ids[i]) == st}
    assert te_set == all_of_study, f"{st}: test is not the whole study"
    n_tr_cls = len({ds.tissue_labels[i] for i in tr.indices})
    assert n_tr_cls == 31, f"{st}: only {n_tr_cls} classes left in training"
    print(f"  {st:14s} OK  all 31 classes in training\n")

print("all five folds partition cleanly with full class coverage")
