# EES-Transformer V2

A transformer that identifies the tissue or cell type of an *Arabidopsis thaliana*
RNA-seq sample from a discrete, three-state view of its transcriptome.

A sample is written as an **Extreme Expression Set**: every gene above the 95th
percentile of its own across-sample distribution becomes a `GENE_UP` token,
every gene below the 5th becomes `GENE_DOWN`, and everything in between emits
nothing. Magnitude is discarded. What remains is an unordered, variable-length
sentence of gene tokens.

This repository holds both arms of the accompanying paper.

| | single-cell arm | bulk arm |
|---|---|---|
| input | 410,281 cells from scPlantDB, pooled into 181,660 pseudo-bulks | 12,212 SRA/ENA runs |
| classes | 31 cell types | 47 tissues |
| vocabulary | 63,121 tokens (`data/ees_vocab.txt`) | 46,728 tokens (`data/ees_vocab_bulk.txt`) |
| held-out accuracy | 99.87% | 91.8% |
| parameters | 169M | 144.6M |

**The two vocabularies share a token grammar but are not interchangeable.** The
bulk pipeline quantifies transcripts, so its identifiers carry a transcript
suffix (`AT2G01170.1`); the single-cell pipeline works at gene level
(`AT2G01170`). Scripts of the bulk arm therefore take `--vocab_file
data/ees_vocab_bulk.txt` explicitly.

## Architecture

```
Gene tokens (no positional encoding)
        ↓
Shared encoder, 4 layers
        ↓
   ┌────┴─────────────────────┐
   ↓                          ↓
Classification branch     Set-completion branch
2 layers → mean pool      [+ class embedding at every position]
→ class logits            4 layers → pool masked positions
                          → vocabulary logits
```

The classification branch never receives the class label, at any layer or
through any skip connection, so its accuracy cannot be inflated by the
supervision signal. The set-completion branch is conditioned on the label and
emits **one distribution per sentence**, not one per position: with no
positional encoding the masked positions of a sentence are exchangeable, so a
per-position output would repeat a single prediction across all of them.

## The released reference tables

A gene's UP/DOWN call is defined against a reference distribution, so a dataset
that recomputes its own percentiles produces tokens that are **not** the ones
the model learned. The percentile table is therefore part of the trained model,
in the same way a vocabulary is, and is applied as a fixed ruler.

| file | what it is |
|---|---|
| `data/gene_percentiles_pb.csv` | 36,534 genes × (5th, 95th) percentile of the pseudo-bulk distribution |
| `data/ees_vocab.txt` | 63,121 single-cell tokens |
| `data/ees_vocab_bulk.txt` | 46,728 bulk tokens |
| `data/celltype_vocab_clean.txt` | the 31 cell types |
| `data/tissue_vocab.txt` | the 47 tissues |
| `data/split_pb_seed42.npz` | the train/val/test indices every reported accuracy is computed on |

`scripts/verify_reference_tokenizer.py` checks that the released table
reproduces the training corpus exactly, which is what makes it usable rather
than merely available.

## Running the single-cell arm

```bash
# 1. label cleanup and pseudo-bulk construction
python scripts/clean_cell_labels.py --h5ad data/combined_quality40.h5ad
python scripts/build_pseudobulk_ees_v2.py --h5ad data/combined_quality40.h5ad \
    --pool_k 10 --out_prefix data/pb

# 2. percentile thresholds from the pseudo-bulk distribution itself
python scripts/compute_gene_percentiles.py --min_pseudobulks 50

# 3. training
python scripts/train_ees_v2.py \
    --sentences_file data/pb_sentences.txt \
    --vocab_file data/ees_vocab.txt \
    --celltype_vocab_file data/celltype_vocab_clean.txt \
    --model_size large --num_epochs 100

# 4. evaluation
python scripts/eval_classify.py --model_path output/<run>/best_model.pt
python scripts/mlm_set_recall.py --model_path output/<run>/best_model.pt
```

### Tokenizing a new dataset

```bash
python scripts/ees_tokenize_reference.py \
    --h5ad your_data.h5ad \
    --reference data/gene_percentiles_pb.csv \
    --out_prefix your_data
```

Genes are matched to the table **by identifier and never by position**: a new
dataset's gene axis differs in order and length, and a positional join would
attach one gene's threshold to another and produce output that is well-formed
and wrong. The script reports genes without a threshold, reference genes absent
from the data, and out-of-vocabulary tokens, because each one silently narrows
what the model can see.

### Leave-one-study-out

```bash
python scripts/train_ees_v2.py --holdout_study SRP235541 ...
python scripts/loso_predict.py --holdout_study SRP235541 --restrict_to_present ...
```

With `--holdout_study` unset the split is the original random one, bit for bit,
so the reported model stays reproducible.

## Running the bulk arm

```bash
python scripts/prepare_ees_data_with_tissue.py \
    --tpm_file data/tpm_values.csv --tissue_file data/arabi_tissues.csv \
    --output_dir data/ --min_tpm 1.0

python scripts/train_ees_v2.py \
    --sentences_file data/ees_sentences.txt \
    --sample_ids_file data/ees_sample_ids.txt \
    --tissue_file data/arabi_tissues.csv \
    --vocab_file data/ees_vocab_bulk.txt \
    --tissue_vocab_file data/tissue_vocab.txt \
    --model_size large --num_epochs 100

python scripts/extract_attention_grn.py --model_dir output/<run> --tissue leaf
```

## Installation

```bash
conda env create -f environment.yml && conda activate scrnaseq-llm
```

Python >= 3.11, PyTorch >= 2.0, plus anndata, numpy, pandas, scipy,
scikit-learn, matplotlib, h5py, tqdm.

## Data and weights

Corpora and checkpoints are too large for this repository and are deposited
separately; see the Data Availability statement of the paper. The single-cell
source data are the ten *Arabidopsis* datasets of
[scPlantDB](https://biobigdata.nju.edu.cn/scplantdb/dataset) with quality score
≥ 40; the bulk samples come from NCBI SRA and EBI ENA. Per-dataset accessions
are tabulated in the paper's supplementary tables.

## Citation

[preprint DOI pending]

## License

[to be set before submission]
