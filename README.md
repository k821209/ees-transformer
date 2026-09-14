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
| `data/gene_percentiles_pb.csv` | 53,678 gene rows; 36,534 carry a (5th, 95th) percentile pair, the rest were expressed in fewer than 50 pseudo-bulks and emit no token |
| `data/ees_vocab.txt` | 63,121 single-cell tokens |
| `data/ees_vocab_bulk.txt` | 46,728 bulk tokens |
| `data/celltype_vocab_clean.txt` | the 31 cell types |
| `data/tissue_vocab.txt` | the 47 tissues |
| `data/split_pb_seed42.npz` | the train/val/test indices every reported accuracy is computed on |

`scripts/verify_reference_tokenizer.py` checks that the released table
reproduces the training corpus exactly, which is what makes it usable rather
than merely available.

## Running the single-cell arm

**The defaults in these scripts are development settings, not the settings the
paper reports.** Two in particular: `build_pseudobulk_ees_v2.py --max_tokens`
defaults to 2048 where the released corpus used 8192, and
`mlm_set_recall.py --model_path` still points at a superseded checkpoint. Pass
the flags below explicitly.

```bash
# 1. per-cell EES tokenization of the concatenated h5ad
python scripts/prepare_ees_data_scrnaseq.py \
    --h5ad_file data/combined_quality40.h5ad --output_dir data/

# 2. label cleanup: drop cell-cycle and cell-state labels, merge the one
#    unambiguous duplicate, keep hierarchical labels within an organ
python scripts/clean_cell_labels.py \
    --input_metadata  data/cell_metadata.csv \
    --input_sentences data/ees_sentences.txt \
    --input_cell_ids  data/ees_cell_ids.txt \
    --output_metadata data/cell_metadata_clean.csv \
    --output_vocab    data/celltype_vocab_clean.txt

# 3. pseudo-bulk construction AND the PB-intrinsic percentile table, one pass.
#    --use_raw reads integer counts; the .X layer is log-normalized in eight of
#    the ten source files, and pooling it would make UP/DOWN calls track the
#    source study rather than the biology.
python scripts/build_pseudobulk_ees_v2.py \
    --h5ad data/combined_quality40.h5ad \
    --clean_metadata data/cell_metadata_clean.csv \
    --k 10 --lower 5.0 --upper 95.0 \
    --min_expressing_pbs 50 --max_tokens 8192 --use_raw

# 4. training, as reported: 100 epochs on 4 GPUs, 2048-token window
torchrun --nproc_per_node=4 scripts/train_ees_v2.py \
    --sentences_file    data/ees_sentences_pb.txt \
    --sample_ids_file   data/ees_cell_ids_pb.txt \
    --tissue_file       data/cell_metadata_pb.csv \
    --vocab_file        data/ees_vocab.txt \
    --tissue_vocab_file data/celltype_vocab_clean.txt \
    --model_size large --batch_size 20 --max_length 2048 \
    --num_epochs 100 --learning_rate 1e-4 \
    --set_completion --set_pos_weight 3390

# 5. evaluation on the held-out split
python scripts/eval_classify.py \
    --model_path output/<run>/best_tissue_model.pt \
    --sentences data/ees_sentences_pb.txt \
    --cell_ids  data/ees_cell_ids_pb.txt \
    --metadata  data/cell_metadata_pb.csv \
    --split test --max_length 2048

python scripts/mlm_set_recall.py \
    --model_path output/<run>/best_model.pt \
    --max_length 2048 --n_samples 1500
```

The class vocabulary is passed through `--tissue_vocab_file` in both arms; the
code uses "tissue" as the generic term for the class axis, which is a cell type
in the single-cell configuration and a tissue in the bulk one.

### Tokenizing a new dataset

```bash
python scripts/ees_tokenize_reference.py \
    --h5ad your_data.h5ad \
    --reference data/gene_percentiles_pb.csv \
    --vocab data/ees_vocab.txt \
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
python scripts/train_ees_v2.py --holdout_study SRP235541 ...   # as step 4
python scripts/loso_predict.py \
    --model_path output/loso_SRP235541/best_tissue_model.pt \
    --holdout_study SRP235541 --restrict_to_present \
    --sentences data/ees_sentences_pb.txt \
    --cell_ids  data/ees_cell_ids_pb.txt \
    --metadata  data/cell_metadata_pb.csv \
    --out preds_SRP235541.csv
```

With `--holdout_study` unset the split is the original random one, bit for bit,
so the reported model stays reproducible. `scripts/verify_loso.py` checks that a
fold places exactly the withheld study in the test set and leaks no index into
training or validation.

## Running the bulk arm

```bash
python scripts/prepare_ees_data_with_tissue.py \
    --tpm_file data/tpm_values.csv --tissue_file data/arabi_tissues.csv \
    --output_dir data/ --min_tpm 1.0

python scripts/train_ees_v2.py \
    --sentences_file    data/ees_sentences.txt \
    --sample_ids_file   data/ees_sample_ids.txt \
    --tissue_file       data/arabi_tissues.csv \
    --vocab_file        data/ees_vocab_bulk.txt \
    --tissue_vocab_file data/tissue_vocab.txt \
    --model_size large --num_epochs 100

python scripts/extract_attention_grn.py --model_dir output/<run> --tissues leaf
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
