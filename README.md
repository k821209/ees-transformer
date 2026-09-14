# EES-Transformer V2

A dual-path transformer architecture for tissue classification and gene regulatory network inference from Arabidopsis RNA-seq data.

## Overview

EES-Transformer V2 converts continuous gene expression profiles into discrete **Extreme Expression Set (EES)** token sequences and processes them with a transformer model that simultaneously performs:

- **Tissue classification** (92% accuracy across 47 tissue types) from gene expression alone
- **Masked language modeling** with tissue conditioning for gene representation learning
- **Attention-derived gene regulatory networks** extracted post-hoc from learned attention patterns

### Architecture

```
Gene Embeddings → Shared Encoder (4 layers)
                         ↓
           ┌─────────────┴─────────────┐
           ↓                           ↓
    Tissue Encoder (2 layers)    [+ Tissue Embedding]
           ↓                           ↓
    Tissue Head                  MLM Encoder (4 layers)
           ↓                           ↓
    Predict Tissue               MLM Head
    (from genes only)            (tissue-conditioned)
```

The tissue classifier **never** sees the tissue embedding, preventing information leakage. The MLM branch uses tissue conditioning to learn tissue-specific gene expression patterns.

### EES Representation

For each sample, genes with expression above the 95th percentile (per-gene) are labeled `GENE_UP`, and genes below the 5th percentile are labeled `GENE_DOWN`. This converts each sample into a variable-length sequence of discrete tokens, analogous to a sentence in NLP.

## Installation

### Requirements

- Python >= 3.8
- PyTorch >= 1.12
- NumPy, Pandas, Matplotlib, scikit-learn, SciPy

```bash
pip install torch numpy pandas matplotlib scikit-learn scipy
```

## Usage

### 1. Data Preparation

Convert a TPM expression matrix to EES sentences:

```bash
python scripts/prepare_ees_data_with_tissue.py \
    --tpm_file data/tpm_values.csv \
    --tissue_file data/arabi_tissues.csv \
    --output_dir data/ \
    --min_tpm 1.0 \
    --lower_percentile 5.0 \
    --upper_percentile 95.0
```

**Input:**
- `tpm_values.csv`: TPM expression matrix (genes x samples)
- `arabi_tissues.csv`: Tissue labels with columns `Run,tissue`

**Output:**
- `ees_sentences.txt`: One EES sentence per sample
- `ees_vocab.txt`: Token vocabulary
- `ees_sample_ids.txt`: Sample IDs
- `tissue_vocab.txt`: Tissue labels

### 2. Training

```bash
python scripts/train_ees_v2.py \
    --sentences_file data/ees_sentences.txt \
    --sample_ids_file data/ees_sample_ids.txt \
    --tissue_file data/arabi_tissues.csv \
    --vocab_file data/ees_vocab_bulk.txt \
    --tissue_vocab_file data/tissue_vocab.txt \
    --output_dir ./output \
    --model_size large \
    --batch_size 4 \
    --num_epochs 100
```

Model sizes: `small` (12M params), `medium` (46M), `large` (145M).

### 3. Extract Gene Importance

```bash
python scripts/extract_tissue_gene_importance.py \
    --model_dir output/ees_v2_run_YYYYMMDD_HHMMSS \
    --method attention
```

### 4. Extract Attention-Derived GRNs

```bash
python scripts/extract_attention_grn.py \
    --model_dir output/ees_v2_run_YYYYMMDD_HHMMSS \
    --tissue leaf \
    --output_dir analysis/grn
```

### 5. Analyze Pair Tissue Specificity

```bash
python scripts/analyze_pair_tissue_specificity.py \
    --grn_dir analysis/grn_allsamples \
    --output_dir results
```

## Trained Model

Our best model trained on 12,644 Arabidopsis RNA-seq samples:

| Metric | Value |
|--------|-------|
| Validation tissue accuracy | 92.2% |
| Training tissue accuracy | 99.2% |
| Number of tissues | 47 |
| Vocabulary size | 46,728 tokens |
| Model parameters | 144.6M |
| Epochs trained | 65 (best at epoch 63) |

Pre-trained weights are available at: [TODO: HuggingFace URL]

## Data

The preprocessed EES data and raw TPM matrix are available at: [TODO: Zenodo DOI]

RNA-seq samples were obtained from public repositories (NCBI SRA). Sample accessions are listed in `data/ees_sample_ids.txt`.

## Project Structure

```
├── src/
│   ├── model/
│   │   └── ees_transformer_v2.py    # Model architecture
│   └── data/
│       └── ees_dataset_tissue.py    # Dataset and tokenizer
├── scripts/
│   ├── train_ees_v2.py              # Training loop
│   ├── prepare_ees_data_with_tissue.py  # TPM → EES conversion
│   ├── extract_tissue_gene_importance.py  # Attention-based gene importance
│   ├── extract_attention_grn.py     # GRN extraction from attention
│   ├── analyze_pair_tissue_specificity.py  # Pair specificity analysis
│   ├── analyze_tissue_accuracy.py   # Per-tissue accuracy breakdown
│   ├── plot_training_curves.py      # Training visualization
│   └── sample_status_report.py      # Dataset statistics
└── data/
    ├── arabi_tissues.csv            # Tissue labels (12,644 samples)
    ├── ees_vocab.txt                # Token vocabulary (46,728 tokens)
    ├── tissue_vocab.txt             # 47 tissue types
    └── external_references/         # PlantTFDB, Ensembl annotations
```

## Citation

If you use this code, please cite:

```
[TODO: bioRxiv preprint DOI]
```

## License

[TODO: License]
