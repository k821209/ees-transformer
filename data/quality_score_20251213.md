# scRNA-seq Dataset Quality Score Calculation

## Overview

This document describes the quality scoring methodology used to evaluate and rank scRNA-seq datasets from the scPlantDB database.

## Data Source

- **Database**: scPlantDB (https://biobigdata.nju.edu.cn/scplantdb/dataset)
- **Total Datasets**: 30 h5ad files
- **Total Cells**: 1,369,929
- **Organism**: Plant (Arabidopsis thaliana)

## Quality Metrics

### 1. Mean UMI Counts per Cell (MeanCounts)
- **Definition**: Average total UMI (Unique Molecular Identifier) counts per cell
- **Interpretation**: Higher values indicate deeper sequencing depth
- **Range in dataset**: 1,398 - 16,260

### 2. Mean Genes per Cell (MeanGenes)
- **Definition**: Average number of genes detected (non-zero expression) per cell
- **Interpretation**: Higher values indicate better transcriptome complexity capture
- **Range in dataset**: 527 - 4,123

### 3. Sparsity
- **Definition**: Percentage of zero values in the expression matrix
- **Calculation**: `(1 - nnz / (n_cells * n_genes)) * 100`
- **Interpretation**: Lower sparsity means more information per cell
- **Range in dataset**: 92.3% - 98.9%

### 4. Low Quality Cell Fraction (LowQual%)
- **Definition**: Percentage of cells with total counts < 100
- **Interpretation**: Lower is better (indicates pre-filtering was done)
- **Result**: 0% for all datasets (all pre-filtered)

## Quality Score Formula

```
Quality Score = Depth Score + Complexity Score + Density Score
```

Where:
- **Depth Score (40%)**: `(MeanCounts / MaxMeanCounts) * 40`
- **Complexity Score (40%)**: `(MeanGenes / MaxMeanGenes) * 40`
- **Density Score (20%)**: `((100 - Sparsity) / 10) * 20`

### Rationale

| Component | Weight | Justification |
|-----------|--------|---------------|
| Sequencing Depth | 40% | Critical for detecting lowly expressed genes and rare cell types |
| Gene Complexity | 40% | Indicates biological information richness per cell |
| Information Density | 20% | Lower sparsity means more reliable expression estimates |

## Quality Tiers

| Tier | Score Range | Description |
|------|-------------|-------------|
| High | >= 50 | Excellent for most analyses |
| Medium | 40 - 49 | Good quality, suitable for general use |
| Low | < 40 | May require additional filtering or careful interpretation |

## Results

### Ranked Dataset List

| Rank | Dataset | Cells | Genes | MeanCounts | MeanGenes | Sparsity | Score |
|------|---------|------:|------:|-----------:|----------:|---------:|------:|
| 1 | CRA002977_1 | 10,947 | 53,678 | 16,259.8 | 2,851.6 | 94.7% | 78.3 |
| 2 | SRP253497 | 7,242 | 53,678 | 11,568.4 | 2,719.5 | 94.9% | 65.0 |
| 3 | SRP330542 | 22,606 | 53,678 | 3,287.4 | 4,122.5 | 92.3% | 63.4 |
| 4 | SRP332285 | 16,017 | 53,678 | 3,162.6 | 3,403.4 | 93.7% | 53.5 |
| 5 | SRP235541 | 27,798 | 53,678 | 3,079.4 | 3,362.8 | 93.7% | 52.7 |
| 6 | SRP292306 | 5,947 | 53,678 | 2,359.7 | 2,902.3 | 94.6% | 44.8 |
| 7 | SRP267870 | 209,482 | 53,678 | 2,979.3 | 2,607.1 | 95.1% | 42.3 |
| 8 | SRP171040 | 33,956 | 53,678 | 2,779.0 | 2,585.4 | 95.2% | 41.6 |
| 9 | CRA002977_2 | 63,034 | 53,678 | 2,903.9 | 2,466.1 | 95.4% | 40.3 |
| 10 | SRP173393 | 13,252 | 53,678 | 2,877.4 | 2,439.2 | 95.5% | 39.8 |
| 11 | ERP132245 | 2,018 | 53,678 | 2,454.7 | 2,416.3 | 95.5% | 38.5 |
| 12 | SRP394711 | 356,513 | 53,678 | 2,900.5 | 2,246.4 | 95.8% | 37.3 |
| 13 | SRP398011 | 22,882 | 53,678 | 2,456.3 | 2,256.1 | 95.8% | 36.3 |
| 14 | SRP374045 | 110,032 | 53,678 | 2,955.2 | 2,047.0 | 96.2% | 34.8 |
| 15 | SRP279055 | 20,787 | 49,156 | 4,271.1 | 1,720.8 | 96.5% | 34.2 |
| 16 | SRP247828_1 | 41,551 | 53,678 | 2,622.7 | 1,813.0 | 96.6% | 30.8 |
| 17 | SRP166333 | 16,949 | 53,678 | 2,487.4 | 1,745.9 | 96.7% | 29.6 |
| 18 | SRP280069 | 49,016 | 53,678 | 2,164.1 | 1,759.3 | 96.7% | 28.9 |
| 19 | SRP247828_3 | 44,941 | 53,678 | 2,488.7 | 1,638.4 | 96.9% | 28.1 |
| 20 | SRP182008 | 13,514 | 53,678 | 3,256.0 | 1,286.0 | 97.6% | 25.3 |
| 21 | SRP273996 | 10,431 | 53,678 | 2,453.6 | 1,346.4 | 97.5% | 24.1 |
| 22 | SRP247828_2 | 93,300 | 53,678 | 2,250.0 | 1,271.6 | 97.6% | 22.6 |
| 23 | SRP320285 | 15,662 | 53,678 | 2,472.3 | 1,162.0 | 97.8% | 21.7 |
| 24 | SRP338044 | 50,418 | 53,678 | 2,227.6 | 1,025.2 | 98.1% | 19.2 |
| 25 | SRP285817 | 17,553 | 53,678 | 2,031.2 | 1,027.6 | 98.1% | 18.8 |
| 26 | SRP285040 | 1,206 | 53,678 | 1,398.2 | 928.4 | 98.3% | 15.9 |
| 27 | SRP307169 | 17,441 | 53,678 | 1,663.6 | 856.8 | 98.4% | 15.6 |
| 28 | DRP009643 | 15,400 | 53,678 | 1,629.3 | 760.9 | 98.6% | 14.2 |
| 29 | SRP169576 | 35,665 | 49,106 | 1,499.0 | 612.1 | 98.8% | 12.1 |
| 30 | SRP148288 | 24,369 | 49,202 | 1,424.7 | 527.4 | 98.9% | 10.8 |

### Summary by Quality Tier

| Tier | Files | Cells | % of Total Cells |
|------|------:|------:|-----------------:|
| High (>= 50) | 5 | 84,610 | 6.2% |
| Medium (40-49) | 5 | 325,627 | 23.8% |
| Low (< 40) | 20 | 959,692 | 70.0% |
| **Total** | **30** | **1,369,929** | **100%** |

### High Quality Datasets (Score >= 50)

| Dataset | Cells | Score | Notes |
|---------|------:|------:|-------|
| CRA002977_1 | 10,947 | 78.3 | Highest sequencing depth |
| SRP253497 | 7,242 | 65.0 | High depth and complexity |
| SRP330542 | 22,606 | 63.4 | Highest gene complexity |
| SRP332285 | 16,017 | 53.5 | Balanced metrics |
| SRP235541 | 27,798 | 52.7 | Good balance, larger cell count |

## Gene Compatibility

| Gene Count | Files | Cells | Compatibility |
|------------|------:|------:|---------------|
| 53,678 | 27 | 1,289,108 | Full compatibility |
| 49,202 | 1 | 24,369 | Missing ~4,500 genes |
| 49,156 | 1 | 20,787 | Missing ~4,500 genes |
| 49,106 | 1 | 35,665 | Missing ~4,500 genes |

## Recommendations

1. **For high-quality analysis**: Use datasets with score >= 50 (5 files, 84,610 cells)
2. **For larger sample size**: Use datasets with score >= 40 (10 files, 410,281 cells)
3. **For maximum coverage**: Use all 27 files with 53,678 genes (1,289,108 cells)

## Selected Threshold

**Threshold: Score >= 40**

| Dataset | Cells | Score |
|---------|------:|------:|
| CRA002977_1 | 10,947 | 78.3 |
| SRP253497 | 7,242 | 65.0 |
| SRP330542 | 22,606 | 63.4 |
| SRP332285 | 16,017 | 53.5 |
| SRP235541 | 27,798 | 52.7 |
| SRP292306 | 5,947 | 44.8 |
| SRP267870 | 209,482 | 42.3 |
| SRP171040 | 33,956 | 41.6 |
| CRA002977_2 | 63,034 | 40.3 |
| SRP173393 | 13,252 | 39.8 |
| **TOTAL** | **410,281** | |

Configuration saved to: `selected_datasets.json`

## Code

```python
import anndata as ad
import numpy as np
from scipy import sparse

def calculate_quality_score(h5ad_path):
    adata = ad.read_h5ad(h5ad_path)
    X = adata.X
    n_cells, n_genes = adata.shape

    if sparse.issparse(X):
        total_counts = np.array(X.sum(axis=1)).flatten()
        genes_per_cell = np.array((X > 0).sum(axis=1)).flatten()
        sparsity = (1 - X.nnz / (n_cells * n_genes)) * 100
    else:
        total_counts = X.sum(axis=1)
        genes_per_cell = (X > 0).sum(axis=1)
        sparsity = (X == 0).sum() / X.size * 100

    return {
        'mean_counts': np.mean(total_counts),
        'mean_genes': np.mean(genes_per_cell),
        'sparsity': sparsity
    }

# Quality score calculation (after getting metrics for all files)
def compute_score(metrics, max_counts, max_genes):
    depth_score = (metrics['mean_counts'] / max_counts) * 40
    complexity_score = (metrics['mean_genes'] / max_genes) * 40
    density_score = ((100 - metrics['sparsity']) / 10) * 20
    return depth_score + complexity_score + density_score
```

## Date

Generated: 2025-12-13
