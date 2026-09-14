#!/bin/bash
# Run EES data preparation for Arabidopsis scRNA-seq
# Usage: ./run_prepare_data.sh

set -e

CONDA_ENV="scrnaseq-llm"
H5AD_FILE="data/combined_quality40.h5ad"
OUTPUT_DIR="data/"
CELLTYPE_COLUMN="Celltype"

# Percentile thresholds (computed on non-zero values)
LOWER_PERCENTILE=10.0
UPPER_PERCENTILE=90.0

# Minimum cells expressing a gene to include it
MIN_EXPRESSING_CELLS=50

# Minimum tokens per cell to include the cell
MIN_TOKENS=10

echo "=============================================="
echo "EES Data Preparation for scRNA-seq"
echo "=============================================="
echo "Input: ${H5AD_FILE}"
echo "Output: ${OUTPUT_DIR}"
echo "Cell type column: ${CELLTYPE_COLUMN}"
echo "Percentiles: ${LOWER_PERCENTILE}% / ${UPPER_PERCENTILE}% (non-zero)"
echo "Min expressing cells: ${MIN_EXPRESSING_CELLS}"
echo "Min tokens per cell: ${MIN_TOKENS}"
echo "=============================================="

conda run -n ${CONDA_ENV} python scripts/prepare_ees_data_scrnaseq.py \
    --h5ad_file ${H5AD_FILE} \
    --output_dir ${OUTPUT_DIR} \
    --celltype_column ${CELLTYPE_COLUMN} \
    --lower_percentile ${LOWER_PERCENTILE} \
    --upper_percentile ${UPPER_PERCENTILE} \
    --min_expressing_cells ${MIN_EXPRESSING_CELLS} \
    --min_tokens ${MIN_TOKENS}

echo ""
echo "=============================================="
echo "Data preparation complete!"
echo "=============================================="
echo "Output files:"
ls -lh ${OUTPUT_DIR}ees_*.txt ${OUTPUT_DIR}cell*.* ${OUTPUT_DIR}gene_percentiles.csv 2>/dev/null || true
