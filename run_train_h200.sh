#!/bin/bash
# Train EES Transformer V2 with DDP on 4x H100 NVL GPUs
# Usage: ./run_train_h200.sh
#
# Supports two modes:
#   DDP (default): Uses torchrun with 4 H100 GPUs for distributed training
#   Single GPU:    Set NUM_GPUS=1 to use a single H100

set -e

CONDA_ENV="scrnaseq-llm"

# Input files. *_pb come from scripts/build_pseudobulk_ees.py:
# random k=10 cell pooling within (cleaned_label, source_file) groups,
# 5/95 percentile thresholds (data/gene_percentiles_5_95.csv) to keep
# token counts comparable to single-cell. ~181k pseudo-bulks, 31 labels.
DATA_DIR="data/"
SENTENCES_FILE="${DATA_DIR}ees_sentences_pb.txt"
CELL_IDS_FILE="${DATA_DIR}ees_cell_ids_pb.txt"
CELL_METADATA_FILE="${DATA_DIR}cell_metadata_pb.csv"
VOCAB_FILE="${DATA_DIR}ees_vocab.txt"
CELLTYPE_VOCAB_FILE="${DATA_DIR}celltype_vocab_clean.txt"

# Output directory
OUTPUT_DIR="output/"

# Log directory (per-rank stdout/stderr + combined run log)
LOG_DIR="${OUTPUT_DIR}logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/run.log"

# Diagnostics env vars — surface full tracebacks and NCCL/distributed errors
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_SHOW_CPP_STACKTRACES=1
export TORCHELASTIC_ERROR_FILE="${LOG_DIR}/torchelastic_error.json"
# CUDA_LAUNCH_BLOCKING=1 was set during debug to force sync CUDA for accurate
# tracebacks; it costs 2-3x throughput. Re-enable temporarily if you need to
# pinpoint a CUDA error to its launching Python frame.
# export CUDA_LAUNCH_BLOCKING=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
export PYTHONFAULTHANDLER=1
export PYTHONUNBUFFERED=1

# GPU configuration
# 4x H100 NVL (96 GB each) -- physical indices 0-3 (PCI 01,21,41,61).
# CUDA_VISIBLE_DEVICES=4,5,6,7 still maps to the H100s on this host because
# the default FASTEST_FIRST ordering ranks H100s first; verified via UUIDs.
export CUDA_VISIBLE_DEVICES=4,5,6,7
NUM_GPUS=4

# Model configuration
# Sized to fill H100 NVL memory (~70-80 GB / 96 GB per GPU).
MODEL_SIZE="large"
BATCH_SIZE=20         # Per-GPU batch size (20 x 4 GPUs = 80 effective)
MAX_LENGTH=1024
NUM_EPOCHS=100
LEARNING_RATE=1e-4

# Contrastive learning doubles memory - disable initially
USE_CONTRASTIVE=""    # Set to "--use_contrastive" once base training works

echo "=============================================="
echo "Training EES Transformer V2 Dual-Path (DDP)"
echo "=============================================="
echo "GPUs: ${NUM_GPUS}x H100 NVL (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
echo "Model size: ${MODEL_SIZE}"
echo "Batch size: ${BATCH_SIZE} per GPU (${NUM_GPUS}x = $((BATCH_SIZE * NUM_GPUS)) effective)"
echo "Max length: ${MAX_LENGTH}"
echo "Epochs: ${NUM_EPOCHS}"
echo "Learning rate: ${LEARNING_RATE}"
echo "Contrastive: ${USE_CONTRASTIVE:-disabled}"
echo "=============================================="

# Check input files exist
for f in ${SENTENCES_FILE} ${CELL_IDS_FILE} ${CELL_METADATA_FILE} ${VOCAB_FILE} ${CELLTYPE_VOCAB_FILE}; do
    if [ ! -f "$f" ]; then
        echo "ERROR: Required file not found: $f"
        echo "Please run ./run_prepare_data.sh first"
        exit 1
    fi
done

# Create output directory
mkdir -p ${OUTPUT_DIR}

echo "Log directory: ${LOG_DIR}"
echo "Combined run log: ${RUN_LOG}"
echo "=============================================="

# Capture exit status while still teeing live output to the terminal.
# Disable `set -e` around torchrun so the diagnostic block below can still run
# when training fails; re-enable after.
set +e
set -o pipefail

# Run training with DDP via torchrun
if [ "${NUM_GPUS}" -gt 1 ]; then
    echo "Launching DDP training with torchrun (${NUM_GPUS} processes)..."
    # --redirects 3: per-rank stdout+stderr -> files under --log_dir
    # --tee 3      : also stream per-rank stdout+stderr to the parent terminal
    conda run --no-capture-output -n ${CONDA_ENV} \
        torchrun \
        --nproc_per_node=${NUM_GPUS} \
        --log_dir="${LOG_DIR}" \
        --redirects=3 \
        --tee=3 \
        scripts/train_ees_v2.py \
        --sentences_file ${SENTENCES_FILE} \
        --sample_ids_file ${CELL_IDS_FILE} \
        --tissue_file ${CELL_METADATA_FILE} \
        --vocab_file ${VOCAB_FILE} \
        --tissue_vocab_file ${CELLTYPE_VOCAB_FILE} \
        --output_dir ${OUTPUT_DIR} \
        --model_size ${MODEL_SIZE} \
        --batch_size ${BATCH_SIZE} \
        --max_length ${MAX_LENGTH} \
        --num_epochs ${NUM_EPOCHS} \
        --learning_rate ${LEARNING_RATE} \
        --num_workers 4 \
        --log_steps 100 \
        ${USE_CONTRASTIVE} 2>&1 | tee "${RUN_LOG}"
    STATUS=${PIPESTATUS[0]}
else
    echo "Launching single-GPU training..."
    conda run --no-capture-output -n ${CONDA_ENV} \
        python -u scripts/train_ees_v2.py \
        --sentences_file ${SENTENCES_FILE} \
        --sample_ids_file ${CELL_IDS_FILE} \
        --tissue_file ${CELL_METADATA_FILE} \
        --vocab_file ${VOCAB_FILE} \
        --tissue_vocab_file ${CELLTYPE_VOCAB_FILE} \
        --output_dir ${OUTPUT_DIR} \
        --model_size ${MODEL_SIZE} \
        --batch_size ${BATCH_SIZE} \
        --max_length ${MAX_LENGTH} \
        --num_epochs ${NUM_EPOCHS} \
        --learning_rate ${LEARNING_RATE} \
        --num_workers 4 \
        --log_steps 100 \
        ${USE_CONTRASTIVE} 2>&1 | tee "${RUN_LOG}"
    STATUS=${PIPESTATUS[0]}
fi

set -e

if [ "${STATUS}" -ne 0 ]; then
    echo ""
    echo "=============================================="
    echo "Training FAILED with exit code ${STATUS}"
    echo "=============================================="
    echo "Combined run log : ${RUN_LOG}"
    echo "Per-rank logs    : ${LOG_DIR}"
    if [ -f "${TORCHELASTIC_ERROR_FILE}" ]; then
        echo ""
        echo "--- torchelastic error file (${TORCHELASTIC_ERROR_FILE}) ---"
        cat "${TORCHELASTIC_ERROR_FILE}"
        echo "--- end error file ---"
    fi
    # Dump the last lines of every per-rank stderr so the failing rank is visible
    echo ""
    echo "--- last 80 lines of each rank's stderr ---"
    for f in "${LOG_DIR}"/*/attempt_*/*/stderr.log "${LOG_DIR}"/*stderr*.log; do
        [ -f "$f" ] || continue
        echo ""
        echo "### $f"
        tail -n 80 "$f"
    done
    exit "${STATUS}"
fi

echo ""
echo "=============================================="
echo "Training complete!"
echo "=============================================="
echo "Model saved to: ${OUTPUT_DIR}"
ls -lh ${OUTPUT_DIR}*.pt 2>/dev/null || true
