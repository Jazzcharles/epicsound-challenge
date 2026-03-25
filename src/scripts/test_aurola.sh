#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${ROOT_DIR}/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-/remote-home/jilanxu/checkpoints/AuroLA-7B}"
AUDIO_DATA_FILE="${AUDIO_DATA_FILE:-/raid/jilanxu/data/EPIC_audio.hdf5}"
ANNOTATIONS_DIR="${ANNOTATIONS_DIR:-${REPO_ROOT}}"
MODEL_NAME="${MODEL_NAME:-${MODEL_PATH##*/}}"
OUTPUT_DIR="${OUTPUT_DIR:-output_dir/${MODEL_NAME}}"
TEST_LIST="${TEST_LIST:-EPIC_Sounds_recognition_test_timestamps.pkl}"
BATCH_SIZE="${BATCH_SIZE:-2}"
TEXT_BATCH_SIZE="${TEXT_BATCH_SIZE:-32}"
NUM_GPUS="${NUM_GPUS:-1}"
MASTER_PORT="${MASTER_PORT:-29521}"

cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

COMMON_ARGS=(
  --model-path "${MODEL_PATH}"
  --audio-data-file "${AUDIO_DATA_FILE}"
  --annotations-dir "${ANNOTATIONS_DIR}"
  --split test
  --test-list "${TEST_LIST}"
  --output-pkl "${OUTPUT_DIR}/scores/${TEST_LIST}"
  --batch-size "${BATCH_SIZE}"
  --text-batch-size "${TEXT_BATCH_SIZE}"
)

if [[ "${NUM_GPUS}" -gt 1 ]]; then
  torchrun \
    --standalone \
    --nproc_per_node "${NUM_GPUS}" \
    --master_port "${MASTER_PORT}" \
    scripts/run_aurola_epicsounds.py \
    --ddp \
    "${COMMON_ARGS[@]}" \
    "$@"
else
  python scripts/run_aurola_epicsounds.py \
    "${COMMON_ARGS[@]}" \
    "$@"
fi
