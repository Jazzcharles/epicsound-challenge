#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/test_and_submit.sh \
    --checkpoint /path/to/checkpoint.pyth \
    --audio-data /path/to/EPIC_audio.hdf5 \
    [--cfg configs/EPIC-Sounds/slowfast/SLOWFASTAUDIO_8x8_R50.yaml] \
    [--output-dir output_dir] \
    [--annotations-dir /path/to/epic-sounds-annotations] \
    [--test-list EPIC_Sounds_recognition_test_timestamps.pkl] \
    [--num-gpus 1] \
    [--cuda-visible-devices 0] \
    [--t-mod 0] [--sls-pt -1] [--sls-tl -1] [--sls-td -1] \
    [--zip-name my-submission.zip]

What it does:
1) Runs test with tools/run_net.py
2) Reads output_dir/scores/<test-list>.pkl
3) Converts it to Codabench test.json
4) Creates flat zip archive containing only test.json
EOF
}

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${ROOT_DIR}/.." && pwd)"

CFG="configs/EPIC-Sounds/slowfast/SLOWFASTAUDIO_8x8_R50.yaml"
OUTPUT_DIR="output_dir"
ANNOTATIONS_DIR="${REPO_ROOT}"
TEST_LIST="EPIC_Sounds_recognition_test_timestamps.pkl"
NUM_GPUS=1
CUDA_VISIBLE_DEVICES_VALUE=""
T_MOD=0
SLS_PT=2
SLS_TL=3
SLS_TD=1
ZIP_NAME="my-submission.zip"
CHECKPOINT_FILE_PATH=""
AUDIO_DATA_FILE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cfg)
      CFG="$2"; shift 2 ;;
    --output-dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    --annotations-dir)
      ANNOTATIONS_DIR="$2"; shift 2 ;;
    --test-list)
      TEST_LIST="$2"; shift 2 ;;
    --num-gpus)
      NUM_GPUS="$2"; shift 2 ;;
    --cuda-visible-devices)
      CUDA_VISIBLE_DEVICES_VALUE="$2"; shift 2 ;;
    --checkpoint)
      CHECKPOINT_FILE_PATH="$2"; shift 2 ;;
    --audio-data)
      AUDIO_DATA_FILE="$2"; shift 2 ;;
    --t-mod)
      T_MOD="$2"; shift 2 ;;
    --sls-pt)
      SLS_PT="$2"; shift 2 ;;
    --sls-tl)
      SLS_TL="$2"; shift 2 ;;
    --sls-td)
      SLS_TD="$2"; shift 2 ;;
    --zip-name)
      ZIP_NAME="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1 ;;
  esac
done

if [[ -z "${CHECKPOINT_FILE_PATH}" ]]; then
  echo "Error: --checkpoint is required." >&2
  exit 1
fi

if [[ -z "${AUDIO_DATA_FILE}" ]]; then
  echo "Error: --audio-data is required." >&2
  exit 1
fi

cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

if [[ -n "${CUDA_VISIBLE_DEVICES_VALUE}" ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_VALUE}"
fi

echo "[1/3] Running test..."
python tools/run_net.py \
  --cfg "${CFG}" \
  TRAIN.ENABLE False \
  TEST.ENABLE True \
  NUM_GPUS "${NUM_GPUS}" \
  OUTPUT_DIR "${OUTPUT_DIR}" \
  EPICSOUNDS.AUDIO_DATA_FILE "${AUDIO_DATA_FILE}" \
  EPICSOUNDS.ANNOTATIONS_DIR "${ANNOTATIONS_DIR}" \
  EPICSOUNDS.TEST_LIST "${TEST_LIST}" \
  TEST.CHECKPOINT_FILE_PATH "${CHECKPOINT_FILE_PATH}"

SCORES_PKL="${OUTPUT_DIR}/scores/${TEST_LIST}"
if [[ ! -f "${SCORES_PKL}" ]]; then
  echo "Error: score file not found: ${SCORES_PKL}" >&2
  echo "Check TEST_LIST/OUTPUT_DIR and whether test finished successfully." >&2
  exit 1
fi

SUBMIT_DIR="${OUTPUT_DIR}/submission"
JSON_PATH="${SUBMIT_DIR}/test.json"
ZIP_PATH="${SUBMIT_DIR}/${ZIP_NAME}"

echo "[2/3] Converting pkl to Codabench JSON..."
python scripts/convert_test_pkl_to_codalab.py \
  --input-pkl "${SCORES_PKL}" \
  --output-json "${JSON_PATH}" \
  --output-zip "${ZIP_PATH}" \
  --t-mod "${T_MOD}" \
  --sls-pt "${SLS_PT}" \
  --sls-tl "${SLS_TL}" \
  --sls-td "${SLS_TD}"

echo "[3/3] Done. Upload this file to Codabench:"
echo "${ZIP_PATH}"
