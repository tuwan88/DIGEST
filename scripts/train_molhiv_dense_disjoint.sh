#!/usr/bin/env bash
# Train or evaluate the dense PartialDiffGED variant on ogbg-molhiv.
# Examples:
#   bash scripts/train_molhiv_dense_disjoint.sh train_dense
#   CUDA_VISIBLE_DEVICES=0 EPOCH_END=10 bash scripts/train_molhiv_dense_disjoint.sh all

set -euo pipefail

MODE="${1:-all}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAIN_ROOT="${REPO_ROOT}/src/PartialDiffGED_main_table_snapshot"
MAIN_PY="${MAIN_ROOT}/main_dense.py"

if [[ ! -f "${MAIN_PY}" ]]; then
  echo "[ERROR] Training entry point not found: ${MAIN_PY}" >&2
  exit 1
fi

if [[ -f "${REPO_ROOT}/scripts/activate_runtime.sh" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/scripts/activate_runtime.sh"
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET="${DATASET:-ogbg-molhiv}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/artifacts/Overall_Performance/direct_data}"
FIXED_TRAIN_ROOT="${FIXED_TRAIN_ROOT:-${REPO_ROOT}/artifacts/data/train}"
FIXED_TEST_ROOT="${FIXED_TEST_ROOT:-${REPO_ROOT}/artifacts/data/test}"
EPOCH_START="${EPOCH_START:-0}"
EPOCH_END="${EPOCH_END:-10}"
TEST_EPOCH="${TEST_EPOCH:-${EPOCH_END}}"
BATCH_SIZE="${BATCH_SIZE:-128}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-1024}"
TEST_K="${TEST_K:-5}"
K_SP="${K_SP:-16}"
NUM_WORKERS="${NUM_WORKERS:-0}"
CONSTRAINED_GREEDY_MODE="${CONSTRAINED_GREEDY_MODE:-row_top1_unique_n2}"

DENSE_TAG="${DATASET}_lightgt_dense_e${EPOCH_END}"
OUTPUT_ROOT="${REPO_ROOT}/results/training"
DENSE_MODEL_PATH="${OUTPUT_ROOT}/models/${DENSE_TAG}"
DENSE_RESULT_PATH="${OUTPUT_ROOT}/metrics/${DENSE_TAG}"

mkdir -p "${DENSE_MODEL_PATH}" "${DENSE_RESULT_PATH}"

DATA_ARGS=()
resolve_data_args() {
  local split_kind="$1"
  if [[ "${split_kind}" == "train" && -d "${FIXED_TRAIN_ROOT}/${DATASET}" ]]; then
    DATA_ARGS=("--fixed-pair-root" "${FIXED_TRAIN_ROOT}")
  elif [[ "${split_kind}" == "test" && -d "${FIXED_TEST_ROOT}/${DATASET}" ]]; then
    DATA_ARGS=("--fixed-pair-root" "${FIXED_TEST_ROOT}")
  elif [[ -d "${DATA_ROOT}/json_data/${DATASET}" ]]; then
    DATA_ARGS=("--data-path" "${DATA_ROOT}/")
  else
    echo "[ERROR] Dataset ${DATASET} not found under ${FIXED_TRAIN_ROOT}, ${FIXED_TEST_ROOT}, or ${DATA_ROOT}/json_data." >&2
    exit 1
  fi
}

run_train_dense() {
  resolve_data_args train
  (
    cd "${MAIN_ROOT}"
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" "${MAIN_PY}" \
      --abs-path "${REPO_ROOT}/" "${DATA_ARGS[@]}" \
      --dataset "${DATASET}" --denoise-network lightgt_dense \
      --hidden-dim 32 32 24 24 --gt-heads 4 \
      --dense-topk-enable --dense-topk-start-layer 1 --dense-topk-row "${K_SP}" --dense-topk-col "${K_SP}" \
      --model-name "${DENSE_TAG}" --model-train 1 \
      --model-epoch-start "${EPOCH_START}" --model-epoch-end "${EPOCH_END}" \
      --save-every-epochs 1 --batch-size "${BATCH_SIZE}" --num-workers "${NUM_WORKERS}" \
      --disable-tqdm --model-path "${DENSE_MODEL_PATH}/" --result-path "${DENSE_RESULT_PATH}/"
  )
}

run_test_dense() {
  resolve_data_args test
  (
    cd "${MAIN_ROOT}"
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" "${MAIN_PY}" \
      --abs-path "${REPO_ROOT}/" "${DATA_ARGS[@]}" \
      --dataset "${DATASET}" --denoise-network lightgt_dense \
      --hidden-dim 32 32 24 24 --gt-heads 4 \
      --dense-topk-enable --dense-topk-start-layer 1 --dense-topk-row "${K_SP}" --dense-topk-col "${K_SP}" \
      --model-name "${DENSE_TAG}" --model-train 0 \
      --model-epoch-start "${TEST_EPOCH}" --model-epoch-end "${TEST_EPOCH}" \
      --test-k "${TEST_K}" --topk-approach parallel --test-batch-size "${TEST_BATCH_SIZE}" \
      --num-workers "${NUM_WORKERS}" --disable-tqdm \
      --constrained-greedy-mode "${CONSTRAINED_GREEDY_MODE}" \
      --model-path "${DENSE_MODEL_PATH}/" --result-path "${DENSE_RESULT_PATH}/"
  )
}

unsupported_disjoint() {
  echo "[ERROR] lightgt_disjoint is not included in src/PartialDiffGED_main_table_snapshot; use train_dense / test_dense." >&2
  exit 2
}

case "${MODE}" in
  train_dense) run_train_dense ;;
  test_dense) run_test_dense ;;
  train_disjoint|test_disjoint|train_all|test_all) unsupported_disjoint ;;
  all) run_train_dense; run_test_dense ;;
  *)
    echo "Usage: $0 {train_dense|test_dense|all}" >&2
    exit 2
    ;;
esac
