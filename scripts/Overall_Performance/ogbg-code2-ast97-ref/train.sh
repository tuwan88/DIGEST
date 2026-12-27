#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MAIN_ROOT="$REPO_ROOT/src/PartialDiffGED_main_table_snapshot"
CONDA="${CONDA_BIN:-conda}"
CONDA_ENV="${CONDA_ENV:-partialged}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
DATASET="ogbg-code2-ast97-ref"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/artifacts/Overall_Performance/direct_data}"
FIXED_TRAIN_ROOT="${FIXED_TRAIN_ROOT:-$REPO_ROOT/artifacts/data/train}"
MODEL_NAME="PartialDiff_code2_ast97"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/artifacts/model_save/partialdiff/code2_ast97}"
RESULT_PATH="${RESULT_PATH:-$REPO_ROOT/results/training/$DATASET}"
EPOCH_END="${EPOCH_END:-21}"
BATCH_SIZE="${BATCH_SIZE:-128}"
K_SP="${K_SP:-16}"

DATA_ARGS=(--data-path "$DATA_ROOT/")
if [[ -d "$FIXED_TRAIN_ROOT/$DATASET" && ! -d "$DATA_ROOT/json_data/$DATASET" ]]; then
  DATA_ARGS=(--fixed-pair-root "$FIXED_TRAIN_ROOT")
elif [[ ! -d "$DATA_ROOT/json_data/$DATASET" ]]; then
  echo "Dataset not found under $FIXED_TRAIN_ROOT/$DATASET or $DATA_ROOT/json_data/$DATASET" >&2
  exit 1
fi

mkdir -p "$MODEL_PATH" "$RESULT_PATH"
cd "$MAIN_ROOT"

CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$CONDA" run --no-capture-output -n "$CONDA_ENV" python main_dense.py \
  --abs-path "$REPO_ROOT/" \
  "${DATA_ARGS[@]}" \
  --dataset "$DATASET" \
  --model-name "$MODEL_NAME" \
  --model-path "$MODEL_PATH/" \
  --result-path "$RESULT_PATH/" \
  --hidden-dim 32 32 24 24 \
  --gt-heads 4 \
  --partialdiff-noise-mode "${PARTIALDIFF_NOISE_MODE:-bernoulli_drop}" \
  --partialdiff-keep-schedule "${PARTIALDIFF_KEEP_SCHEDULE:-alpha_bar}" \
  --dense-topk-enable \
  --dense-topk-start-layer 1 \
  --dense-topk-row "$K_SP" \
  --dense-topk-col "$K_SP" \
  --model-epoch-end "$EPOCH_END" \
  --save-every-epochs 1 \
  --batch-size "$BATCH_SIZE"
