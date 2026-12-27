#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EVAL_ROOT="$REPO_ROOT/artifacts/Overall_Performance"
PARTIALDIFF_ROOT="$REPO_ROOT/src/PartialDiffGED_main_table_snapshot"
CONDA="${CONDA_BIN:-conda}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
WORKERS="${WORKERS:-4}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-0}"
DATASET="ogbg-molhiv"
MODEL_NAME="PartialDiff_ogbg-molhiv"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/artifacts/model_save/partialdiff/ogbg-molhiv/}"
EPOCH="${EPOCH:-10}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
TEST_K="${TEST_K:-5}"
K_SP="${K_SP:-16}"
if [[ -z "${FIXED_PAIR_ROOT:-}" ]]; then
  if [[ -d "$REPO_ROOT/artifacts/data/test/$DATASET" ]]; then
    FIXED_PAIR_ROOT="$REPO_ROOT/artifacts/data/test"
  else
    FIXED_PAIR_ROOT="$EVAL_ROOT/fixed_pairs"
  fi
fi
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/Overall_Performance/partialdiff/$DATASET}"
mkdir -p "$OUT_DIR"
cd "$PARTIALDIFF_ROOT"
OMP_NUM_THREADS="$WORKERS" MKL_NUM_THREADS="$WORKERS" OPENBLAS_NUM_THREADS="$WORKERS" NUMEXPR_NUM_THREADS="$WORKERS" TORCH_NUM_THREADS="$WORKERS" CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$CONDA" run --no-capture-output -n partialged python main_dense.py \
  --abs-path "$REPO_ROOT/" \
  --data-path "$EVAL_ROOT/direct_data/" \
  --dataset "$DATASET" \
  --model-name "$MODEL_NAME" \
  --model-path "$MODEL_PATH" \
  --result-path "$OUT_DIR/" \
  --hidden-dim 32 32 24 24 \
  --gt-heads 4 \
  --partialdiff-keep-schedule "${PARTIALDIFF_KEEP_SCHEDULE:-alpha_bar}" \
  --reverse-decode-mode "${REVERSE_DECODE_MODE:-constrained}" \
  --dense-topk-enable \
  --dense-topk-start-layer 1 \
  --dense-topk-row "$K_SP" \
  --dense-topk-col "$K_SP" \
  --constrained-greedy-mode "${CONSTRAINED_GREEDY_MODE:-row_top1_unique_n2}" \
  --reverse-row-top1-repair-mode "${REVERSE_REPAIR_MODE:-every_step}" \
  --repair-max-rounds "${REPAIR_MAX_ROUNDS:-6}" \
  --renoise-mode "${RENOISE_MODE:-stochastic}" \
  --model-train 0 \
  --model-epoch-start "$EPOCH" \
  --model-epoch-end "$EPOCH" \
  --experiment test \
  --testset test \
  --test-batch-size "$BATCH_SIZE" \
  --num-workers "$DATALOADER_WORKERS" \
  --test-k "$TEST_K" \
  --topk-approach parallel \
  --fixed-pair-root "$FIXED_PAIR_ROOT" \
  --max-test-pairs "${MAX_TEST_PAIRS:-0}"
