#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EVAL_ROOT="$REPO_ROOT/artifacts/Overall_Performance"
PARTIALDIFF_ROOT="$REPO_ROOT/src/PartialDiffGED_main_table_snapshot"
CONDA="${CONDA_BIN:-conda}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
WORKERS="${WORKERS:-0}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-0}"
DATASET="IMDB"
MODEL_NAME="PartialDiff_IMDB_fixed_pairs"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/artifacts/model_save/partialdiff/IMDB_fixed_pairs/}"
EPOCH="${EPOCH:-5}"
RESULT_SUBDIR="${RESULT_SUBDIR:-partialdiff_app_bmao_refine}"
BATCH_SIZE="${BATCH_SIZE:-256}"
BATCH_SIZE_SMALL="${BATCH_SIZE_SMALL:-8192}"
BATCH_SIZE_LARGE="${BATCH_SIZE_LARGE:-256}"
TEST_K="${TEST_K:-10}"
K_SP="${K_SP:-50}"
APP_BMAO_SEARCH_STATES="${APP_BMAO_SEARCH_STATES:-100}"
APP_BMAO_ANCHOR_RATIO="${APP_BMAO_ANCHOR_RATIO:-0.2}"
APP_BMAO_WORKERS="${APP_BMAO_WORKERS:-32}"
APP_BMAO_TIMEOUT_SECONDS="${APP_BMAO_TIMEOUT_SECONDS:-120}"
APP_BMAO_GED_BIN="${APP_BMAO_GED_BIN:-$REPO_ROOT/third_party/App-BMao-tlimited_main_table/ged}"
if [[ -z "${FIXED_PAIR_ROOT:-}" ]]; then
  if [[ -d "$REPO_ROOT/artifacts/data/test/$DATASET" ]]; then
    FIXED_PAIR_ROOT="$REPO_ROOT/artifacts/data/test"
  else
    FIXED_PAIR_ROOT="$EVAL_ROOT/fixed_pairs"
  fi
fi
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/Overall_Performance/${RESULT_SUBDIR}/$DATASET}"
THREAD_ENV=()
if [ "$WORKERS" != "0" ]; then
  THREAD_ENV=(OMP_NUM_THREADS="$WORKERS" MKL_NUM_THREADS="$WORKERS" OPENBLAS_NUM_THREADS="$WORKERS" NUMEXPR_NUM_THREADS="$WORKERS" TORCH_NUM_THREADS="$WORKERS")
fi
mkdir -p "$OUT_DIR"
cd "$PARTIALDIFF_ROOT"
env "${THREAD_ENV[@]}" CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" "$CONDA" run --no-capture-output -n partialged python main_dense.py \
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
  --test-batch-size-small "$BATCH_SIZE_SMALL" \
  --test-batch-size-large "$BATCH_SIZE_LARGE" \
  --num-workers "$DATALOADER_WORKERS" \
  --test-k "$TEST_K" \
  --topk-approach parallel \
  --fixed-pair-root "$FIXED_PAIR_ROOT" \
  --max-test-pairs "${MAX_TEST_PAIRS:-0}" \
  --app-bmao-postprocess-enable \
  --refine-mode best \
  --app-bmao-search-backend external_app_bmao \
  --app-bmao-search-states "$APP_BMAO_SEARCH_STATES" \
  --app-bmao-anchor-ratio "$APP_BMAO_ANCHOR_RATIO" \
  --app-bmao-workers "$APP_BMAO_WORKERS" \
  --app-bmao-timeout-seconds "$APP_BMAO_TIMEOUT_SECONDS" \
  --app-bmao-diffusion-ub-enable \
  --app-bmao-ged-bin "$APP_BMAO_GED_BIN" \
  --profile-runtime-enable \
  --app-bmao-profile-enable
