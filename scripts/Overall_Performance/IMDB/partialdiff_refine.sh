#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EVAL_ROOT="$REPO_ROOT/artifacts/Overall_Performance"
PARTIALDIFF_ROOT="$REPO_ROOT/src/PartialDiffGED_main_table_snapshot"
CONDA="${CONDA_BIN:-conda}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
WORKERS="${WORKERS:-0}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-0}"
REFINE_RESULT_SUBDIR="${REFINE_RESULT_SUBDIR:-partialdiff_refine_gpu_paper}"
V9_BEAM_WIDTH="${V9_BEAM_WIDTH:-1024}"
V9_RERANK_POOL="${V9_RERANK_POOL:-4096}"
V9_BRANCH_WIDTH="${V9_BRANCH_WIDTH:-32}"
V9_CANDIDATE_CAP="${V9_CANDIDATE_CAP:-$V9_BRANCH_WIDTH}"
V9_MAX_SEARCH_DEPTH="${V9_MAX_SEARCH_DEPTH:-48}"
V9_LB_TIEBREAK_WEIGHT="${V9_LB_TIEBREAK_WEIGHT:-0}"
GPU_SEARCH_BATCH_SIZE="${GPU_SEARCH_BATCH_SIZE:-64}"
APP_BMAO_SEARCH_STATES="${APP_BMAO_SEARCH_STATES:-200}"
APP_BMAO_ANCHOR_RATIO="${APP_BMAO_ANCHOR_RATIO:-0.0}"
DATASET="IMDB"
MODEL_NAME="PartialDiff_IMDB_fixed_pairs"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/artifacts/model_save/partialdiff/IMDB_fixed_pairs/}"
EPOCH="${EPOCH:-5}"
BATCH_SIZE="${BATCH_SIZE:-256}"
BATCH_SIZE_SMALL="${BATCH_SIZE_SMALL:-8192}"
BATCH_SIZE_LARGE="${BATCH_SIZE_LARGE:-256}"
TEST_K="${TEST_K:-10}"
K_SP="${K_SP:-50}"
if [[ -z "${FIXED_PAIR_ROOT:-}" ]]; then
  if [[ -d "$REPO_ROOT/artifacts/data/test/$DATASET" ]]; then
    FIXED_PAIR_ROOT="$REPO_ROOT/artifacts/data/test"
  else
    FIXED_PAIR_ROOT="$EVAL_ROOT/fixed_pairs"
  fi
fi
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/Overall_Performance/${REFINE_RESULT_SUBDIR}/$DATASET}"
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
  --app-bmao-search-backend gpu_refine \
  --gpu-assignment-backend "${GPU_ASSIGNMENT_BACKEND:-row_top1_unique_n2}" \
  --gpu-search-batch-size "$GPU_SEARCH_BATCH_SIZE" \
  --app-bmao-search-states "$APP_BMAO_SEARCH_STATES" \
  --app-bmao-anchor-ratio "$APP_BMAO_ANCHOR_RATIO" \
  --gpu-beam-width "$V9_BEAM_WIDTH" \
  --gpu-branch-width "$V9_BRANCH_WIDTH" \
  --gpu-candidate-cap "$V9_CANDIDATE_CAP" \
  --gpu-max-search-depth "$V9_MAX_SEARCH_DEPTH" \
  --gpu-lb-type row_col_min \
  --gpu-lb-tiebreak-weight "$V9_LB_TIEBREAK_WEIGHT" \
  --gpu-rerank-pool "$V9_RERANK_POOL" \
  --profile-runtime-enable \
  --app-bmao-profile-enable
