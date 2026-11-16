#!/usr/bin/env bash
# 先离线运行 CASE 选择，再在 1/2/4/8/16-shot 上调用统一入口评测。

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
SELECTOR_MODEL="${SELECTOR_MODEL:-llama}"
DATASETS="${DATASETS:-sst5 paws banking77 boolq cmsqa}"
SHOTS="${SHOTS:-1 2 4 8 16}"
# 正式主结果默认由同一个 LLM 负责 validation reward 和最终答题；如需论文中的
# exemplar reuse/迁移设置，可显式把 EVAL_MODELS 改成多个模型。
EVAL_MODELS="${EVAL_MODELS:-$SELECTOR_MODEL}"
ENCODER_DEVICE="${ENCODER_DEVICE:-cuda:0}"
MAX_POOL_SIZE="${MAX_POOL_SIZE:-8000}"
VALIDATION_SIZE="${VALIDATION_SIZE:-20}"
CANDIDATE_SET_COUNT="${CANDIDATE_SET_COUNT:-100}"
TOP_M="${TOP_M:-10}"
MAX_ROUNDS="${MAX_ROUNDS:-100}"
SEED="${SEED:-42}"
FORCE_SELECTION="${FORCE_SELECTION:-0}"
CACHE_DIR="${CACHE_DIR:-data/case_hf_cache}"

ARTIFACT_DIR="${ARTIFACT_DIR:-checkpoints/case/$SELECTOR_MODEL}"
LOG_DIR="${LOG_DIR:-logs/case/$SELECTOR_MODEL}"
mkdir -p "$ARTIFACT_DIR" "$LOG_DIR"

# BERT 已缓存在本地；禁止每组 shot 启动时访问 Hub 做 HEAD 检查，避免临时
# SSL/代理故障中断长流水线。数据集仍可按需联网，且统一使用兼容的 CASE 缓存。
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if ! "$PYTHON_BIN" -c 'import numpy, torch, transformers, datasets, requests' >/dev/null 2>&1; then
  echo "当前 Python 缺少 CASE 所需依赖：$PYTHON_BIN" >&2
  exit 1
fi

echo "CASE pipeline: selector_model=$SELECTOR_MODEL pool=$MAX_POOL_SIZE"
echo "datasets=$DATASETS shots=$SHOTS eval_models=$EVAL_MODELS cache=$CACHE_DIR"

for dataset in $DATASETS; do
  for shots in $SHOTS; do
    artifact="$ARTIFACT_DIR/${dataset}_k${shots}.json"
    log="$LOG_DIR/select_${dataset}_k${shots}.log"
    if [[ "$FORCE_SELECTION" == "1" || ! -s "$artifact" ]]; then
      "$PYTHON_BIN" -u -m scripts.case_selection.select_case \
        --dataset "$dataset" \
        --num-shots "$shots" \
        --selector-model "$SELECTOR_MODEL" \
        --max-pool-size "$MAX_POOL_SIZE" \
        --validation-size "$VALIDATION_SIZE" \
        --candidate-set-count "$CANDIDATE_SET_COUNT" \
        --top-m "$TOP_M" \
        --max-rounds "$MAX_ROUNDS" \
        --seed "$SEED" \
        --encoder-device "$ENCODER_DEVICE" \
        --cache-dir "$CACHE_DIR" \
        --output "$artifact" \
        2>&1 | tee "$log"
    else
      echo "[跳过选择] 已存在 $artifact；设置 FORCE_SELECTION=1 可重算。"
    fi
  done
done

for shots in $SHOTS; do
  output="results/case_${SELECTOR_MODEL}_k${shots}"
  "$PYTHON_BIN" -u scripts/evaluate.py \
    --method case \
    --models $EVAL_MODELS \
    --datasets $DATASETS \
    --num-shots "$shots" \
    --case-selection-dir "$ARTIFACT_DIR" \
    --cache-dir "$CACHE_DIR" \
    --output-dir "$output" \
    2>&1 | tee "$LOG_DIR/evaluate_k${shots}.log"
done

echo "CASE 1/2/4/8/16-shot 流程完成。"
