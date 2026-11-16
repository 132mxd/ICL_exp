#!/usr/bin/env bash
# 训练 Qwen2.5-7B-Instruct + SST-5 GenICL；只生成偏好并训练，不执行最终推理。

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
用法：
  bash scripts/run_genicl_qwen_sst5.sh

执行 Qwen2.5-7B-Instruct + SST-5 全量偏好生成和 20000 步 KTO/LoRA 训练，
不启动或停止 vLLM，也不执行最终推理评测。默认使用 GPU 1，以避开 GPU 4
上现有的 Qwen vLLM 服务。

可选环境变量：GPU、FEEDBACK_BATCH_SIZE、FORCE_FEEDBACK、FORCE_TRAIN、
PYTHON_BIN、OUTPUT_DIR、LOG_DIR；含义与 Llama SST-5 脚本相同。
EOF
  exit 0
fi

export GPU="${GPU:-1}"
export DATASET="sst5"
export MODEL_FAMILY="qwen"
export MODEL_DISPLAY="Qwen2.5-7B-Instruct"
export BASE_MODEL="$PROJECT_ROOT/models/Qwen2.5-7B-Instruct"
export OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/checkpoints/genicl/qwen/sst5}"
export LOG_DIR="${LOG_DIR:-$PROJECT_ROOT/logs/genicl/qwen/sst5}"

exec bash "$SCRIPT_DIR/run_genicl_llama_sst5.sh" "$@"
