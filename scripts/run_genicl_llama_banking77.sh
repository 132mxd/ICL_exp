#!/usr/bin/env bash
# 使用与 SST-5 完全相同的三阶段流程训练 Llama-3.1-8B + Banking77 GenICL。

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
用法：
  GPU=6 bash scripts/run_genicl_llama_banking77.sh

执行 Llama-3.1-8B + Banking77 全量偏好生成和 20000 步 KTO/LoRA 训练，
不启动 vLLM，也不执行推理评测。

可选环境变量：FEEDBACK_BATCH_SIZE、FORCE_FEEDBACK、FORCE_TRAIN、
PYTHON_BIN、OUTPUT_DIR、LOG_DIR；含义与 SST-5 脚本相同。
EOF
  exit 0
fi

export DATASET="banking77"
export OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/../checkpoints/genicl/llama/banking77}"
export LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/../logs/genicl/llama/banking77}"

exec bash "$SCRIPT_DIR/run_genicl_llama_sst5.sh" "$@"
