#!/usr/bin/env bash
# 顺序运行 Llama-3.1-8B 的 GenICL 偏好生成和 KTO/LoRA 训练；默认数据集为 SST-5。

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/../envs/genicl/bin/python}"
GPU="${GPU:-6}"
FORCE_FEEDBACK="${FORCE_FEEDBACK:-0}"
FORCE_TRAIN="${FORCE_TRAIN:-0}"
FEEDBACK_BATCH_SIZE="${FEEDBACK_BATCH_SIZE:-8}"

DATASET="${DATASET:-sst5}"
MODEL_FAMILY="${MODEL_FAMILY:-llama}"
MODEL_DISPLAY="${MODEL_DISPLAY:-Llama-3.1-8B}"
BASE_MODEL="${BASE_MODEL:-$PROJECT_ROOT/models/Llama-3.1-8B-Instruct}"
E5_MODEL="intfloat/e5-base-v2"
SEED="987"

OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/checkpoints/genicl/$MODEL_FAMILY/$DATASET}"
LOG_DIR="${LOG_DIR:-$PROJECT_ROOT/logs/genicl/$MODEL_FAMILY/$DATASET}"
MAX_STEPS="20000"
WARMUP_STEPS="3000"
SAVE_STEPS="2000"
DEEPSPEED_CONFIG="$PROJECT_ROOT/scripts/genicl_training/deepspeed_zero2_fp16.json"

usage() {
  cat <<'EOF'
用法：
  bash scripts/run_genicl_llama_sst5.sh

默认执行 Llama-3.1-8B + SST-5 全量偏好生成和 20000 步训练，不执行推理评测。

常用环境变量：
  GPU=6                     使用的物理 GPU 编号或逗号分隔的多卡列表
  FEEDBACK_BATCH_SIZE=8     公式（5）评分批大小；显存不足时改为 4、2 或 1
  FORCE_FEEDBACK=1          即使 preferences.json 已存在也重新生成
  FORCE_TRAIN=1             即使最终 checkpoint 已存在也重新训练
  PYTHON_BIN=/path/python   覆盖 GenICL Python 路径
  OUTPUT_DIR=/path          覆盖 checkpoint 输出目录
  LOG_DIR=/path             覆盖日志目录

示例：
  GPU=6 bash scripts/run_genicl_llama_sst5.sh
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
if [[ $# -gt 0 ]]; then
  echo "未知参数：$1；本脚本通过环境变量接收配置。" >&2
  usage >&2
  exit 2
fi

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="$GPU"
GPU_COUNT="$(awk -F',' '{print NF}' <<<"$GPU")"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "找不到 GenICL Python：$PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -f "$BASE_MODEL/config.json" ]]; then
  echo "找不到 Llama 模型：$BASE_MODEL" >&2
  exit 1
fi
if ! "$PYTHON_BIN" -m pip check; then
  echo "GenICL 环境依赖不完整，请先解决上述 pip check 错误。" >&2
  exit 1
fi
if ! "$PYTHON_BIN" -c 'import torch, transformers, datasets, accelerate, peft, trl, deepspeed; assert torch.cuda.is_available()'; then
  echo "GenICL 依赖或 CUDA 检查失败。" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
PREFERENCES_PATH="$OUTPUT_DIR/preferences.json"
METADATA_PATH="$OUTPUT_DIR/metadata.json"

echo "============================================================"
echo "GenICL 离线流水线：$MODEL_DISPLAY + $DATASET"
echo "physical_gpu=$GPU visible_devices=$GPU_COUNT"
echo "python=$PYTHON_BIN"
echo "output=$OUTPUT_DIR"
echo "============================================================"

if [[ "$FORCE_FEEDBACK" == "1" || ! -s "$PREFERENCES_PATH" ]]; then
  echo "[1/3] 生成公式（5）偏好数据"
  "$PYTHON_BIN" -u scripts/genicl_training/train_genicl.py \
    --dataset "$DATASET" \
    --base-model "$BASE_MODEL" \
    --output-dir "$OUTPUT_DIR" \
    --feedback-only \
    --e5-model "$E5_MODEL" \
    --e5-device cuda:0 \
    --e5-batch-size 128 \
    --feedback-device cuda:0 \
    --feedback-batch-size "$FEEDBACK_BATCH_SIZE" \
    --e5-pool-size 300 \
    --feedback-candidates 32 \
    --preferred-count 2 \
    --nonpreferred-count 2 \
    --n-prefix-tokens 10 \
    --max-input-length 1024 \
    --seed "$SEED" \
    2>&1 | tee "$LOG_DIR/01_generate_preferences.log"
else
  echo "[1/3] 跳过偏好生成：已存在 $PREFERENCES_PATH"
  echo "      如需重算，使用 FORCE_FEEDBACK=1。"
fi

echo "[2/3] 校验偏好数据"
"$PYTHON_BIN" - "$PREFERENCES_PATH" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
records = json.loads(path.read_text(encoding="utf-8"))
if len(records) < 2:
    raise SystemExit(f"偏好 query 数量不足：{len(records)}")
required = {
    "query", "gold", "preferred", "nonpreferred",
    "preferred_scores", "nonpreferred_scores",
}
for index, record in enumerate(records):
    missing = required.difference(record)
    if missing:
        raise SystemExit(f"第 {index} 条偏好数据缺少字段：{sorted(missing)}")
    if len(record["preferred"]) != 2 or len(record["nonpreferred"]) != 2:
        raise SystemExit(f"第 {index} 条不是 2 preferred + 2 nonpreferred")
print(f"偏好数据校验通过：{len(records)} 条 query")
PY

if [[ "$FORCE_TRAIN" == "1" || ! -s "$METADATA_PATH" ]]; then
  echo "[3/3] 严格按照 Ld -> La 顺序执行 FP16 + DeepSpeed ZeRO-2 KTO/LoRA 训练"
  MASTER_PORT="$($PYTHON_BIN - <<'PY'
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("", 0))
    print(sock.getsockname()[1])
PY
)"
  LAUNCH_ARGS=(
    -m accelerate.commands.launch
    --use_deepspeed
    --mixed_precision fp16
    --deepspeed_config_file "$DEEPSPEED_CONFIG"
    --num_processes "$GPU_COUNT"
    --main_process_port "$MASTER_PORT"
  )
  "$PYTHON_BIN" "${LAUNCH_ARGS[@]}" scripts/genicl_training/train_genicl.py \
    --dataset "$DATASET" \
    --base-model "$BASE_MODEL" \
    --output-dir "$OUTPUT_DIR" \
    --resume-preferences \
    --batch-size 32 \
    --learning-rate 5e-6 \
    --warmup-steps "$WARMUP_STEPS" \
    --max-steps "$MAX_STEPS" \
    --save-steps "$SAVE_STEPS" \
    --beta 0.1 \
    --n-prefix-tokens 10 \
    --max-input-length 1024 \
    --fp16 \
    --deepspeed-config "$DEEPSPEED_CONFIG" \
    --seed "$SEED" \
    2>&1 | tee "$LOG_DIR/02_train_kto_lora.log"
else
  echo "[3/3] 跳过训练：已存在最终 checkpoint $METADATA_PATH"
  echo "      如需重训，使用 FORCE_TRAIN=1。"
fi

for required_file in \
  adapter_config.json \
  adapter_model.safetensors \
  metadata.json \
  preferences.json \
  training_schedule.json; do
  if [[ ! -s "$OUTPUT_DIR/$required_file" ]]; then
    echo "最终产物缺失：$OUTPUT_DIR/$required_file" >&2
    exit 1
  fi
done

"$PYTHON_BIN" - "$OUTPUT_DIR/metadata.json" "$DATASET" <<'PY'
import json
import sys
from pathlib import Path

metadata = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected_dataset = sys.argv[2]
if metadata.get("algorithm") != "genicl-kto-lora-alternating-v1":
    raise SystemExit("checkpoint 算法标记不正确")
if metadata.get("dataset") != expected_dataset:
    raise SystemExit(
        f"checkpoint 数据集不是 {expected_dataset}：{metadata.get('dataset')}"
    )
if not metadata.get("alternating_two_stage"):
    raise SystemExit("checkpoint 未记录两阶段交替训练")
print("checkpoint 元数据校验通过")
PY

echo "============================================================"
echo "完成：$OUTPUT_DIR"
echo "偏好日志：$LOG_DIR/01_generate_preferences.log"
echo "训练日志：$LOG_DIR/02_train_kto_lora.log"
echo "本脚本不启动 vLLM，也不执行最终推理评测。"
echo "============================================================"
