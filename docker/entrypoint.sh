#!/usr/bin/env bash
# ==============================================================================
# 天智杯 - Runtime 镜像入口脚本
# ==============================================================================
#
# 用法:
#   entrypoint.sh [--model model.om] [--input /data/images] [--output /data/output]
#
# 功能:
#   1. 验证环境变量和 NPU 设备
#   2. 检查模型文件
#   3. 执行推理
#   4. 将结果写入 /data/output
#
# 环境变量:
#   MODEL_PATH       OM 模型路径 (默认 /workspace/model.om)
#   INPUT_DIR        输入图像目录 (默认 /data/images)
#   OUTPUT_DIR       输出目录 (默认 /data/output)
#   INPUT_SIZE       模型输入尺寸 (默认 800x800)
#   CONF_THRESHOLD   置信度阈值 (默认 0.25)
#   IOU_THRESHOLD    NMS IoU 阈值 (默认 0.45)
#   DEVICE_ID        NPU 设备 ID (默认 0)
#   DEBUG            调试模式 (设置任意值启用)
# ==============================================================================

set -euo pipefail

# ------------------------------------------------------------------
# 环境变量默认值
# ------------------------------------------------------------------
MODEL_PATH="${MODEL_PATH:-/workspace/model.om}"
INPUT_DIR="${INPUT_DIR:-/data/images}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/output}"
INPUT_SIZE="${INPUT_SIZE:-800 800}"
CONF_THRESHOLD="${CONF_THRESHOLD:-0.25}"
IOU_THRESHOLD="${IOU_THRESHOLD:-0.45}"
DEVICE_ID="${DEVICE_ID:-0}"
DEBUG="${DEBUG:-}"

# ------------------------------------------------------------------
# 命令行参数覆盖
# ------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL_PATH="$2"; shift 2 ;;
        --input) INPUT_DIR="$2"; shift 2 ;;
        --output) OUTPUT_DIR="$2"; shift 2 ;;
        --conf) CONF_THRESHOLD="$2"; shift 2 ;;
        --iou) IOU_THRESHOLD="$2"; shift 2 ;;
        --device) DEVICE_ID="$2"; shift 2 ;;
        --debug) DEBUG=1; shift ;;
        *) echo "未知参数: $1"; shift ;;
    esac
done

# ------------------------------------------------------------------
# 环境诊断
# ------------------------------------------------------------------
echo "========================================"
echo "  天智杯 - Runtime 推理环境"
echo "========================================"
echo "模型:     ${MODEL_PATH}"
echo "输入:     ${INPUT_DIR}"
echo "输出:     ${OUTPUT_DIR}"
echo "分辨率:   ${INPUT_SIZE}"
echo "Conf:     ${CONF_THRESHOLD}"
echo "IoU:      ${IOU_THRESHOLD}"
echo "设备:     NPU ${DEVICE_ID}"
echo "========================================"

# 检查 NPU 设备
if [ "${DEBUG}" != "" ]; then
    echo "[DEBUG] NPU 诊断:"
    if command -v npu-smi &>/dev/null; then
        npu-smi info 2>&1 | head -20 || echo "  npu-smi 执行失败"
    else
        echo "  npu-smi 不可用 (可能正常，ACL 初始化时会检测)"
    fi
    echo "[DEBUG] ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-未设置}"
    echo "[DEBUG] LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
    ls /dev/davinci* 2>/dev/null || echo "  /dev/davinci* 不存在 (若未挂载 --device 则正常)"
fi

# 检查模型
if [ ! -f "${MODEL_PATH}" ]; then
    echo "[ERROR] OM 模型不存在: ${MODEL_PATH}"
    echo "  请将 OM 模型文件挂载到 /workspace/model.om"
    echo "  例: docker run --rm --device=/dev/davinci0 -v /path/to/model.om:/workspace/model.om <image>"
    exit 1
fi
echo "模型文件: ${MODEL_PATH} ($(du -h "${MODEL_PATH}" | cut -f1))"

# 检查输入
if [ ! -d "${INPUT_DIR}" ]; then
    echo "[WARN] 输入目录不存在: ${INPUT_DIR}"
    mkdir -p "${INPUT_DIR}"
fi

IMAGE_COUNT=$(find "${INPUT_DIR}" -maxdepth 1 -type f \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" -o -name "*.bmp" \) 2>/dev/null | wc -l)
echo "输入图像: ${IMAGE_COUNT} 张"

# 创建输出目录
mkdir -p "${OUTPUT_DIR}"

# ------------------------------------------------------------------
# 执行推理
# ------------------------------------------------------------------
echo ""
echo "开始推理..."
echo "----------------------------------------"

python3 /workspace/infer.py \
    --model "${MODEL_PATH}" \
    --input "${INPUT_DIR}" \
    --output "${OUTPUT_DIR}" \
    --input-size ${INPUT_SIZE} \
    --conf "${CONF_THRESHOLD}" \
    --iou "${IOU_THRESHOLD}" \
    --device "${DEVICE_ID}" \
    --format json

echo ""
echo "========================================"
echo "  推理完成!"
echo "  结果: ${OUTPUT_DIR}/predictions.json"
echo "========================================"
