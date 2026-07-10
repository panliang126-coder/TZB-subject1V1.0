#!/bin/bash
# ==============================================================================
# 天智杯 - Docker 推理启动脚本
# 平台调用: bash /workspace/docker-start.sh /input_path /output_path
# ==============================================================================

set -e

INPUT_DIR="${1:-/input_path}"
OUTPUT_DIR="${2:-/output_path}"

echo "============================================"
echo "  天智杯 - YOLO11-OBB Ascend 910B3 推理"
echo "  输入目录: ${INPUT_DIR}"
echo "  输出目录: ${OUTPUT_DIR}"
echo "  启动时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================"

exec python3 /workspace/run.py "${INPUT_DIR}" "${OUTPUT_DIR}"
