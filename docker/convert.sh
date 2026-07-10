#!/usr/bin/env bash
# ==============================================================================
# 天智杯 - ONNX → OM 一键转换脚本
# 目标芯片: Ascend 910B3
# ==============================================================================
#
# 用法:
#   bash convert.sh <model_name> [options]
#
# 例:
#   bash convert.sh yolo
#       → /workspace/yolo.onnx → /workspace/yolo.om (默认 1024x1024)
#
#   bash convert.sh yolo --shape "1,3,800,800"
#       → /workspace/yolo.onnx → /workspace/yolo.om (800x800)
#
#   bash convert.sh yolo --soc Ascend910B4
#       → 指定其他芯片型号
#
#   bash convert.sh yolo --dynamic --dims "1,3,640,640;1,3,800,800;1,3,1024,1024"
#       → 动态 shape 编译
#
# 环境变量覆盖:
#   SOC_VERSION=Ascend910B3 bash convert.sh yolo
#   INPUT_SHAPE="images:1,3,800,800" bash convert.sh yolo
# ==============================================================================

set -euo pipefail

# ------------------------------------------------------------------
# 颜色日志
# ------------------------------------------------------------------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info()  { echo -e "${GREEN}[INFO]${NC}  $(date '+%H:%M:%S') $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC}  $(date '+%H:%M:%S') $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $(date '+%H:%M:%S') $*"; }
log_step()  { echo -e "${BLUE}[STEP]${NC}  $(date '+%H:%M:%S') $*"; }

# ------------------------------------------------------------------
# 默认参数
# ------------------------------------------------------------------
MODEL_NAME=""
INPUT_WIDTH=1024
INPUT_HEIGHT=1024
INPUT_CHANNELS=3
BATCH_SIZE=1
SOC_VERSION="${SOC_VERSION:-Ascend910B3}"
FRAMEWORK=5                    # 5 = ONNX
PRECISION_MODE="allow_fp32_to_fp16"  # 混合精度（FP32→FP16，保持精度关键层）
DYNAMIC_MODE=false
DYNAMIC_DIMS=""
OUTPUT_TYPE="FP32"
LOG_LEVEL="info"

# ATC 路径检测
ATC_BIN="${ATC_BIN:-}"
if [ -z "$ATC_BIN" ]; then
    if command -v atc &>/dev/null; then
        ATC_BIN="atc"
    elif [ -x "${ASCEND_HOME_PATH}/compiler/bin/atc" ]; then
        ATC_BIN="${ASCEND_HOME_PATH}/compiler/bin/atc"
    elif [ -x "/usr/local/Ascend/ascend-toolkit/latest/compiler/bin/atc" ]; then
        ATC_BIN="/usr/local/Ascend/ascend-toolkit/latest/compiler/bin/atc"
    fi
fi

# ------------------------------------------------------------------
# 使用帮助
# ------------------------------------------------------------------
usage() {
    cat << EOF
用法: $0 <model_name> [options]

参数:
  model_name              模型名称 (不含扩展名). 例如: yolo
                          对应 /workspace/yolo.onnx → /workspace/yolo.om

选项:
  --shape WxH              输入尺寸 (默认 1024x1024)
                          例: --shape 800x800
  --batch N                Batch size (默认 1)
  --soc VERSION           芯片型号 (默认 Ascend910B3)
  --precision MODE        精度模式: force_fp16 | allow_fp32_to_fp16 | allow_mix_precision
  --dynamic               启用动态 shape 编译
  --dims DIMS             动态维度列表 (分号分隔)
                          例: --dims "1,3,640,640;1,3,800,800;1,3,1024,1024"
  --output-type TYPE      输出类型: FP32 | FP16 (默认 FP32)
  --log LEVEL             日志级别: debug | info | warning | error (默认 info)
  --dry-run               仅打印 ATC 命令，不执行
  --help                  显示此帮助

环境变量:
  SOC_VERSION             芯片型号 (覆盖 --soc)
  INPUT_SHAPE             ATC 格式输入 shape (覆盖 --shape)
                          例: INPUT_SHAPE="images:1,3,800,800"
  ATC_BIN                 atc 可执行文件路径

示例:
  $0 yolo                              # 默认 1024x1024
  $0 yolo --shape 800x800              # 800x800
  $0 best --shape 640x640 --soc Ascend910B4
  $0 model --dynamic --dims "1,3,640,640;1,3,800,800"
  $0 yolo --dry-run                    # 预览命令不执行
EOF
    exit 0
}

# ------------------------------------------------------------------
# 参数解析
# ------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h)
            usage
            ;;
        --shape)
            INPUT_WIDTH="${2%%x*}"
            INPUT_HEIGHT="${2##*x}"
            shift 2
            ;;
        --batch)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --soc)
            SOC_VERSION="$2"
            shift 2
            ;;
        --precision)
            PRECISION_MODE="$2"
            shift 2
            ;;
        --dynamic)
            DYNAMIC_MODE=true
            shift
            ;;
        --dims)
            DYNAMIC_DIMS="$2"
            shift 2
            ;;
        --output-type)
            OUTPUT_TYPE="$2"
            shift 2
            ;;
        --log)
            LOG_LEVEL="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        -*)
            log_error "未知选项: $1"
            usage
            ;;
        *)
            MODEL_NAME="$1"
            shift
            ;;
    esac
done

# ------------------------------------------------------------------
# 输入验证
# ------------------------------------------------------------------
if [ -z "$MODEL_NAME" ]; then
    log_error "必须指定模型名称"
    usage
fi

ONNX_FILE="/workspace/${MODEL_NAME}.onnx"
OM_FILE="/workspace/${MODEL_NAME}.om"

log_info "=========================================="
log_info "  天智杯 ONNX → OM 转换工具"
log_info "=========================================="
log_info "模型名称:   ${MODEL_NAME}"
log_info "ONNX 文件:  ${ONNX_FILE}"
log_info "OM 输出:    ${OM_FILE}"
log_info "芯片型号:   ${SOC_VERSION}"
log_info "输入 shape: ${BATCH_SIZE},${INPUT_CHANNELS},${INPUT_HEIGHT},${INPUT_WIDTH}"
log_info "精度模式:   ${PRECISION_MODE}"
log_info "动态编译:   ${DYNAMIC_MODE}"
log_info "=========================================="

# ------------------------------------------------------------------
# 1. 环境检查
# ------------------------------------------------------------------
log_step "Step 1/5: 环境检查"

# 检查 ATC
if [ -z "$ATC_BIN" ] || ! command -v "$ATC_BIN" &>/dev/null; then
    log_error "atc 命令未找到!"
    log_error "请确认:"
    log_error "  1. CANN Toolkit 已安装"
    log_error "  2. ASCEND_HOME_PATH 环境变量正确"
    log_error "  3. 已 source set_env.sh"
    log_error ""
    log_error "诊断命令:"
    log_error "  ls \${ASCEND_HOME_PATH}/compiler/bin/atc"
    log_error "  find /usr/local/Ascend -name atc -type f"
    exit 1
fi
log_info "ATC 路径: ${ATC_BIN}"
log_info "ATC 版本: $(${ATC_BIN} --version 2>&1 | head -1 || echo 'unknown')"

# 检查 ONNX 文件
if [ ! -f "$ONNX_FILE" ]; then
    log_error "ONNX 文件不存在: ${ONNX_FILE}"
    log_error "请将 model.onnx 挂载到容器内 /workspace/ 目录"
    log_error "例: docker run --rm -v \$(pwd):/workspace <image> ${MODEL_NAME}"
    exit 1
fi
log_info "ONNX 文件: $ONNX_FILE ($(du -h "$ONNX_FILE" | cut -f1))"

# 检查磁盘空间
AVAILABLE_SPACE=$(df -BG /workspace | awk 'NR==2 {print $4}' | sed 's/G//')
if [ "${AVAILABLE_SPACE}" -lt 5 ]; then
    log_warn "可用磁盘空间不足 5G (当前 ${AVAILABLE_SPACE}G)，OM 文件可能较大"
fi

# ------------------------------------------------------------------
# 2. SOC 版本确认
# ------------------------------------------------------------------
log_step "Step 2/5: 确认 SOC 版本支持"

# 列出可用 SOC 版本
SOC_LIST=$(${ATC_BIN} --help 2>&1 | grep -A 50 "soc_version" | grep -oP 'Ascend\d+[A-Za-z0-9]*' | sort -u 2>/dev/null || echo "")
if [ -n "$SOC_LIST" ]; then
    log_info "支持的 SOC 版本: $(echo "$SOC_LIST" | tr '\n' ' | ')"
    if echo "$SOC_LIST" | grep -q "$SOC_VERSION"; then
        log_info "SOC 版本 ${SOC_VERSION} ✓"
    else
        log_warn "SOC 版本 ${SOC_VERSION} 可能不在支持列表中，请确认"
    fi
else
    log_warn "无法获取支持 SOC 列表，跳过检查"
fi

# ------------------------------------------------------------------
# 3. 输入 Shape 格式构建
# ------------------------------------------------------------------
log_step "Step 3/5: 构建 ATC 参数"

if [ -n "${INPUT_SHAPE:-}" ]; then
    # 使用环境变量指定的完整 ATC shape 格式
    INPUT_SHAPE_ARG="${INPUT_SHAPE}"
else
    INPUT_SHAPE_ARG="images:${BATCH_SIZE},${INPUT_CHANNELS},${INPUT_HEIGHT},${INPUT_WIDTH}"
fi
log_info "Input Shape: ${INPUT_SHAPE_ARG}"

# ------------------------------------------------------------------
# 4. ATC 编译
# ------------------------------------------------------------------
log_step "Step 4/5: ATC 编译中..."

ATC_CMD=(
    "${ATC_BIN}"
    --model="${ONNX_FILE}"
    --framework=${FRAMEWORK}
    --output="${OM_FILE%.om}"    # ATC 自动加 .om 后缀
    --soc_version="${SOC_VERSION}"
    --input_shape="${INPUT_SHAPE_ARG}"
    --input_format=NCHW
    --precision_mode="${PRECISION_MODE}"
    --output_type="${OUTPUT_TYPE}"
    --log="${LOG_LEVEL}"
    # 昇腾 910B3 优化参数
    --op_select_implmode=high_performance
    --buffer_optimize=off_optimize
    # YOLO 模型专用: 禁用失败回退，方便排查算子不支持问题
    --check_report=/workspace/${MODEL_NAME}_report.json
)

# 动态 shape (可选)
if [ "$DYNAMIC_MODE" = true ]; then
    if [ -n "$DYNAMIC_DIMS" ]; then
        ATC_CMD+=(--dynamic_dims="${DYNAMIC_DIMS}")
    else
        # 默认动态范围
        ATC_CMD+=(--dynamic_dims="1,3,640,640;1,3,800,800;1,3,1024,1024")
    fi
    log_info "Dynamic Dims: ${DYNAMIC_DIMS:-"1,3,640,640;1,3,800,800;1,3,1024,1024"}"
fi

# 打印完整命令
echo ""
log_info "完整 ATC 命令:"
echo "----------------------------------------"
printf "  %s" "${ATC_CMD[@]}"
echo ""
echo "----------------------------------------"
echo ""

# Dry-run 模式
if [ "${DRY_RUN:-false}" = true ]; then
    log_info "Dry-run 模式，不执行编译。"
    exit 0
fi

# 执行编译
log_info "开始编译，预计耗时 2-10 分钟..."

START_TIME=$(date +%s)

if "${ATC_CMD[@]}"; then
    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    log_info "=========================================="
    log_info "编译成功! ✅"
    log_info "耗时: ${DURATION}s ($((DURATION/60)) 分钟)"
    log_info "=========================================="
else
    log_error "=========================================="
    log_error "编译失败! ❌"
    log_error "=========================================="
    log_error "常见失败原因:"
    log_error "  1. 算子不支持 → 查看 /workspace/${MODEL_NAME}_report.json"
    log_error "  2. shape 不匹配 → 检查 ONNX 输入 shape"
    log_error "  3. ONNX opset 版本 → 建议 opset 11-13"
    log_error "  4. 动态算子不支持 → 尝试固定 shape"
    exit 1
fi

# ------------------------------------------------------------------
# 5. 输出验证
# ------------------------------------------------------------------
log_step "Step 5/5: 输出验证"

if [ -f "${OM_FILE}" ]; then
    OM_SIZE=$(du -h "${OM_FILE}" | cut -f1)
    log_info "OM 文件已生成: ${OM_FILE} (${OM_SIZE})"
else
    log_error "OM 文件未生成，检查 ATC 日志"
    log_error "查找可能的输出文件:"
    find /workspace -name "*.om" -type f 2>/dev/null | head -10 || true
    exit 1
fi

# 检查 report
REPORT_FILE="/workspace/${MODEL_NAME}_report.json"
if [ -f "${REPORT_FILE}" ]; then
    log_info "编译报告: ${REPORT_FILE}"
    # 统计不支持的算子
    UNSUPPORTED=$(python3 -c "
import json
try:
    with open('${REPORT_FILE}') as f:
        data = json.load(f)
    unsupported = data.get('unsupported_ops', [])
    if unsupported:
        for op in unsupported:
            print(f'  - {op}')
        print(f'共 {len(unsupported)} 个不支持的算子')
    else:
        print('  无')
except: print('  (无法解析报告)')
" 2>/dev/null || echo "  (无法解析)")
    if [ -n "$UNSUPPORTED" ]; then
        log_warn "不支持的算子:"
        echo "$UNSUPPORTED"
    fi
fi

# 对比大小
echo ""
log_info "=========================================="
log_info "  文件对比"
log_info "=========================================="
log_info "ONNX:   $(du -h "${ONNX_FILE}" | cut -f1)"
log_info "OM:     $(du -h "${OM_FILE}" | cut -f1)"
log_info "=========================================="
log_info "转换完成! 输出: ${OM_FILE}"
log_info "=========================================="
