# 天智杯 - Ascend 910B3 模型转换 & 推理 Docker 工程

## 目录结构

```
docker/
├── Dockerfile.convert      # ① 转换镜像: ONNX → OM (ATC 编译器)
├── Dockerfile.runtime      # ② 推理镜像: OM 模型评测运行环境
├── convert.sh              # 一键转换脚本 (在转换镜像内使用)
├── infer.py                # pyACL 推理脚本 (在推理镜像内使用)
├── entrypoint.sh           # 推理镜像入口
├── README.md               # 本文件
└── YOLO_ONNX_ASCEND.md     # YOLO→Ascend 算子兼容 & 避坑指南
```

## 前置条件

| 项目 | 要求 |
|------|------|
| **架构** | ARM64 (Kunpeng 920), Ascend 910B3 需搭配 Kunpeng CPU |
| **Docker** | >= 24.0, 已安装 |
| **Ascend Docker Runtime** | 需要安装 Ascend Docker Plugin (昇腾容器插件) |
| **NPU 驱动** | > 24.1.RC1, 已加载 davinci 内核模块 |

### 安装 Ascend Docker Runtime

```bash
# 1. 安装 Ascend Docker Plugin (从 CANN 安装包获取)
# 参考: https://www.hiascend.com/document/detail/zh/mindx-dl/60rc1/dockerruntime/dockerruntimeug/dlruntime_ug_001.html

# 2. 配置 /etc/docker/daemon.json
{
  "experimental": true,
  "runtimes": {
    "ascend": {
      "path": "ascend-docker-runtime",
      "runtimeArgs": []
    }
  },
  "default-runtime": "ascend"
}

# 3. 重启 Docker
sudo systemctl restart docker
```

---

## ① 转换镜像: ONNX → OM

### 构建

```bash
# 在项目根目录执行
cd /data/work1/panliang/2026/00_TZB_game/YOLOv11_2om

# ARM64 原生构建 (推荐)
docker build -f docker/Dockerfile.convert -t tzb-convert:latest .

# x86 交叉构建 (QEMU 模拟, 很慢)
docker buildx build --platform linux/arm64 \
  -f docker/Dockerfile.convert -t tzb-convert:latest .
```

### 使用

```bash
# === 基本用法 ===
docker run --rm \
  -v $(pwd)/runs/exp6_ep75/weights:/workspace \
  tzb-convert:latest yolo

# 效果: /workspace/yolo.onnx → /workspace/yolo.om

# === 自定义参数 ===
# 指定分辨率 (模型原配 800x800)
docker run --rm \
  -v $(pwd)/runs/exp6_ep75/weights:/workspace \
  tzb-convert:latest yolo --shape 800x800

# 动态 shape
docker run --rm \
  -v $(pwd)/runs/exp6_ep75/weights:/workspace \
  tzb-convert:latest yolo --dynamic --dims "1,3,640,640;1,3,800,800;1,3,1024,1024"

# 全 FP16 精度
docker run --rm \
  -v $(pwd)/runs/exp6_ep75/weights:/workspace \
  tzb-convert:latest yolo --precision force_fp16

# 预览命令不执行
docker run --rm \
  -v $(pwd)/runs/exp6_ep75/weights:/workspace \
  tzb-convert:latest yolo --dry-run

# === 交互式调试 ===
docker run --rm -it \
  -v $(pwd)/runs/exp6_ep75/weights:/workspace \
  --entrypoint bash \
  tzb-convert:latest
```

### 直接运行 convert.sh

```bash
# 把 ONNX 文件放在 /workspace 下
bash convert.sh model_name

# 完整参数
bash convert.sh model_name --shape 800x800 --soc Ascend910B3 --precision allow_fp32_to_fp16
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `model_name` | (必填) | 模型名，对应 `/workspace/{name}.onnx` |
| `--shape WxH` | `1024x1024` | 输入尺寸 |
| `--soc VERSION` | `Ascend910B3` | 芯片型号 |
| `--precision MODE` | `allow_fp32_to_fp16` | 精度模式 |
| `--dynamic` | false | 启用动态 shape |
| `--dims DIMS` | - | 动态维度列表 |
| `--output-type TYPE` | `FP32` | 输出数据类型 |
| `--dry-run` | - | 只打印命令不执行 |

### 输出

```
/workspace/yolo.onnx         ← 输入 (你挂载的)
/workspace/yolo.om           ← 输出 (~25-40 MB)
/workspace/yolo_report.json  ← ATC 编译报告 (算子兼容性)
```

---

## ② 推理镜像: 评测运行环境

### 构建

```bash
cd /data/work1/panliang/2026/00_TZB_game/YOLOv11_2om

# 不含模型 (推荐，通过挂载传入 OM)
docker build -f docker/Dockerfile.runtime -t tzb-runtime:latest .

# 含模型 (把 OM 打进去，用于比赛提交)
cp runs/exp6_ep75/weights/best.om docker/model.om 2>/dev/null
# 然后取消 Dockerfile.runtime 末尾的 COPY 注释，再 build
```

### 使用

```bash
# === 本地测试 ===
docker run --rm \
  --device=/dev/davinci0 \
  --device=/dev/davinci_manager \
  --device=/dev/hisi_hdc \
  -v $(pwd)/runs/exp6_ep75/weights/best.om:/workspace/model.om \
  -v /path/to/test_images:/data/images \
  -v $(pwd)/test_output:/data/output \
  tzb-runtime:latest

# === 环境变量配置 ===
docker run --rm \
  --device=/dev/davinci0 \
  -v $(pwd)/runs/exp6_ep75/weights/best.om:/workspace/model.om \
  -v /path/to/test_images:/data/images \
  -v $(pwd)/test_output:/data/output \
  -e INPUT_SIZE="1024 1024" \
  -e CONF_THRESHOLD=0.1 \
  -e IOU_THRESHOLD=0.45 \
  -e DEBUG=1 \
  tzb-runtime:latest

# === 交互式调试 ===
docker run --rm -it \
  --device=/dev/davinci0 \
  -v $(pwd)/runs/exp6_ep75/weights/best.om:/workspace/model.om \
  -v /path/to/test_images:/data/images \
  --entrypoint bash \
  tzb-runtime:latest
```

### 输出格式

```json
{
  "image_name": {
    "image": "test_001.jpg",
    "objects": [
      {
        "bbox": [x, y, w, h],
        "angle": 0.0,
        "confidence": 0.92,
        "class_id": 5,
        "class_name": "Small Car"
      }
    ]
  }
}
```

---

## 完整工作流

```
┌─────────────────────────────────────────────────────────────┐
│  Step 1: 训练 → best.pt (PyTorch)                           │
│  Step 2: best.pt → best.onnx (ultralytics export)          │
│  Step 3: best.onnx → best.om (ATC, 转换镜像)               │
│  Step 4: best.om + runtime镜像 → 评测/提交                  │
└─────────────────────────────────────────────────────────────┘
```

### 操作命令

```bash
# Step 1: 已有 best.pt (训练产出)

# Step 2: ONNX 导出 (在当前项目执行)
python -c "
from ultralytics import YOLO
m = YOLO('runs/exp6_ep75/weights/best.pt')
m.export(format='onnx', imgsz=800, opset=12, simplify=True)
"

# Step 3: OM 转换
docker run --rm \
  -v $(pwd)/runs/exp6_ep75/weights:/workspace \
  tzb-convert:latest best --shape 800x800

# Step 4: 构建运行时镜像并测试
cp runs/exp6_ep75/weights/best.om docker/model.om
# 取消 Dockerfile.runtime 中 COPY 那行的注释
docker build -f docker/Dockerfile.runtime -t tzb-runtime:latest .
```

---

## 常见错误排查

### 1. `atc: command not found`

```bash
# 原因: CANN Toolkit 未安装或环境变量未设置
# 解决:
# 1) 进入容器交互式检查
docker run --rm -it --entrypoint bash tzb-convert:latest
# 2) 手动 source set_env.sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 3) 验证
which atc
```

### 2. `unsupported op: SiLU`

```
# 原因: YOLO 中的 SiLU = x * sigmoid(x), ONNX 已分解为 Mul + Sigmoid
# Ascend 支持 Mul + Sigmoid, 不存在此问题
# 若报告显示不支持, 检查 ONNX opset 版本 (推荐 opset 11-13)
```

### 3. `input shape mismatch`

```
# 原因: ONNX 模型的实际输入 shape 与 ATC 指定不一致
# 解决:
python -c "
import onnx
m = onnx.load('model.onnx')
for inp in m.graph.input:
    print(inp.name, [d.dim_value for d in inp.type.tensor_type.shape.dim])
"
# 根据实际 shape 调整 --shape 参数
```

### 4. `device=0 is not available`

```
# 原因: NPU 设备未挂载到容器
# 解决:
ls /dev/davinci*
# 确保: docker run 时加了 --device=/dev/davinci0
```

### 5. `acl.mdl.load_from_file failed`

```
# 原因: OM 模型与当前 CANN 版本不匹配
# 解决: 确保 ATC 编译和推理使用相同 CANN 版本 (8.1.RC1)
```

### 6. `pickle data was truncated` (DDP 残留)

```
# 与 OM 无关，训练时 DDP 僵尸进程问题
ps aux | grep -E "multiprocessing|forkserver" | grep $(whoami) | awk '{print $2}' | xargs kill -9
```

---

## 镜像大小对比 (预估)

| 镜像 | 大小 | 包含 |
|------|------|------|
| `tzb-convert` | ~8-12 GB | CANN Toolkit 完整版 + ATC + 编译器 |
| `tzb-runtime` | ~3-5 GB | ACL Runtime + Python3 + OpenCV |

---

## 快速参考卡片

```bash
# ─── 转换 ───
docker build -f docker/Dockerfile.convert -t tzb-convert:latest .
docker run --rm -v $(pwd)/runs/exp6_ep75/weights:/workspace tzb-convert:latest best --shape 800x800

# ─── 推理 ───
docker build -f docker/Dockerfile.runtime -t tzb-runtime:latest .
docker run --rm --device=/dev/davinci0 \
  -v $(pwd)/best.om:/workspace/model.om \
  -v /path/to/images:/data/images \
  -v $(pwd)/output:/data/output \
  tzb-runtime:latest
```
