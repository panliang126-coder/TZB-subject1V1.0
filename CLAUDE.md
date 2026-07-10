# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 双模式说明

本项目有两种工作模式：
- **训练模式**: CUDA+A100 训练 YOLO11-OBB（原项目用途，不再使用）
- **部署模式**: ONNX→(OM)→Docker→ACR 推送，提交天智杯比赛（当前用途）

## 训练常用命令（保留资料）

```bash
# 训练
python train.py --enhanced --fold 0
python train.py --baseline --fold 0

# 断点续训
python train.py --enhanced --fold 0 --epochs 1000 --name enhanced_fold0_1000ep-10 --resume

# 手动 test 评估
python -c "from ultralytics import YOLO; m=YOLO('runs/xxx/weights/best.pt'); m.val(data='dataset_yolo/fold_0/data.yaml', split='test')"

# 监控
tail -f /tmp/train_final.log
```

## Docker 镜像命令（天智杯部署）

```bash
# ── 基础镜像 ──
docker load -i basic_images/pytorch_cann.tar.gz              # 加载官方 Ascend 基础镜像

# ── 构建 ──
docker build -f Dockerfile -t tzb-yolo11-obb:v1.3 .          # 构建推理镜像 (当前最新)

# ── 推送 ACR (北京) ──
echo "<密码>" | docker login --username=aliyun1200385867 --password-stdin crpi-rkluptv6moo84gs6.cn-beijing.personal.cr.aliyuncs.com
docker tag tzb-yolo11-obb:v1.3 crpi-rkluptv6moo84gs6.cn-beijing.personal.cr.aliyuncs.com/compete_4/compete:v1.3
docker push crpi-rkluptv6moo84gs6.cn-beijing.personal.cr.aliyuncs.com/compete_4/compete:v1.3

# ── 离线导出 ──
docker save tzb-yolo11-obb:v1.3 -o tzb-yolo11-obb-v1.3.tar    # 导出 tar (12GB)
pigz -f tzb-yolo11-obb-v1.3.tar                                # 压缩 → .tar.gz (3.9GB)
docker load -i tzb-yolo11-obb-v1.3.tar                         # 导入验证

# ── 本地测试 (CPU 模式) ──
python3 -c "
import sys; sys.path.insert(0, 'ultralytics_src')
from run import *
m = load_model('runs/exp6_ep75/weights/best.pt', 'cpu')
objs = predict_image(m, read_tif_rgb('/tmp/test_tzb/input/test_8593.tif')[0], 'cpu')
print(f'{len(objs)} detections')
"

# ── 本地测试 (需 NPU) ──
docker run --rm --device=/dev/davinci0 -v /path/to/images:/input_path -v /path/to/output:/output_path tzb-yolo11-obb:v1.3
```

## Docker 权限

panliang 用户在 docker 组，但需要新 shell 才生效。所有命令必须通过 `sg docker -c "<command>"` 代理执行：

```bash
sg docker -c "docker images | head -5"
sg docker -c "docker build -f Dockerfile -t tzb-yolo11-obb:v1.3 ."
```

## 模型资产

| 文件 | 说明 |
|------|------|
| `runs/exp6_ep75/weights/best.pt` (6.8MB) | 🏆 最佳 yolo11n 模型, test mAP50-95=0.4178 |
| `runs/exp6_ep75/weights/best.onnx` (12MB) | ONNX 导出 (opset=12, 800×800) |
| `/data/work1/.../YOLOv11/runs/enhanced_m_1500ep/weights/best_f1.pt` (122MB) | 🆕 yolo11m F1优化模型 (21.0M params) |
| `basic_images/pytorch_cann.tar.gz` (3.97GB) | Huawei Ascend PyTorch 基础镜像 (PyTorch 2.1.0 + CANN 8.0) |

## 天智杯关键信息

| 项目 | 值 |
|------|-----|
| 评测硬件 | Ascend 910B3, ARM64 |
| CANN 版本 | ≤ 8.1.RC1 |
| 推理入口 | `python3 run.py /input_path /output_path` |
| 输入 | `/input_path/*.tif` (4通道遥感图像, RGB+NIR) |
| 输出 | `/output_path/*.xml` (FAIR1M 原生格式, 与 GT 逐字段一致) |
| 镜像限制 | ≤ 30 GB (当前 ~24GB) |
| 资源限制 | 1×NPU, 8 核CPU, 16GB 内存, 4GB SHM |
| ACR 仓库 (北京) | `crpi-rkluptv6moo84gs6.cn-beijing.personal.cr.aliyuncs.com/compete_4/compete` |
| ACR 用户 | `aliyun1200385867` |
| ACR 密码 | `12345ssdlh` |
| 当前最新镜像 | `tzb-yolo11-obb:v1.3` (7/3/2026) |
| 实验镜像 | `tzb-yolo11-obb:enhanced-m-1500ep-f1-v1.0` (best_f1.pt, 21.0M) |
| GT 参考路径 | `/data/work1/00_data/TZB/subject1/gt/` (9445 个 XML) |
| Python 环境 | conda env3_14 (Python 3.14, PyTorch 2.11) |

## 新增文件说明

| 文件 | 用途 |
|------|------|
| `Dockerfile` | 天智杯推理镜像，基于 `zl:pytorch_cann`，包含 ultralytics + best.pt + run.py |
| `run.py` (447行) | 推理入口：读取 .tif → YOLO OBB NPU 推理 → 写 FAIR1M 原生格式 XML |
| `docker-start.sh` | Docker 启动脚本，平台调用入口 (`bash docker-start.sh /input_path /output_path`) |
| `.dockerignore` | 排除训练产物/数据集，仅保留 best.pt + run.py + ultralytics |
| `docker/` (7 个文件) | 备选方案：ONNX→OM 转换 + pyACL 推理（如需绕过 torch_npu） |

## 架构要点

### 训练架构（参考留存）
- `train.py` → `ultralytics.YOLO` → `task_map["obb"]` → `OBBTrainer/OBBValidator/OBBPredictor`
- DDP 通过 `generate_ddp_file()` 序列化 trainer 到临时 `.py`，再 `torch.distributed.run` 启动 8 个子进程
- `v8OBBLoss` 是 OBB Loss 入口（`utils/loss.py:986`），含 ProbIoU + BCE/Focal + DFL + Angle
- `RotatedTaskAlignedAssigner` 用点积测试判断锚点是否在旋转框内（`utils/tal.py:359`）

### 推理架构（当前用途）
- `run.py` 调用 `ultralytics.YOLO('best.pt')` → `model.predict(source, device='npu:0')`
- `ultralytics` 从 PyPI 安装（8.4.82），内部运行 torch_npu 后端 → Ascend CANN → NPU
- `read_tif_rgb()` 用 cv2 读取 4 通道 TIFF → 取前 3 通道 → **显式 RGB→BGR** (对齐训练预处理)
- ultralytics `preprocess()` 做 BGR→RGB 翻转 + LetterBox + /255
- 结果经 `ops.xywhr2xyxyxyxy()` 转为 4-point polygon → 5 点闭合 polygon → FAIR1M 原生 XML
- XML 格式与 `/data/work1/00_data/TZB/subject1/gt/` 完全一致: `<objects><object><points><point>x,y</point>`

## 重要注意事项

### 训练遗留
- **DDP 内禁止 model.val()** — 会死锁
- **cache=ram 禁止用于 DDP** — OOM
- **optimizer=auto 隐藏行为** — 强制覆盖 lr0/momentum/warmup_bias_lr
- **optimizer=MuSGD** — 要自定义 lr 必须用此

### 部署相关
- **基础镜像为 ARM64**，x86 构建会警告 `InvalidBaseImagePlatform`（正常，QEMU 模拟）
- **torch_npu 在构建时无法加载** — `libascend_hal.so` 需要 NPU 硬件，仅运行时有效
- **ACR 个人版域名不兼容** — `crpi-xxx.personal.cr.aliyuncs.com` 新格式，天智杯平台不认。平台要求 `registry.cn-beijing.aliyuncs.com` 旧格式，需企业版 ACR
- **线下提交** — `docker save` 导出 tar (12GB)，`pigz` 压缩为 .tar.gz (3.9GB)，平台支持离线文件上传
- **`repositories` 兼容文件** — 新版 Docker (29.x) `docker save` 只生成 `manifest.json`，旧版 Docker 还需要 `repositories` 文件。导出后检查 tar 内容，若缺失则手动创建并追加：`echo '{"repo":{"tag":"latest"}}' > repositories && tar rf xxx.tar repositories`
- **模型输出 15 通道** = 4 bbox + 1 obj + 10 class（DFL 已内化在模型中）
- **OBB 角度范围** `[-pi/4, 3pi/4)` 弧度
- **XML 必须与 GT 格式逐字段一致** — 见下方「精度为 0 的已知 Bug」

## 精度为 0 的已知 Bug（全部已在 v1.3 修复）

### Bug 1: XML 格式与 GT 完全不同（直接原因）
- GT 格式: `<objects><object><points><point>x,y</point>` + `<possibleresult><name>`
- 旧 run.py 输出: 裸 `<object>` + `<robndbox>` 自定义格式 → 评测脚本解析出 0 个框
- **修复**: `write_xml()` 完全对齐 GT 结构（`/data/work1/00_data/TZB/subject1/gt/`）

### Bug 2: 颜色通道红蓝颠倒
- 训练时: PIL→RGB→显式BGR→Format翻转为RGB → **模型看到 RGB**
- 旧推理: `cv2.IMREAD_UNCHANGED` 读原始RGB → preprocess 翻转为 BGR → **模型看到 BGR**
- **修复**: `read_tif_rgb()` 显式 RGB→BGR (`img[:, :, ::-1]`) 对齐训练预处理

### Bug 3: 空 XML 的 filename 错误
- 旧: `write_empty_xml(xml_path, f"{stem}.xml")` → filename 写成 `.xml`
- **修复**: `write_empty_xml(xml_path, img_name)`

### PT vs ONNX 一致性验证
- 已验证通过：余弦相似度 1.0，最大绝对误差 < 0.0002
- ONNX 输出 shape: [1, 15, 53125] (15=4 bbox + 1 obj + 10 class)

## 训练实验记录（仅供参考）

| 实验 | 策略 | test mAP50-95 |
|------|------|---------------|
| Exp2 | 高lr warm restart | 0.388 |
| Exp6 | Mosaic 重开续训 50ep | 0.415 |
| **Exp6+ ep75** | **最佳** | **0.4178** |

**关键发现**: yolo11n (2.7M params) 在 ep75 达到容量上限 ~0.418，再训过拟合。Mosaic 不要过早关闭（`close_mosaic` 至少保留到 30 epoch）。

## .dockerignore 关键排除规则

- `runs/` 排除所有训练产物，**但用 `!runs/exp6_ep75/weights/best.pt` 反向保留最佳模型**
- `basic_images/*.tar.gz` 排除基础镜像压缩包
- `dataset/`, `dataset_yolo/` 排除全部数据
