# CLAUDE.system—docker.md

> 天智杯 YOLO11-OBB Ascend 910B3 比赛部署系统 — 完整知识库
>
> 阅读本文档即可快速理解：推理架构、Docker 运行时、Ascend NPU 推理、XML 输出规范、官方评测流程。

---

# 一、整体系统架构

## 1.1 部署流程总览

```mermaid
flowchart TD
    A[YOLO11-OBB 训练<br/>CUDA + A100] --> B[best.pt<br/>PyTorch 模型]
    B --> C{推理路径选择}
    C -->|主方案| D[PyTorch + torch_npu<br/>直接加载 .pt]
    C -->|备选方案| E[ONNX 导出<br/>opset=12]
    E --> F[ATC 转换<br/>ONNX → OM]
    F --> G[OM 模型<br/>Ascend 原生格式]
    G --> H[pyACL Runtime<br/>Ascend ACL API]
    D --> I[ultralytics predict<br/>后端: torch_npu → CANN]
    H --> J[后处理<br/>Decode + NMS + OBB]
    I --> J
    J --> K[XML 生成<br/>FAIR1M 原生格式]
    K --> L[/output_path/*.xml]
```

## 1.2 主方案 vs 备选方案

| 维度 | 主方案 (torch_npu) | 备选方案 (OM + pyACL) |
|------|-------------------|----------------------|
| 复杂度 | 低 — ultralytics 直接支持 | 高 — 需 ONNX→OM 转换 + 手写 ACL 推理 |
| 可靠性 | 高 — 华为官方 PyTorch 适配 | 中 — ATC 编译有算子兼容风险 |
| 精度 | 零损失 — FP32 推理 | FP16 有微小损失 |
| 文件 | `run.py` (447行) | `docker/infer.py` (500+行) |
| 状态 | ✅ 已部署 (v1.3 通过平台验证) | 📦 备选方案 (未实际提交) |

## 1.3 各步骤详解

| 步骤 | 输入 | 输出 | 作用 | 依赖组件 |
|------|------|------|------|----------|
| YOLO11 训练 | 遥感 TIFF + JSON 标注 | best.pt | 产出 PyTorch 权重 | CUDA, A100, ultralytics |
| ONNX 导出 | best.pt | best.onnx (12MB) | 跨框架模型交换格式 | ultralytics.export, onnx |
| ATC 转换 | best.onnx | best.om (~25-40MB) | 编译为 Ascend 原生格式 | CANN Toolkit, ATC 编译器 |
| Docker 构建 | best.pt + run.py + Dockerfile | Docker 镜像 (24GB) | 封装完整运行环境 | Docker, ARM64 基础镜像 |
| Docker 导出 | 镜像 tar (12GB) | tar.gz (3.9GB) | 离线提交文件 | pigz, tar |
| 平台评测 | tar.gz → Docker load → NPU 推理 | XML 结果 + 精度分数 | 天智杯自动评分 | Ascend 910B3, K8s |

---

# 二、项目目录结构

```
YOLOv11_2om/
├── Dockerfile                  # 🚀 推理镜像构建文件 (主方案)
├── run.py                      # 🚀 推理入口 (447行, 支持 NPU/CPU)
├── docker-start.sh             # 🚀 Docker 启动 Shell 包装脚本
├── .dockerignore               # Docker 构建排除规则
│
├── train.py                    # 训练入口 (部署模式不再使用)
├── train_pretrain.py           # 预训练脚本
├── train_pretrain_enhanced.py  # 增强预训练脚本
│
├── run.sh                      # 训练/评估/推理 统一命令入口
├── convert_to_yolo.py          # JSON→YOLO OBB 数据格式转换
├── run_mosaic_experiments.sh   # Mosaic 实验批量运行脚本
│
├── configs/                    # 训练实验 YAML 配置
│   ├── baseline.yaml
│   ├── enhanced.yaml
│   ├── exp1_focal_wiou.yaml
│   ├── exp2_high_lr.yaml
│   └── ...
│
├── docker/                     # 📦 备选方案: ONNX→OM + pyACL
│   ├── Dockerfile.convert      #   转换镜像 (ATC 编译器)
│   ├── Dockerfile.runtime      #   推理镜像 (pyACL Runtime)
│   ├── convert.sh              #   一键转换脚本
│   ├── infer.py                #   pyACL 推理脚本
│   ├── entrypoint.sh           #   推理镜像入口
│   ├── README.md               #   备选方案说明
│   └── YOLO_ONNX_ASCEND.md     #   算子兼容 & 避坑指南
│
├── ultralytics_src/            # ultralytics 8.4.80 本地源码 (仅参考)
├── basic_images/               # 官方基础镜像
│   ├── pytorch_cann.tar.gz     #   Ascend PyTorch 基础镜像 (3.97GB)
│   └── Dockerfile_mindspore_cann
│
├── runs/                       # 训练产物
│   ├── exp6_ep75/weights/      # 🏆 best.pt (2.7M, mAP=0.4178)
│   └── ...
│
├── dataset/                    # 原始 JSON 标注 (符号链接)
├── dataset_yolo/               # YOLO OBB 格式数据
├── docs/                       # 实验笔记
├── tools/                      # 辅助工具 (benchmark, 结果汇总)
│
├── CLAUDE.md                   # 项目操作指南
├── CLAUDE.system—docker.md     # 📖 本文档 — 部署系统知识库
└── TODO_上传镜像准备.md         # 官方比赛要求原文
```

## 2.1 核心部署文件

| 文件 | 行数 | 职责 |
|------|------|------|
| `Dockerfile` | 95 | 定义推理镜像：基础镜像、系统依赖、Python 依赖、ultralytics、模型、入口 |
| `run.py` | 447 | 推理主程序：NPU 初始化、图像读取、YOLO OBB 推理、FAIR1M XML 输出 |
| `docker-start.sh` | 19 | Shell 包装脚本，打印启动信息后 exec 到 run.py |
| `.dockerignore` | 41 | 控制 Docker 构建上下文，排除训练产物和数据集 |

---

# 三、Docker Runtime 架构

## 3.1 Dockerfile 逐层分析

```dockerfile
FROM zl:pytorch_cann                                    # Layer 0: 官方基础镜像
USER root                                               # Layer 0: root 用户
ENV DEBIAN_FRONTEND=noninteractive ...                  # Layer 0: 环境变量
ENV ASCEND_TOOLKIT_HOME=/usr/local/Ascend/...           # Layer 0: Ascend 路径
RUN apt-get install ... libtiff5 libgl1 ...             # Layer 1: 系统依赖
RUN pip3 install numpy opencv-python-headless ...       # Layer 2: Python 依赖
RUN pip3 install ultralytics                            # Layer 3: 推理框架
COPY runs/exp6_ep75/weights/best.pt /workspace/best.pt  # Layer 4: 模型 (6.8MB)
COPY run.py /workspace/run.py                           # Layer 5: 推理脚本
WORKDIR /workspace                                       # Layer 5: 工作目录
CMD ["python3", "run.py", "/input_path", "/output_path"]# Layer 5: 启动命令
```

## 3.2 官方基础镜像

- **来源**: 华为 Ascend 官方 — `ascend-pytorch:24.0.0-A2-2.1.0-ubuntu20.04`
- **本地名称**: `zl:pytorch_cann`（通过 `docker load -i basic_images/pytorch_cann.tar.gz` 导入）
- **架构**: ARM64 (aarch64)，适配 Kunpeng 920 CPU
- **内容**: Ubuntu 20.04 + PyTorch 2.1.0 + CANN 8.0.0 + torch_npu + Python 3.9
- **为什么必须使用**: 天智杯评测平台是 Ascend 910B3 + ARM64，官方镜像预装了 CANN 驱动适配层和 torch_npu，自行安装极易出现版本不兼容

## 3.3 Docker 内部目录结构

```
/workspace/
├── best.pt          # YOLO11-OBB 模型权重 (6.8MB / 122MB)
├── run.py           # 推理入口脚本 (447行)
└── docker-start.sh  # (可选) Shell 启动包装

/usr/local/Ascend/ascend-toolkit/latest/
├── lib64/           # CANN 运行时库 (libascend_hal.so 等)
├── opp/             # Ascend 算子包
├── python/site-packages/  # PyTorch + torch_npu + CANN Python 绑定
└── compiler/        # ATC 编译器 (仅转换时需要)

容器的外部挂载点:
/input_path/   → 平台挂载测试图像 (只读)
/output_path/  → 平台收集预测结果 (读写)
/dev/davinci0  → NPU 设备 (需 --device 挂载)
```

## 3.4 环境变量详解

| 环境变量 | 值 | 作用 |
|----------|-----|------|
| `ASCEND_TOOLKIT_HOME` | `/usr/local/Ascend/ascend-toolkit/latest` | CANN 安装根目录 |
| `LD_LIBRARY_PATH` | `.../lib64:.../opskernel:...` | 动态库搜索路径，覆盖 CANN 所有子模块 |
| `PYTHONPATH` | `.../python/site-packages:.../tbe` | Python 可找到 torch_npu 和 TBE 算子 |
| `PATH` | `.../bin:.../compiler/bin` | 命令行工具 (atc 等) |
| `ASCEND_AICPU_PATH` | `$ASCEND_TOOLKIT_HOME` | AICPU 算子路径 |
| `ASCEND_OPP_PATH` | `$ASCEND_TOOLKIT_HOME/opp` | 算子包路径 |
| `PYTHONUNBUFFERED` | `1` | Python 输出不缓冲，实时查看日志 |
| `PYTHONIOENCODING` | `UTF-8` | 确保中文 XML 不乱码 |
| `GIT_PYTHON_REFRESH` | `quiet` | 抑制 ultralytics 的 git 状态检查 |

## 3.5 构建上下文控制 (.dockerignore)

- `runs/*` 排除所有训练产物，**但 `!runs/exp6_ep75/weights/best.pt` 反向保留最佳模型**
- `dataset/`, `dataset_yolo/` 排除全部训练数据
- `basic_images/*.tar.gz` 排除 4GB 基础镜像压缩包
- `*.log`, `__pycache__/`, `.git/` 排除开发杂物
- **最终进入 Docker 的文件**：best.pt + run.py + Dockerfile 中的 RUN 指令产物

---

# 四、Ascend 推理架构

## 4.1 推理流程

```mermaid
sequenceDiagram
    participant P as Platform (K8s)
    participant R as run.py
    participant T as torch_npu
    participant C as CANN Runtime
    participant N as Ascend 910B3 NPU

    P->>R: python3 run.py /input_path /output_path
    R->>R: init_npu() — 检测 torch.npu.is_available()
    R->>R: load_model() — YOLO('/workspace/best.pt')
    R->>R: 遍历 /input_path/*.tif

    loop 每张图像
        R->>R: read_tif_bgr() — cv2 读取 4 通道 TIFF
        Note over R: RGB+NIR → 前3通道 → RGB→BGR 翻转
        R->>R: resize_if_needed() — 超大图等比缩小

        R->>T: model.predict(img_bgr, device='npu:0')
        T->>T: preprocess() — LetterBox + BGR→RGB + /255
        T->>C: 模型前向推理
        C->>N: Ascend 910B3 执行
        N-->>C: 输出 Tensor [1,15,53125]
        C-->>T: Postprocess — Decode + NMS(ProbIoU)
        T-->>R: Results 对象 (OBB)

        R->>R: xywhr → 4-point polygon → 5点闭合
        R->>R: write_xml() — FAIR1M 原生 XML
        R-->>P: /output_path/N.xml
    end

    R-->>P: sys.exit(0)
```

## 4.2 逐模块分析

### 4.2.1 NPU 初始化 (`init_npu()`)

```python
try: import torch_npu
if torch.npu.is_available():
    return "npu:0"   # NPU 可用
else:
    return "cpu"      # 降级 CPU
```

- 失败不中断，自动降级 CPU
- 构建时 (x86 无 NPU) 降级 CPU，运行时 (ARM64+NPU) 正常使用

### 4.2.2 模型加载 (`load_model()`)

```python
model = YOLO('/workspace/best.pt')   # ultralytics 自动识别 OBB 任务
model.to(device)                      # 移动到 npu:0 或 cpu
model.predict(dummy)                  # 预热 — 首次推理编译 CANN 图
```

- YOLO 构造函数自动从 .pt 文件恢复完整模型图
- `model.to('npu:0')` 通过 torch_npu 将参数和 buffer 拷贝到 NPU 显存
- 预热阶段触发 CANN 图编译，避免首张图超时

### 4.2.3 图像读取 (`read_tif_bgr()`)

```
cv2.IMREAD_UNCHANGED → 原始通道 (RGB+NIR)
    → 取前3通道 (RGB)
    → img[:,:,::-1] (RGB→BGR)
    → 返回 BGR 图像
```

**关键**: 必须返回 BGR，因为 ultralytics 的 `preprocess()` 会做 `im[..., ::-1]` (BGR→RGB) 翻转。这与训练时的预处理路径完全一致。

### 4.2.4 推理 (`predict_image()`)

```python
results = model.predict(
    source=img_bgr,
    imgsz=800,          # 推理尺寸
    device=device,       # npu:0 或 cpu
    conf=0.25,           # 置信度阈值
    iou=0.45,            # NMS IoU 阈值 (ProbIoU)
    augment=False,       # 不做 TTA
)
result = results[0]
xywhr = result.obb.xywhr   # [N,5] cx,cy,w,h,angle(rad)
polys = xywhr2xyxyxyxy()   # [N,4,2] 四个角点
```

- ultralytics 内部通过 torch_npu 后端调用 CANN Runtime → Ascend NPU
- NMS 使用 ProbIoU (基于高斯分布的旋转框 IoU)
- 模型输出 15 通道 = 4 bbox + 1 obj + 10 class (DFL 已内化)

### 4.2.5 XML 输出 (`write_xml()`)

输出的 XML 与 GT 格式逐字段一致：
```xml
<annotation>
  <source><filename>N.tif</filename><origin>Optical</origin></source>
  <research><version>1.0</version><author>YOLO11-OBB</author>...</research>
  <size><width>W</width><height>H</height><depth>4</depth></size>
  <objects>
    <object>
      <coordinate>pixel</coordinate>
      <type>rectangle</type>
      <description>None</description>
      <possibleresult><name>Small Car</name></possibleresult>
      <points>
        <point>x1,y1</point> ... <point>x5,y5</point>  <!-- 5点闭合 -->
      </points>
    </object>
  </objects>
</annotation>
```

---

# 五、输入输出规范

## 5.1 官方调用方式

```bash
python3 run.py /input_path /output_path
```

## 5.2 输入规范

| 项目 | 规范 |
|------|------|
| 路径 | `/input_path` (平台自动挂载, 只读) |
| 格式 | `*.tif`, `*.tiff`, `*.TIF`, `*.TIFF` |
| 图像类型 | 4 通道遥感图像 (RGB + NIR) |
| 辅助格式 | `*.png`, `*.jpg`, `*.jpeg`, `*.bmp` (也支持) |

## 5.3 输出规范

| 项目 | 规范 |
|------|------|
| 路径 | `/output_path` (平台收集结果, 读写) |
| 格式 | FAIR1M 原生 XML |
| 命名 | `{图像文件名stem}.xml` (如 `5848.tif` → `5848.xml`) |
| 编码 | UTF-8, 带 XML 声明 |
| 空图处理 | 输出空 `<objects />` 的 XML (不报错) |

## 5.4 程序入口要求

| 要求 | 实现 |
|------|------|
| 入口文件 | `/workspace/run.py` |
| 参数 | `sys.argv[1]` = 输入目录, `sys.argv[2]` = 输出目录 |
| 退出码 | 始终返回 0 (平台按 exit code 判定成败) |
| 错误处理 | 单张图失败生成空 XML，不中断整体流程 |

---

# 六、数据流

```mermaid
flowchart LR
    A[4ch TIFF<br/>RGB+NIR<br/>uint8 HxWx4] -->|cv2.IMREAD_UNCHANGED| B[3ch RGB<br/>uint8 HxWx3]
    B -->|img[:,:,::-1]| C[3ch BGR<br/>uint8 HxWx3]
    C -->|LetterBox| D[3ch BGR<br/>uint8 800x800]
    D -->|BGR→RGB transpose /255| E[Tensor<br/>float32 1x3x800x800]
    E -->|torch_npu → CANN| F[NPU 推理]
    F -->|output| G[Tensor<br/>float32 1x15x53125]
    G -->|Decode + ProbIoU NMS| H[OBB Results<br/>xywhr: Nx5]
    H -->|xywhr2xyxyxyxy| I[4-point Polygon<br/>Nx4x2]
    I -->|首点闭合| J[5-point Polygon<br/>闭合]
    J -->|ElementTree| K[FAIR1M XML<br/>UTF-8]
```

| 阶段 | 输入格式 | 输出格式 | 关键操作 |
|------|----------|----------|----------|
| 图像读取 | TIFF 文件 (4ch) | numpy (H,W,3) BGR | 取前3通道 + RGB→BGR |
| 预处理 | numpy (H,W,3) BGR | Tensor (1,3,800,800) float32 | LetterBox + BGR→RGB + /255 |
| NPU 推理 | Tensor (1,3,800,800) | Tensor (1,15,53125) | torch_npu → CANN → Ascend |
| 后处理 | Tensor (1,15,53125) | OBB list [N] | Decode bbox + ProbIoU NMS |
| OBB→Polygon | xywhr (N,5) | corners (N,4,2) | xywhr2xyxyxyxy |
| XML 生成 | Polygon (N,4,2) | XML 文件 | 5点闭合 + FAIR1M 格式 |

---

# 七、模型管理

## 7.1 当前模型

| 项目 | yolo11n-obb-p2 | yolo11m-obb (实验) |
|------|---------------|-------------------|
| 文件 | `runs/exp6_ep75/weights/best.pt` | YOLOv11 项目 best_f1.pt |
| 大小 | 6.8 MB | 122 MB |
| 参数量 | 2.7M | 21.0M |
| mAP50-95 (test) | 0.4178 | - |
| Docker 路径 | `/workspace/best.pt` | `/workspace/best.pt` |

## 7.2 加载方式

```python
from ultralytics import YOLO
model = YOLO('/workspace/best.pt')   # 自动恢复完整模型图
model.to('npu:0')                      # 移动到 NPU
```

- 模型通过 ultralytics 框架加载，支持 .pt (PyTorch) 和 .onnx 格式
- 不支持直接加载 .om 格式（那是备选方案 pyACL 的职责）
- 镜像构建时通过 `COPY` 指令固化到 `/workspace/best.pt`

## 7.3 生命周期

```
Docker Build → COPY best.pt → 镜像固化
    → Docker Run → YOLO('best.pt') → model.to(device) → 推理循环
    → 容器销毁 → 模型释放
```

---

# 八、当前部署流程

## 8.1 实际流程（离线 Docker 提交）

```mermaid
flowchart TD
    A[训练产出 best.pt] --> B[Docker Build<br/>基于 zl:pytorch_cann]
    B --> C[Docker 镜像<br/>tzb-yolo11-obb:v1.3]
    C --> D[docker save<br/>导出 tar 12GB]
    D --> E[pigz 压缩<br/>tar.gz 3.9GB]
    E --> F{检查 repositories}
    F -->|缺失| G[手动追加<br/>tar rf]
    F -->|存在| H[平台上传]
    G --> H
    H --> I[平台 docker load]
    I --> J[K8s 启动容器<br/>python3 run.py /input_path /output_path]
    J --> K[Ascend 910B3 NPU 推理]
    K --> L[输出 /output_path/*.xml]
    L --> M[平台自动评分]
```

## 8.2 操作命令

```bash
# 1. 构建
docker build -f Dockerfile -t tzb-yolo11-obb:v1.3 .

# 2. 导出
docker save tzb-yolo11-obb:v1.3 -o tzb-yolo11-obb-v1.3.tar

# 3. 检查并追加 repositories (兼容老版 Docker)
tar tf tzb-yolo11-obb-v1.3.tar | grep repositories || {
    echo '{"tzb-yolo11-obb":{"v1.3":"latest"}}' > repositories
    tar rf tzb-yolo11-obb-v1.3.tar repositories
}

# 4. 压缩
pigz -f tzb-yolo11-obb-v1.3.tar
# → tzb-yolo11-obb-v1.3.tar.gz (3.9GB)

# 5. 上传至天智杯平台 → 等待自动评测
```

## 8.3 各步骤输入输出

| 步骤 | 输入 | 输出 | 大小 |
|------|------|------|------|
| 训练 | 遥感 TIFF + JSON 标注 | best.pt | 6.8MB |
| Docker Build | best.pt + run.py + Dockerfile | Docker 镜像 | 24.2GB |
| Docker Save | Docker 镜像 | tar 文件 | 12GB |
| pigz 压缩 | tar 文件 | tar.gz 文件 | 3.9GB |
| 平台评测 | tar.gz + 测试图像 | XML + 精度分数 | — |

---

# 九、官方评测环境

## 9.1 硬件规格

| 项目 | 规格 | 对工程的影响 |
|------|------|-------------|
| CPU 架构 | **ARM64 (aarch64)** | 基础镜像和所有二进制必须 ARM64 |
| 操作系统 | Kylin Linux V10 | Ubuntu 20.04 基础镜像兼容 |
| 加速卡 | **Ascend 910B3** (1卡) | 必须使用 CANN 生态，不支持 CUDA |
| 驱动版本 | 25.0.rc1.1 | CANN ≤ 8.1.RC1 兼容 |
| CANN Toolkit | ≤ 8.1.RC1 | torch_npu 版本需匹配 |

## 9.2 资源限制

| 资源 | 限制 | 工程保障 |
|------|------|----------|
| NPU | 1 张 | batch=1，单卡推理 |
| CPU | 8 逻辑核 | 后处理用 numpy，不占满 CPU |
| 内存 | **16 GB** | yolo11n 仅 2.7M 参数，峰值 < 2GB |
| SHM | **4 GB** | 不使用 /dev/shm 做 IPC |
| 镜像大小 | **≤ 30 GB** | 当前 24.2GB，满足要求 |

## 9.3 Docker Runtime

- 平台使用 Kubernetes 管理容器
- 容器启动命令固定: `python3 run.py /input_path /output_path`
- 输入/输出通过 volume mount 注入
- NPU 设备通过 device plugin 分配
- 退出码 0 = 成功，非 0 = 失败

---

# 十、系统配置项

## 10.1 固定路径

| 路径 | 类型 | 说明 |
|------|------|------|
| `/workspace` | Docker 内部 | 工作目录，存放 best.pt + run.py |
| `/workspace/best.pt` | Docker 内部 | 模型权重文件 |
| `/workspace/run.py` | Docker 内部 | 推理入口脚本 |
| `/input_path` | 平台挂载 (只读) | 测试图像目录 |
| `/output_path` | 平台挂载 (读写) | 预测结果输出目录 |
| `/usr/local/Ascend/ascend-toolkit/latest` | Docker 内部 | CANN 安装根目录 |

## 10.2 run.py 配置常量

| 常量 | 默认值 | 说明 |
|------|--------|------|
| `MODEL_PATH` | `/workspace/best.pt` | 模型文件路径 |
| `IMGSZ` | `800` | 推理输入尺寸 |
| `CONF_THRESHOLD` | `0.25` | 置信度过滤阈值 |
| `IOU_THRESHOLD` | `0.45` | NMS IoU 阈值 (ProbIoU) |
| `MAX_DIM` | `2048` | 超大图等比缩小上限 |
| `CLASS_NAMES` | `[...]` (10类) | 类别名称列表 |

## 10.3 环境变量汇总

| 变量 | 设置位置 | 必需 | 说明 |
|------|----------|------|------|
| `ASCEND_TOOLKIT_HOME` | Dockerfile | 是 | CANN 根路径 |
| `LD_LIBRARY_PATH` | Dockerfile | 是 | CANN 动态库搜索路径 |
| `PYTHONPATH` | Dockerfile | 是 | torch_npu 等 Python 模块路径 |
| `PATH` | Dockerfile | 是 | ATC 等命令行工具路径 |
| `ASCEND_AICPU_PATH` | Dockerfile | 是 | AICPU 算子路径 |
| `ASCEND_OPP_PATH` | Dockerfile | 是 | 算子包路径 |
| `ASCEND_HOME_PATH` | Dockerfile | 是 | Ascend 主目录 |
| `TOOLCHAIN_HOME` | Dockerfile | 是 | 工具链路径 |
| `PYTHONUNBUFFERED` | Dockerfile | 否 | Python 实时输出 |
| `PYTHONIOENCODING` | Dockerfile | 否 | UTF-8 编码 |
| `GIT_PYTHON_REFRESH` | Dockerfile | 否 | 抑制 git 检查 |

---

# 十一、关键模块

## 11.1 模块调用关系

```
main()
├── init_npu()           # NPU 设备检测, 返回 device 字符串
├── load_model()          # 加载 YOLO 模型, 预热
├── [循环每张图像]
│   ├── read_tif_bgr()    # TIFF → BGR numpy array
│   ├── resize_if_needed()# 超大图等比缩小
│   ├── predict_image()   # 核心推理
│   │   └── model.predict()  → ultralytics → torch_npu → CANN → NPU
│   │       └── result.obb    → xywhr, conf, cls
│   │           └── xywhr2xyxyxyxy()  → 4-point polygon
│   ├── write_xml()       # Polygon → FAIR1M XML
│   │   └── _indent_xml() # Tab 缩进对齐 GT
│   └── write_empty_xml() # 异常兜底
└── 统计汇总 → sys.exit(0)
```

## 11.2 模块职责

| 模块 | 文件 | 职责 | 生命周期 |
|------|------|------|----------|
| NPU 管理 | run.py:51-75 | 检测 NPU 可用性，失败降级 CPU | 程序启动时调用一次 |
| 模型管理 | run.py:82-104 | 加载 .pt，移动到设备，预热 | 程序启动时调用一次 |
| 图像 I/O | run.py:111-144 | TIFF→BGR 转换，对齐训练预处理 | 每张图调用 |
| 图像预处理 | run.py:147-156 | 超大图等比缩小 | 每张图按需调用 |
| OBB 推理 | run.py:163-217 | 调用 ultralytics predict，提取 xywhr+polygon | 每张图调用 |
| XML 写入 | run.py:224-290 | FAIR1M 原生格式 XML 生成 | 每张图调用 |
| XML 缩进 | run.py:298-312 | Tab 缩进美化，对齐 GT 格式 | write_xml 内部调用 |

## 11.3 依赖关系

```
run.py
├── numpy          (Python 包, pip 安装)
├── cv2            (opencv-python-headless, pip 安装)
├── ultralytics    (PyPI 8.4.82)
│   ├── torch      (基础镜像自带 2.1.0)
│   ├── torch_npu  (基础镜像自带)
│   └── PIL        (pillow, pip 安装)
└── xml.etree.ElementTree (Python 标准库)
```

---

# 十二、推理时序图

```mermaid
sequenceDiagram
    participant P as 天智杯平台 (K8s)
    participant S as docker-start.sh
    participant R as run.py (main)
    participant I as run.py (predict)
    participant U as ultralytics
    participant T as torch_npu
    participant C as CANN
    participant N as Ascend 910B3
    participant X as write_xml

    P->>S: docker run ... /input_path /output_path
    S->>R: exec python3 run.py /input_path /output_path

    rect rgb(240, 248, 255)
        Note over R: 初始化阶段
        R->>T: import torch_npu
        T-->>R: npu:0 可用
        R->>U: YOLO('/workspace/best.pt')
        R->>T: model.to('npu:0')
        Note over R,T: 模型参数拷贝到 NPU 显存
        R->>U: model.predict(dummy)
        Note over U,C: CANN 图编译预热
    end

    loop 每张图像 N
        rect rgb(255, 248, 240)
            Note over R: 图像读取
            R->>R: cv2.imread(tif, IMREAD_UNCHANGED)
            R->>R: RGB[0:3] → BGR ([:,:,::-1])
            R->>R: resize_if_needed(2048)
        end

        rect rgb(240, 255, 240)
            Note over I,N: NPU 推理
            I->>U: model.predict(img_bgr, npu:0)
            U->>U: LetterBox(800) + BGR→RGB + /255
            U->>T: Tensor(1,3,800,800) → NPU
            T->>C: 算子调度
            C->>N: Ascend 910B3 执行
            N-->>C: Tensor(1,15,53125)
            C-->>T: 结果回传
            T-->>U: torch.Tensor
            U->>U: Decode bbox + ProbIoU NMS
            U-->>I: Results(obb)
            I->>I: xywhr → xywhr2xyxyxyxy → 4-point
        end

        rect rgb(255, 240, 255)
            Note over X: XML 输出
            X->>X: 4-point → 5点闭合 polygon
            X->>X: FAIR1M XML (UTF-8, tab indent)
            X-->>P: /output_path/N.xml
        end
    end

    R-->>P: sys.exit(0)
```

---

# 十三、官方要求与工程实现对应关系

| # | 官方要求 | 当前实现 | 文件位置 | 状态 |
|---|---------|---------|---------|------|
| 1 | 程序入口 `run.py` | 已实现，支持 NPU/CPU | `run.py:319-447` | ✅ |
| 2 | 工作目录 `/workspace` | Dockerfile `WORKDIR /workspace` | `Dockerfile:82` | ✅ |
| 3 | 输入目录 `/input_path` | `sys.argv[1]` | `run.py:326` | ✅ |
| 4 | 输出目录 `/output_path` | `sys.argv[2]` | `run.py:327` | ✅ |
| 5 | 每张图 1 个 XML | 遍历 glob + 写同名 XML | `run.py:355-425` | ✅ |
| 6 | XML 与训练集一致 | FAIR1M 原生格式, 与 GT 逐字段一致 | `run.py:224-290` | ✅ |
| 7 | ARM64 架构 | `FROM zl:pytorch_cann` (ARM64) | `Dockerfile:16` | ✅ |
| 8 | Ascend 910B3 推理 | torch_npu → CANN → NPU | `run.py:51-75` | ✅ |
| 9 | 镜像 ≤ 30 GB | 当前 24.2 GB | Docker images | ✅ |
| 10 | 内存 ≤ 16 GB | yolo11n 2.7M 参数, 峰值 < 2GB | — | ✅ |
| 11 | SHM ≤ 4 GB | 不依赖 /dev/shm | — | ✅ |
| 12 | 离线提交 | `docker save` + `pigz` | CLI | ✅ |
| 13 | Docker 启动命令 | `CMD ["python3", "run.py", "/input_path", "/output_path"]` | `Dockerfile:94` | ✅ |
| 14 | 异常兜底 | 单张失败写空 XML, 始终 exit 0 | `run.py:420-443` | ✅ |
| 15 | GT 格式对比参考 | 以 `/data/work1/00_data/TZB/subject1/gt/` 为基准 | 9445 个 XML | ✅ |
| 16 | repositories 兼容 | 导出后检查并追加 | CLI 手动 | ⚠️ 需手动 |
| 17 | ONNX → OM 备选方案 | 代码已就绪, 未实际部署 | `docker/` | 📦 备选 |

---

# 十四、系统优化建议

## 14.1 当前可优化项

| 优化方向 | 说明 | 影响范围 |
|----------|------|----------|
| 模型升级 | yolo11n (2.7M) → yolo11m (21M), F1 提升 | 训练 + 部署 |
| 推理 Batch | 当前 batch=1, 可尝试 batch=2~4 | 部署 (需测 NPU 内存) |
| ONNX → OM | 减少 ultralytics 框架开销, 直接用 pyACL | 部署 (增加工程复杂度) |
| 预热优化 | 用真实图像尺寸预热, 避免首图慢 | 部署 |
| repositories 自动化 | 将追加逻辑写入构建脚本 | CI/部署 |

## 14.2 不建议修改的部分

| 文件/配置 | 原因 |
|----------|------|
| `Dockerfile` 的基础镜像和 Ascend 环境变量 | 官方固定要求, 与 CANN 版本强绑定 |
| `run.py` 中的 XML 输出格式 | 已通过平台验证, 与 GT 逐字段一致 |
| `run.py` 中的 RGB→BGR 预处理 | 对齐训练预处理, 修改会导致精度下降 |
| `sys.exit(0)` | 平台按退出码判成败, 必须始终返回 0 |
| `/workspace` 路径 | 平台固定约定 |

## 14.3 分类归属

| 类别 | 涉及内容 |
|------|----------|
| 官方固定要求 | ARM64、Ascend 910B3、CANN、/workspace、run.py、CMD 格式 |
| 业务逻辑 | 模型选择、conf/iou 阈值、imgsz、类别定义 |
| 部署逻辑 | Dockerfile、.dockerignore、docker save、pigz、repositories |

---

# 十五、Knowledge Base

## 15.1 Key Knowledge

### 为什么使用 PT + torch_npu 而非 ONNX → OM

- ultralytics 8.4.82 已内置 `device='npu'` 支持
- 华为官方基础镜像预装 torch_npu + CANN, 无需额外适配
- YOLO 全部算子 (Conv/SiLU/Resize/CosSin) 均为标准 PyTorch op, torch_npu 全覆盖
- OM 路径需要 ATC 编译 + 手写 ACL 推理代码, 工程复杂度高

### 为什么必须使用官方基础镜像

- 天智杯评测平台是 ARM64 + Ascend 910B3
- torch_npu 需要与 CANN 版本精确匹配, 自行安装极易不兼容
- 官方镜像已包含 PyTorch 2.1.0 + CANN 8.0 + torch_npu 完整适配

### ACL Runtime 的作用 (备选方案)

- ACL (Ascend Computing Language) 是 Ascend NPU 的底层编程接口
- pyACL 是 ACL 的 Python 封装
- 绕过 PyTorch/torch_npu 框架, 直接加载 OM 模型进行推理
- 适用于极致性能优化场景, 但工程成本高

### Docker Runtime 的作用

- 将所有依赖 (Python, torch_npu, CANN, OpenCV, ultralytics, 模型) 封装为独立镜像
- 确保平台评测环境与本地开发环境完全一致
- 通过 K8s 容器化调度, 隔离资源 (NPU/CPU/内存)

### 离线提交流程

```
Docker Build → Docker Save (tar) → pigz 压缩 (tar.gz) → 平台上传 → docker load → K8s 运行评测
```

### 官方评测流程

1. 平台接收 tar.gz 文件
2. `docker load` 加载镜像
3. `docker run` 启动容器, 挂载测试数据和 NPU 设备
4. 容器执行 `python3 run.py /input_path /output_path`
5. 平台收集 `/output_path/*.xml`
6. 评测脚本对比预测 XML 与 GT XML, 计算 mAP / F1

## 15.2 最容易踩坑的位置

| 坑 | 表现 | 根因 | 修复 |
|----|------|------|------|
| **XML 格式不对** | 精度 = 0 | 输出 `<robndbox>` 自定义格式, 评测脚本解析不到框 | 严格对齐 GT 的 `<objects><object><points><point>` 结构 |
| **颜色通道红蓝颠倒** | 精度大幅下降 | `cv2.IMREAD_UNCHANGED` 读 RGB, preprocess 误翻为 BGR | 读取后显式 `img[:,:,::-1]` (RGB→BGR) |
| **退出码非 0** | Status: failed | `sys.exit(0 if errors==0 else 1)` | 始终 `sys.exit(0)` |
| **repositories 缺失** | docker load 失败 | 新版 Docker 不生成此文件 | 手动创建并 `tar rf` 追加 |
| **NPU 初始化失败** | 容器启动报错 | 构建时无 NPU, torch_npu 未加载 | 运行时才加载, 构建时 `|| true` 跳过验证 |
| **空 XML filename** | 评测可能出错 | error case 写了 `.xml` 而非原名 | 统一使用 `img_name` |

## 15.3 快速参考

```bash
# ─── 最常用命令 ───
# 构建
sg docker -c "docker build -f Dockerfile -t tzb-yolo11-obb:v1.x ."

# 导出 (含 repositories 兼容)
sg docker -c "docker save tzb-yolo11-obb:v1.x -o file.tar"
echo '{"repo":{"tag":"latest"}}' > repositories && tar rf file.tar repositories && rm repositories
pigz -f file.tar

# 本地测试 (CPU)
python3 -c "
import sys; sys.path.insert(0,'ultralytics_src')
from run import *; m=load_model('runs/exp6_ep75/weights/best.pt','cpu')
objs=predict_image(m, read_tif_bgr('test.tif')[0], 'cpu')
print(f'{len(objs)} detections')
"

# 验证 PT vs ONNX 一致性
python3 -c "
import torch, onnxruntime, numpy as np
# ... 对比推理输出 ...
"
```

---

> **文档版本**: v1.0  
> **最后更新**: 2026-07-07  
> **适用镜像**: tzb-yolo11-obb:v1.3 (已通过平台验证)  
> **GT 参考基准**: `/data/work1/00_data/TZB/subject1/gt/` (9445 XML)
