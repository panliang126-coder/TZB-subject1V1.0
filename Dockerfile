# ==============================================================================
# 天智杯 - YOLO11-OBB Ascend 910B3 推理 Docker 镜像
#
# 基础镜像: Huawei Ascend PyTorch (PyTorch 2.1.0 + CANN 8.0.0 + torch_npu)
# 入口:     python run.py /input_path /output_path
#
# 构建:
#   docker build -t tzb-yolo11-obb:v1.0 .
#
# 运行 (需 NPU):
#   docker run --rm --device=/dev/davinci0 \
#     -v /path/to/images:/input_path -v /path/to/output:/output_path \
#     tzb-yolo11-obb:v1.0
# ==============================================================================

FROM zl:pytorch_cann

USER root
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONIOENCODING=UTF-8

# ── Ascend 环境变量 (补全) ──
ENV ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
ENV LD_LIBRARY_PATH=${ASCEND_TOOLKIT_HOME}/lib64:${ASCEND_TOOLKIT_HOME}/lib64/plugin/opskernel:${ASCEND_TOOLKIT_HOME}/lib64/plugin/nnengine:${ASCEND_TOOLKIT_HOME}/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/$(arch):$LD_LIBRARY_PATH
ENV LD_LIBRARY_PATH=${ASCEND_TOOLKIT_HOME}/tools/aml/lib64:${ASCEND_TOOLKIT_HOME}/tools/aml/lib64/plugin:$LD_LIBRARY_PATH
ENV PYTHONPATH=${ASCEND_TOOLKIT_HOME}/python/site-packages:${ASCEND_TOOLKIT_HOME}/opp/built-in/op_impl/ai_core/tbe:$PYTHONPATH
ENV PATH=${ASCEND_TOOLKIT_HOME}/bin:${ASCEND_TOOLKIT_HOME}/compiler/ccec_compiler/bin:${ASCEND_TOOLKIT_HOME}/tools/ccec_compiler/bin:$PATH
ENV ASCEND_AICPU_PATH=${ASCEND_TOOLKIT_HOME}
ENV ASCEND_OPP_PATH=${ASCEND_TOOLKIT_HOME}/opp
ENV TOOLCHAIN_HOME=${ASCEND_TOOLKIT_HOME}/toolkit
ENV ASCEND_HOME_PATH=${ASCEND_TOOLKIT_HOME}

ENV GIT_PYTHON_REFRESH=quiet

# ── 系统依赖 ──
# libtiff5:    tif 图像读取
# libgl1:      OpenCV GUI 后端 (headless 需要)
# libgomp1:    OpenMP 并行库 (OpenCV/NumPy 依赖)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libtiff5 \
    libtiff5-dev \
    ca-certificates \
    curl \
    wget \
    vim \
    && rm -rf /var/lib/apt/lists/*

# ── Python 依赖 ──
# 固定 numpy 版本以避免与 torch_npu 的兼容问题
RUN pip3 install --no-cache-dir \
    "numpy<2" \
    opencv-python-headless \
    pillow \
    pyyaml \
    matplotlib \
    scipy \
    psutil \
    requests \
    tqdm \
    && pip3 cache purge

# ── ultralytics ──
# 从 PyPI 安装 (与 PyTorch 2.1.0 + Python 3.9 兼容)
RUN pip3 install --no-cache-dir ultralytics && pip3 cache purge

# ── 模型文件 ──
# 最佳模型: exp6_ep75, test mAP50-95=0.4178
COPY runs/exp6_ep75/weights/best.pt /workspace/best.pt

# ── 推理脚本 ──
COPY run.py /workspace/run.py
RUN chmod +x /workspace/run.py

# ── 工作目录 ──
WORKDIR /workspace

# ── 验证 ──
# 构建时无法验证 NPU, 所以用 || true 跳过
RUN python3 -c "import sys; print('Python:', sys.version[:40])" && \
    python3 -c "import torch; print('PyTorch:', torch.__version__)" && \
    python3 -c "import cv2; print('OpenCV:', cv2.__version__)" && \
    python3 -c "import numpy; print('NumPy:', numpy.__version__)" && \
    python3 -c "import ultralytics; print('ultralytics:', ultralytics.__version__)" && \
    (python3 -c "import torch_npu; print('torch_npu: OK')" 2>/dev/null || echo "torch_npu: not loaded (OK - no NPU at build time)")

# ── 入口 ──
CMD ["python3", "run.py", "/input_path", "/output_path"]
