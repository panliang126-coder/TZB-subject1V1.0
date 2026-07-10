#!/usr/bin/env python3
"""I/O Benchmark: TIFF vs NPY vs LMDB 加载性能对比

测量项目:
1. 原始 TIFF 文件打开+读取+解码的时间
2. .npy 缓存文件加载的时间
3. 估算每 epoch 纯 I/O 时间占比
4. LMDB 理论加速比
"""

import os
import sys
import time
import random
import struct
import numpy as np
from pathlib import Path
from collections import defaultdict

# 数据集路径
IMAGES_DIR = "/data/work1/panliang/2026/00_TZB_game/YOLOv11/dataset_yolo/fold_0/train/images"


def benchmark_tiff_load(filepath: str) -> tuple[float, float, np.ndarray]:
    """测量 TIFF 文件加载+解码时间"""
    from PIL import Image

    # 1. 纯文件读取 (不含解码)
    t0 = time.perf_counter()
    with open(filepath, "rb") as f:
        raw_bytes = f.read()
    t_read = time.perf_counter() - t0

    # 2. TIFF 解码
    t0 = time.perf_counter()
    img = Image.open(filepath)
    arr = np.array(img)
    t_decode = time.perf_counter() - t0

    return t_read, t_decode, arr


def benchmark_npy_load(filepath: str) -> tuple[float, np.ndarray]:
    """测量 .npy 文件加载时间 (mmap 模式)"""
    t0 = time.perf_counter()
    arr = np.load(filepath, mmap_mode=None)  # 完整加载到内存
    t_load = time.perf_counter() - t0
    return t_load, arr


def benchmark_npy_mmap(filepath: str) -> tuple[float, np.ndarray]:
    """测量 .npy mmap 模式加载时间"""
    t0 = time.perf_counter()
    arr = np.load(filepath, mmap_mode='r')
    t_load = time.perf_counter() - t0
    return t_load, arr


def benchmark_tiff_batch(file_list: list[str], batch_size: int = 48) -> float:
    """模拟 DataLoader worker 处理一个 batch 的 I/O 时间"""
    from PIL import Image

    indices = random.sample(range(len(file_list)), min(batch_size, len(file_list)))

    t0 = time.perf_counter()
    for idx in indices:
        fpath = file_list[idx]
        # 模拟 DataLoader: 读文件 + 解码
        img = Image.open(fpath)
        arr = np.array(img)
        # 模拟 BGR->RGB 转换 (ultralytics 会做)
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = arr[:, :, ::-1]  # BGR to RGB
    t_total = time.perf_counter() - t0

    return t_total, indices


def benchmark_npy_batch(file_list: list[str], batch_size: int = 48) -> float:
    """模拟从 npy 缓存加载一个 batch 的时间"""
    indices = random.sample(range(len(file_list)), min(batch_size, len(file_list)))

    t0 = time.perf_counter()
    for idx in indices:
        fpath = file_list[idx]
        arr = np.load(fpath)
    t_total = time.perf_counter() - t0

    return t_total, indices


def estimate_lmdb_performance(file_list: list[str], n_samples: int = 1000) -> dict:
    """
    LMDB 理论性能估算

    LMDB 优势:
    1. mmap 零拷贝读取 —— 无 read() 系统调用
    2. 预解码存储 —— 消除 TIFF 解码 CPU 开销
    3. OS page cache 友好 —— 热数据自动缓存
    4. 无 per-file open/close 开销 —— 单次 mmap 整个 DB

    理论加速比 = (disk_read + tiff_decode) / lmdb_read
    其中 lmdb_read ≈ raw memory read (~10-20 GB/s via mmap)
    """
    from PIL import Image

    # 采样测量 TIFF 读取+解码
    samples = random.sample(file_list, min(n_samples, len(file_list)))

    results = {
        "avg_file_size_mb": 0,
        "avg_tiff_read_ms": 0,
        "avg_tiff_decode_ms": 0,
        "avg_tiff_total_ms": 0,
        "avg_npy_load_ms": 0,
        "total_dataset_gb": 0,
        "lmdb_size_gb": 0,
        "lmdb_theoretical_read_ms": 0,
        "speedup_vs_tiff": 0,
    }

    sizes_mb = []
    tiff_times = []
    npy_times = []

    for f in samples:
        # 文件大小
        tif_path = f
        npy_path = f.replace(".tif", ".npy")

        size_mb = os.path.getsize(tif_path) / (1024 * 1024)
        sizes_mb.append(size_mb)

        # TIFF 全流程
        t0 = time.perf_counter()
        img = Image.open(tif_path)
        arr = np.array(img)
        t_total = (time.perf_counter() - t0) * 1000  # ms
        tiff_times.append(t_total)

        # NPY 加载
        if os.path.exists(npy_path):
            t0 = time.perf_counter()
            arr2 = np.load(npy_path)
            t_npy = (time.perf_counter() - t0) * 1000
            npy_times.append(t_npy)

    results["avg_file_size_mb"] = np.mean(sizes_mb)
    results["avg_tiff_total_ms"] = np.mean(tiff_times)
    results["total_dataset_gb"] = np.mean(sizes_mb) * len(file_list) / 1024

    if npy_times:
        results["avg_npy_load_ms"] = np.mean(npy_times)

    # LMDB 理论: 假设 npy 大小 ≈ 解码后 uint8 数组
    # 24,983 images * 800*800*3 bytes ≈ 48GB (unit8) 或更大
    sample_arr_size_mb = 0
    if npy_times:
        sample_arr_size_mb = os.path.getsize(samples[0].replace(".tif", ".npy")) / (1024*1024)
    results["lmdb_size_gb"] = sample_arr_size_mb * len(file_list) / 1024 if sample_arr_size_mb else 48

    # LMDB mmap 读取: ~10 GB/s (保守估计)
    # 每张图 ~3MB → ~0.3ms per image
    results["lmdb_theoretical_read_ms"] = (sample_arr_size_mb / 10000) * 1000 if sample_arr_size_mb else 0.3

    if tiff_times:
        results["speedup_vs_tiff"] = np.mean(tiff_times) / max(results["lmdb_theoretical_read_ms"], 0.01)

    return results, samples


def main():
    # 获取文件列表
    tif_files = sorted([str(p) for p in Path(IMAGES_DIR).glob("*.tif")])
    npy_files = sorted([str(p) for p in Path(IMAGES_DIR).glob("*.npy")])

    print(f"数据集统计:")
    print(f"  TIFF 文件: {len(tif_files)}")
    print(f"  NPY 文件:  {len(npy_files)}")
    print()

    # 1. 单文件 TIFF 加载基准
    print("=" * 70)
    print("1. 单文件加载性能 (采样 100 张)")
    print("=" * 70)

    samples = random.sample(tif_files, min(100, len(tif_files)))

    tiff_reads = []
    tiff_decodes = []
    tiff_sizes = []
    npy_loads = []

    from PIL import Image

    for f in samples:
        # TIFF
        t0 = time.perf_counter()
        with open(f, "rb") as fh:
            raw = fh.read()
        t_read = (time.perf_counter() - t0) * 1000
        tiff_sizes.append(len(raw) / (1024*1024))

        t0 = time.perf_counter()
        img = Image.open(f)
        arr = np.array(img)
        t_decode = (time.perf_counter() - t0) * 1000

        tiff_reads.append(t_read)
        tiff_decodes.append(t_decode)

        # NPY
        npy_path = f.replace(".tif", ".npy")
        if os.path.exists(npy_path):
            t0 = time.perf_counter()
            arr2 = np.load(npy_path)
            npy_loads.append((time.perf_counter() - t0) * 1000)

    print(f"  平均文件大小:     {np.mean(tiff_sizes):.2f} MB")
    print(f"  平均 TIFF 读取:    {np.mean(tiff_reads):.2f} ms  (纯磁盘 IO)")
    print(f"  平均 TIFF 解码:    {np.mean(tiff_decodes):.2f} ms  (PIL → numpy)")
    print(f"  平均 TIFF 总计:    {np.mean(tiff_reads) + np.mean(tiff_decodes):.2f} ms/image")
    if npy_loads:
        print(f"  平均 NPY 加载:     {np.mean(npy_loads):.2f} ms  (预解码缓存)")
        print(f"  NPY 加速比:        {(np.mean(tiff_reads) + np.mean(tiff_decodes)) / np.mean(npy_loads):.1f}x")
    print()

    # 2. Batch 加载模拟
    print("=" * 70)
    print("2. Batch 加载模拟 (batch=48, 模拟 DataLoader worker)")
    print("=" * 70)

    # TIFF batch
    n_trials = 10
    tiff_batch_times = []
    npy_batch_times = []

    for _ in range(n_trials):
        t_total, _ = benchmark_tiff_batch(tif_files, batch_size=48)
        tiff_batch_times.append(t_total)

        if npy_files:
            t_total, _ = benchmark_npy_batch(npy_files, batch_size=48)
            npy_batch_times.append(t_total)

    print(f"  TIFF batch (48图): {np.mean(tiff_batch_times):.3f}s  (std={np.std(tiff_batch_times):.3f}s)")
    if npy_batch_times:
        print(f"  NPY  batch (48图): {np.mean(npy_batch_times):.3f}s  (std={np.std(npy_batch_times):.3f}s)")
    print()

    # 3. 计算每 epoch I/O 时间占比
    print("=" * 70)
    print("3. 每 Epoch I/O 时间估算")
    print("=" * 70)

    total_images = len(tif_files)
    batch_size = 48
    num_gpus = 8

    # 训练配置: workers=24, 8 GPUs
    # DataLoader 并行度: 每 GPU 有 nd = min(cpu//gpu, workers//2, workers) 个 worker
    # 从 build.py: nw = min(max(os.cpu_count() // max(nd, 1), workers // 2), workers)
    # 实际: os.cpu_count()=256, nd=8, workers=24
    # nw = min(max(256//8, 24//2), 24) = min(max(32, 12), 24) = min(32, 24) = 24
    workers_per_gpu = 24

    avg_tiff_per_image_ms = np.mean(tiff_reads) + np.mean(tiff_decodes)

    # 理论上 DataLoader 会并行加载，所以单 batch I/O 时间 ≈ batch_size * ms_per_image / workers_per_gpu
    batch_io_time_ms = (batch_size * avg_tiff_per_image_ms) / workers_per_gpu

    # 实际 GPU 计算时间 (从日志: epoch=546 秒, 含验证)
    # 训练部分: 24,983 / (48*8) ≈ 65 batches per GPU × 8 = 实际
    # 等等, 每个 GPU 处理 1/8 的数据: 24,983 / 8 ≈ 3,123 images per GPU
    # 每 GPU batch: 3,123 / 48 ≈ 66 batches
    num_batches_per_gpu = (total_images // num_gpus) // batch_size + 1

    # 纯 GPU 计算时间 (从之前实验的稳态速度推断)
    # 之前 yolo11n 在 A100 上约 0.5s/batch (含 I/O)
    # yolo11m 大约 3-4x 慢: ~1.5-2s/batch
    # 但 epoch 1 有 CUDA 编译开销

    # 当前从日志推测稳态速度
    # epoch 1 花费 546s, 其中前几个 batch 超级慢(10-18s), 后面加速
    # 假设稳态 ~1-2s/batch, 66 batch per GPU → 66-132s 纯训练时间

    print(f"  数据集总图片:     {total_images}")
    print(f"  Batch size:        {batch_size} × {num_gpus} GPU = {batch_size * num_gpus} effective")
    print(f"  Workers per GPU:   {workers_per_gpu}")
    print(f"  Batches per GPU:   {num_batches_per_gpu}")
    print(f"")
    print(f"  单张 TIFF 加载:    {avg_tiff_per_image_ms:.1f} ms")
    print(f"  单 Batch I/O 理论: {batch_io_time_ms:.0f} ms (48图 ÷ {workers_per_gpu} workers)")
    print(f"")

    # 从 results.csv 拿 epoch 时间
    csv_path = "/data/work1/panliang/2026/00_TZB_game/YOLOv11/runs/enhanced_m_11cls/results.csv"
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            lines = f.readlines()
            if len(lines) > 1:
                epoch1_time = float(lines[1].split(",")[1])
                print(f"  Epoch 1 实际时间:  {epoch1_time:.0f}s (含 validation)")

    # 计算 I/O 占比
    # 纯 I/O 时间 per batch: batch_io_time_ms ms
    # GPU 计算时间 per batch: 从日志看稳态约 0.67s (from summary)
    # 实际上是流水线: DataLoader 预取, 所以 I/O 和 GPU 可以重叠
    # 瓶颈取决于 max(I/O 时间, GPU 时间)

    print(f"")
    print(f"  ┌─────────────────────────────────────────┐")
    print(f"  │ I/O 时间分析 (per batch, per GPU)       │")

    # GPU 时间估算
    # 从日志: early batches 10-18s (CUDA compile), 后来加速
    # 假设稳态 GPU 时间 = 0.3s (yolo11m 在 A100 上)
    # 实际会受 prefetch_factor=4 影响, I/O 可完全隐藏

    gpu_time_est = 0.3  # 秒 per batch 纯计算

    io_time_s = batch_io_time_ms / 1000
    print(f"  │ I/O 加载时间:        {io_time_s:.3f}s/batch       │")
    print(f"  │ GPU 计算时间 (估):   {gpu_time_est:.3f}s/batch       │")

    if io_time_s < gpu_time_est:
        print(f"  │ 结论: GPU 是瓶颈 (I/O 可被预取隐藏)     │")
        print(f"  │ I/O 占比: {io_time_s/gpu_time_est*100:.0f}% (但预取可掩盖)          │")
    else:
        print(f"  │ 结论: I/O 是瓶颈! 需要优化               │")
        print(f"  │ GPU 空闲等待 I/O: {(io_time_s-gpu_time_est):.3f}s/batch     │")
    print(f"  └─────────────────────────────────────────┘")
    print()

    # 4. LMDB 性能预测
    print("=" * 70)
    print("4. LMDB 加速预测")
    print("=" * 70)

    # LMDB 存储格式: 预解码的 numpy uint8 数组 (HWC)
    # 每张 800×800×3 = 1.92M bytes ≈ 1.83 MB (uint8)
    # 或存储 JPEG 编码 (~200-400KB) 加快解码

    avg_npy_size_mb = 0
    if npy_loads:
        for f in samples[:10]:
            npy_path = f.replace(".tif", ".npy")
            if os.path.exists(npy_path):
                avg_npy_size_mb += os.path.getsize(npy_path) / (1024*1024)
        avg_npy_size_mb /= min(10, len(samples))

    total_dataset_gb = avg_npy_size_mb * total_images / 1024 if avg_npy_size_mb else 48

    # LMDB 读取时间: mmap 零拷贝, ~5-10 GB/s 实际吞吐
    # 一次 memcpy: avg_npy_size_mb / 5000 MB/s = ~0.0004s = 0.4ms
    lmdb_read_ms = (avg_npy_size_mb / 5000) * 1000 if avg_npy_size_mb else 0.4

    # 加上 numpy 反序列化 (~1-2ms)
    lmdb_total_ms = lmdb_read_ms + 1.5

    # 加速比
    speedup_vs_tiff = (np.mean(tiff_reads) + np.mean(tiff_decodes)) / lmdb_total_ms
    if npy_loads:
        speedup_vs_npy = np.mean(npy_loads) / lmdb_total_ms
    else:
        speedup_vs_npy = 0

    print(f"  LMDB 存储大小:      {total_dataset_gb:.0f} GB (预解码 uint8)")
    print(f"  LMDB 单图读取:      {lmdb_read_ms:.2f} ms (mmap + memcpy)")
    print(f"  LMDB 单图反序列化:  ~1.5 ms (np.frombuffer)")
    print(f"  LMDB 单图总计:      {lmdb_total_ms:.2f} ms")
    print(f"")
    print(f"  加速比 vs TIFF:     {speedup_vs_tiff:.1f}x")
    if npy_loads:
        print(f"  加速比 vs NPY:      {speedup_vs_npy:.1f}x")
    print()

    # 5. 对训练吞吐的实际影响
    print("=" * 70)
    print("5. 对训练吞吐的实际影响预测")
    print("=" * 70)

    # 当前每 epoch 时间
    current_epoch_s = 546
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            lines = f.readlines()
            if len(lines) > 1:
                current_epoch_s = float(lines[1].split(",")[1])

    # I/O 时间 per epoch
    io_time_per_image_ms = np.mean(tiff_reads) + np.mean(tiff_decodes)
    total_io_time_per_epoch = io_time_per_image_ms * total_images / 1000  # seconds

    # GPU 时间 = epoch 总时间 - I/O 时间 (假设无重叠)
    # 实际有重叠, 所以这是粗略估计
    gpu_time = max(current_epoch_s - total_io_time_per_epoch, 30)  # 至少 30s

    # LMDB 后的 I/O 时间
    lmdb_io_per_epoch = lmdb_total_ms * total_images / 1000

    # 新 epoch 时间 ≈ max(GPU时间 + LMDB I/O串行部分, GPU时间)
    # 实际中 DataLoader 预取使得 I/O 和 GPU 重叠
    # 如果 I/O < GPU: 完全隐藏, 提升为 0
    # 如果 I/O > GPU: GPU等待= I/O - GPU

    io_reduction = total_io_time_per_epoch - lmdb_io_per_epoch
    new_epoch_s = current_epoch_s - io_reduction * 0.5  # 考虑预取重叠, 保守估计

    print(f"  当前 Epoch 1 时间:  {current_epoch_s:.0f}s")
    print(f"  TIFF I/O 总量:      {total_io_time_per_epoch:.0f}s (纯 I/O，含解码)")
    print(f"  LMDB I/O 总量:      {lmdb_io_per_epoch:.0f}s")
    print(f"  I/O 节省:           {io_reduction:.0f}s")
    print(f"")
    print(f"  预测 LMDB 加速:     {(current_epoch_s / new_epoch_s - 1) * 100:.0f}% epoch 时间减少")
    print(f"  预测 epoch 时间:    {new_epoch_s:.0f}s")
    print()

    # 6. 建议
    print("=" * 70)
    print("6. 结论与建议")
    print("=" * 70)
    print(f"""
    TIFF 实时解码的开销:
    - 每张图 {avg_tiff_per_image_ms:.0f}ms (读{np.mean(tiff_reads):.0f}ms + 解码{np.mean(tiff_decodes):.0f}ms)
    - 每 epoch 纯 I/O 约 {total_io_time_per_epoch:.0f}s

    优化方案优先级:
    1. ✅ 最简单: 使用已有 .npy 缓存 (cache=true/disk)
       - 已有 24,983 个 .npy 文件!
       - 但之前发现 cache=disk 在 forkserver 下卡死
       - 可以尝试 cache=ram (需要 ~48GB 内存)

    2. ⚡ LMDB:
       - 存储预解码 uint8/压缩格式
       - 消除 per-file open/read syscall
       - 零拷贝 mmap 读取
       - 需要修改 YOLODataset 的 load_image 方法
       - 加速比: ~{speedup_vs_tiff:.0f}x vs TIFF

    3. 🔄 TIFF→JPEG 批量转换:
       - quality=95 训练无损
       - JPEG 解码比 TIFF 快 2-3x
       - 文件更小 (~1/3 大小)
       - 不需要修改代码
    """)

    # 检查是否已有 npy 缓存可以用
    if npy_files and len(npy_files) == len(tif_files):
        npy_ok = 0
        npy_bad = 0
        for f in samples[:50]:
            npy_p = f.replace(".tif", ".npy")
            if os.path.exists(npy_p):
                try:
                    a = np.load(npy_p)
                    if a.shape[0] > 0 and a.shape[1] > 0:
                        npy_ok += 1
                    else:
                        npy_bad += 1
                except Exception:
                    npy_bad += 1
        print(f"    .npy 缓存验证 (采样 50): {npy_ok} 正常, {npy_bad} 损坏")
        print(f"    💡 直接改用 cache=true 即可消除 TIFF 解码开销!")

    print()


if __name__ == "__main__":
    main()
