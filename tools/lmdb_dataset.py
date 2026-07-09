#!/usr/bin/env python3
"""
LMDB 数据集模块 — YOLO 训练的高效数据读取

功能:
  1. build_lmdb(): 将 TIFF 图像打包为 LMDB
  2. LmdbYOLODataset: 从 LMDB 读取图像，替代磁盘 TIFF 读取

LMDB 存储格式:
  Key:   str (图像文件 stem，如 "fair1m_7329")
  Value: [H:2B big-endian uint16][W:2B big-endian uint16][C:1B uint8][H×W×C raw pixels]

特点:
  - mmap 零拷贝读取，无 per-file open/read syscall
  - 预解码存储，消除 TIFF 解码 CPU 开销
  - 多进程安全: LMDB readonly 模式支持无限并发 reader
  - 图像保持原始尺寸和通道数，不做任何增强
"""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import LOGGER

# ============================================================================
# LMDB 创建
# ============================================================================


def build_lmdb(
    image_dir: str,
    output_path: str,
    map_size_gb: int = 65,
    extensions: tuple[str, ...] = (".tif", ".tiff", ".jpg", ".jpeg", ".png"),
) -> int:
    """
    将图像目录中的所有图片打包为 LMDB 数据库。

    Args:
        image_dir: 图像目录路径
        output_path: 输出 LMDB 路径 (目录)
        map_size_gb: LMDB mmap 大小 (GB)，需大于数据集总大小
        extensions: 要处理的图像扩展名

    Returns:
        int: 成功打包的图像数量
    """
    try:
        import lmdb
    except ImportError:
        LOGGER.error("lmdb 未安装。请运行: pip install lmdb")
        raise

    # 抑制 OpenCV/libTIFF 的 geospatial tag 警告 (FAIR1M 的 TIFF 含 EXIF 标签)
    import os as _os
    _os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    _os.environ.setdefault("OPENCV_IO_ENABLE_TIFF_WARNING", "0")
    # 重定向 stderr 到 /dev/null，阻止 libtiff C 层警告输出
    import sys as _sys
    _stderr_fd = _os.dup(2)  # 备份原始 stderr fd
    _devnull = _os.open(_os.devnull, _os.O_WRONLY)
    _os.dup2(_devnull, 2)  # fd 2 → /dev/null
    _os.close(_devnull)

    try:
        image_dir = Path(image_dir)
        output_dir = Path(output_path)
        count = _build_lmdb_impl(image_dir, output_dir, map_size_gb, extensions)
    finally:
        _os.dup2(_stderr_fd, 2)  # 恢复 stderr
        _os.close(_stderr_fd)

    return count


def _build_lmdb_impl(
    image_dir: Path,
    output_dir: Path,
    map_size_gb: int,
    extensions: tuple[str, ...],
) -> int:
    """LMDB 构建实现 (内部)"""
    import lmdb

    output_dir.mkdir(parents=True, exist_ok=True)

    # 收集图像文件
    image_files: list[Path] = []
    for ext in extensions:
        image_files.extend(image_dir.glob(f"*{ext}"))
        image_files.extend(image_dir.glob(f"*{ext.upper()}"))
    image_files = sorted(set(image_files))

    if not image_files:
        LOGGER.error(f"在 {image_dir} 中未找到图像文件")
        return 0

    map_size = map_size_gb * (1024**3)
    env = lmdb.open(str(output_dir), map_size=map_size)

    count = 0
    total = len(image_files)
    LOGGER.info(f"开始创建 LMDB: {total} 张图像 → {output_dir}")

    # 使用 write batch 提高效率
    batch_size = 500
    txn = env.begin(write=True)

    for i, img_path in enumerate(image_files):
        try:
            # 读取图像: OpenCV 读取为 BGR uint8
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                LOGGER.warning(f"跳过无法读取的图像: {img_path}")
                continue

            h, w, c = img.shape

            # 打包格式: [H: uint16 big-endian][W: uint16 big-endian][C: uint8][raw pixels]
            header = struct.pack(">HHB", h, w, c)
            value = header + img.tobytes()

            # Key: 使用文件名 stem (不含扩展名和路径)
            key = img_path.stem.encode("utf-8")
            txn.put(key, value)
            count += 1

            # 每 batch_size 张提交一次
            if count % batch_size == 0:
                txn.commit()
                txn = env.begin(write=True)
                if count % (batch_size * 10) == 0:
                    LOGGER.info(f"  进度: {count}/{total} ({count/total*100:.1f}%)")

        except Exception as e:
            LOGGER.warning(f"处理 {img_path} 时出错: {e}")

    # 提交剩余数据
    txn.commit()
    env.close()

    LOGGER.info(f"LMDB 创建完成: {count}/{total} 张图像, 路径={output_dir}")
    return count


def _decode_lmdb_value(value: bytes) -> np.ndarray:
    """
    解码 LMDB 中存储的图像字节为 numpy 数组。

    格式: [H:2B][W:2B][C:1B][raw pixels]

    Args:
        value: LMDB value bytes

    Returns:
        np.ndarray: 形状 (H, W, C) 的 uint8 图像数组
    """
    h, w, c = struct.unpack(">HHB", value[:5])
    img = np.frombuffer(value[5:], dtype=np.uint8).reshape(h, w, c)
    return img


# ============================================================================
# LMDB YOLO Dataset
# ============================================================================


class LmdbYOLODataset(YOLODataset):
    """
    从 LMDB 读取图像的 YOLODataset 子类。

    仅覆写图像加载部分 (load_image)，标签读取和增强流程保持不变。
    与原始 TIFF 读取完全等价 —— 图像格式、尺寸、通道数、BGR 顺序均一致。

    Attributes:
        lmdb_env: lmdb.Environment (只读，进程级共享)
        _lmdb_path: LMDB 数据库路径
    """

    def __init__(self, *args, lmdb_path: str | None = None, **kwargs):
        """
        Args:
            *args: 传递给 YOLODataset 的位置参数
            lmdb_path: LMDB 数据库目录路径
            **kwargs: 传递给 YOLODataset 的关键字参数
        """
        super().__init__(*args, **kwargs)
        self._lmdb_path = lmdb_path or os.environ.get("YOLO_LMDB_PATH", "")
        self._lmdb_env: Any = None  # 延迟初始化，避免 fork 问题
        if self._lmdb_path:
            LOGGER.info(f"{self.prefix}LMDB 模式: {self._lmdb_path}")
        else:
            LOGGER.warning(f"{self.prefix}未指定 lmdb_path，将回退到磁盘读取")

    def _get_lmdb_env(self):
        """延迟初始化 LMDB 环境 (进程级单例，避免 forkserver 传递 fd)。"""
        if self._lmdb_env is None and self._lmdb_path:
            try:
                import lmdb
            except ImportError:
                raise ImportError("lmdb 未安装。请运行: pip install lmdb")
            # readonly=True, lock=False: 多进程并发安全
            # max_readers 需要 >= workers * gpus (24 * 8 = 192)
            self._lmdb_env = lmdb.open(
                str(self._lmdb_path),
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                max_readers=1024,
            )
        return self._lmdb_env

    def load_image(self, i: int, rect_mode: bool = True, resize_short: bool = False):
        """
        从 LMDB 加载图像，替代原 BaseDataset.load_image()。

        与原方法唯一区别: 图像来源从磁盘文件/缓存改为 LMDB。
        后续的 resize、rect 处理逻辑完全继承自父类。

        当 lmdb_path 未设置或图像不在 LMDB 中时，自动回退到父类的磁盘读取。
        """
        import math

        if not self._lmdb_path:
            return super().load_image(i, rect_mode=rect_mode, resize_short=resize_short)

        im_file = self.im_files[i]

        # 检查是否已有缓存 (父类的 RAM 缓存逻辑)
        im = self.ims[i]
        if im is not None:
            return self.ims[i], self.im_hw0[i], self.im_hw[i]

        # 从 LMDB 读取
        try:
            env = self._get_lmdb_env()
            stem = Path(im_file).stem
            with env.begin() as txn:
                value = txn.get(stem.encode("utf-8"))

            if value is None:
                # LMDB 中未找到，回退到磁盘
                LOGGER.debug(f"{self.prefix}LMDB 中未找到 {stem}, 回退磁盘读取")
                return super().load_image(i, rect_mode=rect_mode, resize_short=resize_short)

            im = _decode_lmdb_value(value)

        except Exception as e:
            LOGGER.warning(f"{self.prefix}LMDB 读取失败 {im_file}: {e}, 回退磁盘")
            return super().load_image(i, rect_mode=rect_mode, resize_short=resize_short)

        if im is None:
            raise FileNotFoundError(f"Image Not Found {im_file}")

        h0, w0 = im.shape[:2]  # orig hw
        if rect_mode:  # resize long side to imgsz while maintaining aspect ratio
            if resize_short:  # resize short side to imgsz while maintaining aspect ratio
                r = self.imgsz / min(h0, w0)
                if r != 1:
                    w, h = (
                        (math.ceil(w0 * r), self.imgsz)
                        if h0 < w0
                        else (self.imgsz, math.ceil(h0 * r))
                    )
                    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                r = self.imgsz / max(h0, w0)
                if r != 1:
                    w, h = (
                        min(math.ceil(w0 * r), self.imgsz),
                        min(math.ceil(h0 * r), self.imgsz),
                    )
                    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
        elif not (h0 == w0 == self.imgsz):
            im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)

        if im.ndim == 2:
            im = im[..., None]

        # 训练增强缓冲管理 (与父类逻辑一致)
        if self.augment:
            self.ims[i], self.im_hw0[i], self.im_hw[i] = (
                im,
                (h0, w0),
                im.shape[:2],
            )
            self.buffer.append(i)
            if 1 < len(self.buffer) >= self.max_buffer_length:
                j = self.buffer.pop(0)
                if self.cache != "ram":
                    self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None

        return im, (h0, w0), im.shape[:2]


# ============================================================================
# Monkey-patch 工具
# ============================================================================


def patch_build_dataset(trainer_instance, lmdb_path: str):
    """
    在 trainer 层面注入 LMDB 数据集。

    使用方式 (在 train.py 中):
        from tools.lmdb_dataset import patch_build_dataset
        # ...
        patch_build_dataset(trainer, "/path/to/lmdb")

    Args:
        trainer_instance: DetectionTrainer 实例
        lmdb_path: LMDB 数据库路径
    """
    original_build = trainer_instance.build_dataset

    def lmdb_build_dataset(img_path, mode="train", batch=None):
        from ultralytics.nn.tasks import attempt_load_weights
        from ultralytics.utils.torch_utils import unwrap_model

        gs = max(int(unwrap_model(trainer_instance.model).stride.max()), 32)
        from ultralytics.data.build import build_yolo_dataset

        # 验证集保持原样 (磁盘读取)
        if mode != "train":
            return build_yolo_dataset(
                trainer_instance.args, img_path, batch, trainer_instance.data,
                mode=mode, rect=mode == "val", stride=gs,
            )

        # 训练集使用 LMDB
        dataset = LmdbYOLODataset(
            img_path=img_path,
            imgsz=trainer_instance.args.imgsz,
            batch_size=batch or trainer_instance.args.batch,
            augment=True,
            hyp=trainer_instance.args,
            rect=False,
            cache=trainer_instance.args.cache or None,
            single_cls=trainer_instance.args.single_cls or False,
            stride=gs,
            pad=0.0,
            prefix="train: ",
            task=trainer_instance.args.task,
            classes=trainer_instance.args.classes,
            data=trainer_instance.data,
            fraction=trainer_instance.args.fraction or 1.0,
            lmdb_path=lmdb_path,
        )
        return dataset

    trainer_instance.build_dataset = lmdb_build_dataset


# ============================================================================
# 验证工具
# ============================================================================


def verify_lmdb_consistency(
    image_dir: str,
    lmdb_path: str,
    num_samples: int = 100,
) -> dict[str, Any]:
    """
    验证 LMDB 中的图像与原始磁盘图像是否一致。

    随机采样 num_samples 张图像，逐像素对比。

    Args:
        image_dir: 原始图像目录
        lmdb_path: LMDB 路径
        num_samples: 采样数量

    Returns:
        dict: 验证结果，包含 matched, mismatched, missing 计数和详情
    """
    import random

    try:
        import lmdb
    except ImportError:
        raise ImportError("lmdb 未安装")

    image_dir = Path(image_dir)
    tif_files = sorted(image_dir.glob("*.tif"))

    if not tif_files:
        tif_files = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png"))

    if not tif_files:
        return {"error": f"未在 {image_dir} 中找到图像"}

    samples = random.sample(tif_files, min(num_samples, len(tif_files)))

    env = lmdb.open(str(lmdb_path), readonly=True, lock=False, max_readers=4)

    results = {
        "total_sampled": len(samples),
        "matched": 0,
        "mismatched": 0,
        "missing_in_lmdb": 0,
        "missing_details": [],
        "mismatch_details": [],
    }

    LOGGER.info(f"验证 LMDB 一致性: {len(samples)} 张随机采样...")

    for img_path in samples:
        stem = img_path.stem

        # 读取 LMDB
        with env.begin() as txn:
            value = txn.get(stem.encode("utf-8"))

        if value is None:
            results["missing_in_lmdb"] += 1
            results["missing_details"].append(str(img_path))
            LOGGER.warning(f"  ✗ 缺失: {img_path.name}")
            continue

        lmdb_img = _decode_lmdb_value(value)

        # 读取原始磁盘图像
        disk_img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if disk_img is None:
            LOGGER.warning(f"  无法读取磁盘图像: {img_path}")
            continue

        # 逐像素对比
        if (
            lmdb_img.shape == disk_img.shape
            and np.array_equal(lmdb_img, disk_img)
        ):
            results["matched"] += 1
        else:
            results["mismatched"] += 1
            diff = np.abs(lmdb_img.astype(int) - disk_img.astype(int))
            results["mismatch_details"].append(
                {
                    "file": str(img_path),
                    "lmdb_shape": lmdb_img.shape,
                    "disk_shape": disk_img.shape,
                    "max_diff": int(diff.max()),
                    "mean_diff": float(diff.mean()),
                }
            )
            LOGGER.warning(
                f"  ✗ 不一致: {img_path.name} "
                f"shape=({lmdb_img.shape} vs {disk_img.shape}) "
                f"max_diff={diff.max()}"
            )

        if (results["matched"] + results["mismatched"]) % 20 == 0:
            LOGGER.info(
                f"  进度: {results['matched'] + results['mismatched']}/{len(samples)}"
            )

    env.close()

    # 统计
    total_checked = results["matched"] + results["mismatched"]
    results["match_rate"] = results["matched"] / total_checked if total_checked > 0 else 0

    LOGGER.info("=" * 60)
    LOGGER.info(f"LMDB 一致性验证结果:")
    LOGGER.info(f"  采样:    {results['total_sampled']}")
    LOGGER.info(f"  一致:    {results['matched']}")
    LOGGER.info(f"  不一致:  {results['mismatched']}")
    LOGGER.info(f"  缺失:    {results['missing_in_lmdb']}")
    LOGGER.info(f"  匹配率:  {results['match_rate'] * 100:.1f}%")
    LOGGER.info("=" * 60)

    return results


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LMDB 数据集工具")
    sub = parser.add_subparsers(dest="command")

    # build
    p_build = sub.add_parser("build", help="创建 LMDB 数据集")
    p_build.add_argument("--image-dir", required=True, help="图像目录")
    p_build.add_argument("--output", required=True, help="LMDB 输出目录")
    p_build.add_argument("--map-size", type=int, default=65, help="mmap 大小 (GB)")

    # verify
    p_verify = sub.add_parser("verify", help="验证 LMDB 一致性")
    p_verify.add_argument("--image-dir", required=True, help="原始图像目录")
    p_verify.add_argument("--lmdb", required=True, help="LMDB 目录")
    p_verify.add_argument("--samples", type=int, default=100, help="采样数量")

    args = parser.parse_args()

    if args.command == "build":
        build_lmdb(args.image_dir, args.output, args.map_size)
    elif args.command == "verify":
        verify_lmdb_consistency(args.image_dir, args.lmdb, args.samples)
    else:
        parser.print_help()
