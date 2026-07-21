#!/usr/bin/env python3
"""
EXP01: FAIR1M Test 伪标签生成
- 使用 best_f1.pt 对 FAIR1M test 推理
- conf >= 0.90, NMS = 0.45
- 过滤掉 "other" 类（class 10）
- 输出 YOLO OBB 格式标签
"""

import os
import sys
from pathlib import Path

import torch
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm

# ── 路径配置 ──
PROJECT_ROOT = Path("/data/work1/panliang/2026/00_TZB_game/YOLOv11")
MODEL_PATH = PROJECT_ROOT / "runs/enhanced_m_finetune_v2/weights/best_f1.pt"
FAIR1M_TEST_DIR = Path("/data/work1/00_data/FAIR1M/FAIR1M1.0/test/images")
OUTPUT_LABEL_DIR = PROJECT_ROOT / "dataset_yolo/pseudo_fair1m_test/labels"
OUTPUT_IMAGE_DIR = PROJECT_ROOT / "dataset_yolo/pseudo_fair1m_test/images"

# ── 推理参数 ──
CONF_THRESHOLD = 0.90
NMS_IOU = 0.45
IMGSZ = 800
DEVICE = 0
OTHER_CLASS_ID = 10  # 过滤 "other" 类

def main():
    print("=" * 60)
    print("  EXP01: FAIR1M Test Pseudo Label Generation")
    print("=" * 60)
    print(f"  Model      : {MODEL_PATH}")
    print(f"  Test Images: {FAIR1M_TEST_DIR}")
    print(f"  Conf >= {CONF_THRESHOLD}, NMS={NMS_IOU}")
    print(f"  Filter     : exclude class {OTHER_CLASS_ID} (other)")
    print("=" * 60)

    # 加载模型
    model = YOLO(str(MODEL_PATH))
    model.to(f"cuda:{DEVICE}")

    # 扫描图片
    image_exts = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp"}
    image_files = sorted([
        f for f in FAIR1M_TEST_DIR.iterdir()
        if f.suffix.lower() in image_exts
    ])
    print(f"\n📁 Found {len(image_files)} images")

    # 创建输出目录
    OUTPUT_LABEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    # ── 批量推理 ──
    total_boxes = 0
    total_filtered_other = 0
    total_skipped = 0
    skipped_files = []
    confidences = []

    print(f"\n🔍 Running inference (conf={CONF_THRESHOLD}, imgsz={IMGSZ})...")
    results = model.predict(
        source=str(FAIR1M_TEST_DIR),
        conf=CONF_THRESHOLD,
        iou=NMS_IOU,
        imgsz=IMGSZ,
        device=DEVICE,
        stream=True,
        verbose=False,
    )

    for r in tqdm(results, total=len(image_files), desc="Generating pseudo labels"):
        img_path = Path(r.path)
        stem = img_path.stem

        # 图片尺寸（用于归一化）
        orig_h, orig_w = r.orig_shape[:2]

        if r.obb is None or r.obb.data is None or len(r.obb.data) == 0:
            total_skipped += 1
            skipped_files.append(stem)
            (OUTPUT_LABEL_DIR / f"{stem}.txt").write_text("")
            continue

        # OBB data 格式: [cx, cy, w, h, rad, conf, cls] (7 columns, absolute pixel coords)
        obb_data = r.obb.data.cpu().numpy()
        cls_ids = obb_data[:, 6].astype(int)
        confs = obb_data[:, 5]
        boxes = obb_data[:, :5]  # cx, cy, w, h, rad

        # 过滤 "other" 类
        mask_other = cls_ids == OTHER_CLASS_ID
        n_other = mask_other.sum()
        total_filtered_other += n_other

        keep_mask = ~mask_other
        cls_ids = cls_ids[keep_mask]
        confs = confs[keep_mask]
        boxes = boxes[keep_mask]

        if len(cls_ids) == 0:
            total_skipped += 1
            skipped_files.append(stem)
            (OUTPUT_LABEL_DIR / f"{stem}.txt").write_text("")
            continue

        # 统计
        total_boxes += len(cls_ids)
        confidences.extend(confs.tolist())

        # 写入 YOLO OBB 5-param 格式（归一化坐标）: cls cx cy w h rad
        lines = []
        for i in range(len(cls_ids)):
            cls_id = int(cls_ids[i])
            cx, cy, w, h, rad = boxes[i]
            # 归一化
            cx_norm = cx / orig_w
            cy_norm = cy / orig_h
            w_norm = w / orig_w
            h_norm = h / orig_h
            lines.append(f"{cls_id} {cx_norm:.6f} {cy_norm:.6f} {w_norm:.6f} {h_norm:.6f} {rad:.6f}")

        (OUTPUT_LABEL_DIR / f"{stem}.txt").write_text("\n".join(lines))

    # ── 统计报告 ──
    n_labeled = len(image_files) - total_skipped
    avg_conf = np.mean(confidences) if confidences else 0.0
    conf_std = np.std(confidences) if confidences else 0.0

    print("\n" + "=" * 60)
    print("  📊 Pseudo Label Statistics")
    print("=" * 60)
    print(f"  Total images       : {len(image_files)}")
    print(f"  With pseudo labels : {n_labeled} ({100*n_labeled/len(image_files):.1f}%)")
    print(f"  No labels (skipped): {total_skipped} ({100*total_skipped/len(image_files):.1f}%)")
    print(f"  Total boxes        : {total_boxes}")
    print(f"  Filtered 'other'   : {total_filtered_other}")
    print(f"  Avg confidence     : {avg_conf:.4f} ± {conf_std:.4f}")
    print(f"  Conf min / max     : {min(confidences):.4f} / {max(confidences):.4f}" if confidences else "  No predictions")
    print(f"  Labels saved to    : {OUTPUT_LABEL_DIR}")
    print("=" * 60)

    # 保存统计
    stats_path = OUTPUT_LABEL_DIR.parent / "pseudo_stats.txt"
    with open(stats_path, "w") as f:
        f.write(f"model: {MODEL_PATH}\n")
        f.write(f"conf_threshold: {CONF_THRESHOLD}\n")
        f.write(f"nms_iou: {NMS_IOU}\n")
        f.write(f"total_images: {len(image_files)}\n")
        f.write(f"labeled_images: {n_labeled}\n")
        f.write(f"total_boxes: {total_boxes}\n")
        f.write(f"filtered_other: {total_filtered_other}\n")
        f.write(f"avg_confidence: {avg_conf:.4f}\n")
        f.write(f"conf_std: {conf_std:.4f}\n")
        f.write(f"skipped_files: {len(skipped_files)}\n")
    print(f"\n📁 Stats saved to {stats_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
