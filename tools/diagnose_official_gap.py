#!/usr/bin/env python3
"""
诊断脚本：分析本地评测与官方平台差异的可能原因

分析维度：
1. ProbIoU vs Polygon IoU 差异量化
2. n/m 模型预测分布对比
3. 不同 conf 阈值下的指标变化
"""
import sys, json, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'ultralytics_src'))
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from ultralytics.utils.metrics import batch_probiou
from ultralytics.utils.ops import xywhr2xyxyxyxy
from competition_metrics import load_obb_labels, CompetitionEvaluator


def polygon_iou(box1_xywhr, box2_xywhr):
    """
    使用 shapely 计算旋转框的真实多边形 IoU。

    将 xywhr 转换为四边形四个角点，然后计算多边形交集/并集面积。
    """
    try:
        from shapely.geometry import Polygon
    except ImportError:
        print("⚠️  shapely 未安装，使用近似方法")
        return None

    def to_polygon(xywhr):
        """(5,) tensor → shapely Polygon"""
        xyxyxyxy = xywhr2xyxyxyxy(xywhr.unsqueeze(0)).squeeze(0)
        corners = [(float(xyxyxyxy[i]), float(xyxyxyxy[i+1])) for i in range(0, 8, 2)]
        return Polygon(corners)

    try:
        p1 = to_polygon(box1_xywhr)
        p2 = to_polygon(box2_xywhr)
        if not p1.is_valid:
            p1 = p1.buffer(0)
        if not p2.is_valid:
            p2 = p2.buffer(0)
        inter = p1.intersection(p2).area
        union = p1.union(p2).area
        if union < 1e-10:
            return 0.0
        return inter / union
    except Exception:
        return None


def load_gt_labels(img_dir, lbl_dir):
    """加载所有 GT 标注"""
    all_gts = {}
    for img_path in sorted(Path(img_dir).glob('*.tif')):
        lbl_path = Path(lbl_dir) / f"{img_path.stem}.txt"
        with Image.open(img_path) as im:
            w, h = im.size
        gt_bboxes, gt_classes = load_obb_labels(lbl_path, w, h)
        all_gts[img_path.stem] = (gt_bboxes, gt_classes)
    return all_gts


def compare_iou_methods(model_path, data_dir, num_samples=100):
    """
    在同一个模型的预测结果上，对比 ProbIoU 和 Polygon IoU 的差异。
    """
    print("=" * 70)
    print("  维度1: ProbIoU vs Polygon IoU 差异量化")
    print("=" * 70)

    model = YOLO(str(model_path))
    img_dir = Path(data_dir) / 'images'
    lbl_dir = Path(data_dir) / 'labels'

    all_gts = load_gt_labels(img_dir, lbl_dir)
    print(f"  加载 {len(all_gts)} 张图片的 GT")

    # 推理
    results = model.predict(source=str(img_dir), imgsz=800, batch=16, conf=0.01, iou=0.7,
                           device=0, verbose=False, stream=False)

    diffs = []
    total_pairs = 0
    probiou_vals = []
    polyiou_vals = []

    for result in results:
        stem = Path(result.path).stem
        gt_bboxes, gt_classes = all_gts.get(stem, (np.empty((0, 5)), []))

        if result.obb is None or len(result.obb.cls) == 0:
            continue
        pred_bboxes = result.obb.xywhr.cpu().numpy()
        pred_cls = result.obb.cls.cpu().numpy().astype(int)

        M, N = len(gt_bboxes), len(pred_bboxes)
        if M == 0 or N == 0:
            continue

        # ProbIoU
        p_iou = batch_probiou(
            torch.from_numpy(gt_bboxes).float(),
            torch.from_numpy(pred_bboxes).float(),
        ).cpu().numpy()

        # 对每个 GT-Pred 对采样（取 probiou > 0.1 的对）
        gt_cls_arr = np.array(gt_classes).reshape(-1, 1)
        pd_cls_arr = np.array(pred_cls).reshape(1, -1)
        valid = (p_iou > 0.1) & (gt_cls_arr == pd_cls_arr)
        rows, cols = np.where(valid)

        sample_count = 0
        for gi, pi in zip(rows, cols):
            if sample_count >= num_samples:
                break
            prob_val = p_iou[gi, pi]
            poly_val = polygon_iou(
                torch.from_numpy(gt_bboxes[gi]).float(),
                torch.from_numpy(pred_bboxes[pi]).float(),
            )
            if poly_val is not None:
                diffs.append(abs(prob_val - poly_val))
                probiou_vals.append(prob_val)
                polyiou_vals.append(poly_val)
                total_pairs += 1
                sample_count += 1
        if sample_count >= num_samples:
            break

    if diffs:
        diffs = np.array(diffs)
        probiou_vals = np.array(probiou_vals)
        polyiou_vals = np.array(polyiou_vals)

        print(f"\n  📊 统计 ({total_pairs} 对 GT-Pred):")
        print(f"  ProbIoU 均值: {probiou_vals.mean():.4f} ± {probiou_vals.std():.4f}")
        print(f"  PolyIoU 均值: {polyiou_vals.mean():.4f} ± {polyiou_vals.std():.4f}")
        print(f"  绝对差异 (|ProbIoU - PolyIoU|):")
        print(f"    均值: {diffs.mean():.4f}")
        print(f"    中位数: {np.median(diffs):.4f}")
        print(f"    最大值: {diffs.max():.4f}")
        print(f"    <0.05: {(diffs < 0.05).mean()*100:.1f}%")
        print(f"    <0.10: {(diffs < 0.10).mean()*100:.1f}%")
        print(f"    >0.20: {(diffs > 0.20).mean()*100:.1f}%")

        # 偏差方向
        bias = (probiou_vals - polyiou_vals).mean()
        print(f"\n  ProbIoU 偏差方向: {bias:+.4f} (正=ProbIoU偏高, 负=ProbIoU偏低)")

        # 按 IoU 区间分析
        bins = [(0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0)]
        for lo, hi in bins:
            mask = (polyiou_vals >= lo) & (polyiou_vals < hi)
            if mask.sum() > 0:
                avg_diff = np.abs(probiou_vals[mask] - polyiou_vals[mask]).mean()
                print(f"  PolyIoU [{lo:.1f}, {hi:.1f}): n={mask.sum():4d}, 平均差异={avg_diff:.4f}")

        result = {
            'mean_abs_diff': float(diffs.mean()),
            'median_abs_diff': float(np.median(diffs)),
            'max_diff': float(diffs.max()),
            'probiou_bias': float(bias),
            'num_pairs': total_pairs,
        }
    else:
        print("  ⚠️  无法计算 (无有效 GT-Pred 对)")
        result = {'error': 'no_valid_pairs'}

    print()
    return result


def analyze_predictions(model_paths: dict, data_dir: str):
    """分析不同模型的预测分布"""
    print("=" * 70)
    print("  维度2: n/m 模型预测分布对比")
    print("=" * 70)

    img_dir = Path(data_dir) / 'images'
    num_images = len(list(img_dir.glob('*.tif')))
    print(f"  测试集图片数: {num_images}")

    for name, path in model_paths.items():
        print(f"\n  ── {name} ──")
        model = YOLO(str(path))

        # 低 conf 推理获取原始预测分布
        results = model.predict(source=str(img_dir), imgsz=800, batch=16,
                               conf=0.01, iou=0.7, device=0,
                               verbose=False, stream=False)

        all_confs = []
        all_cls = []
        boxes_per_image = []
        empty_images = 0

        for r in results:
            if r.obb is None or len(r.obb.cls) == 0:
                boxes_per_image.append(0)
                empty_images += 1
                continue
            n = len(r.obb.cls)
            boxes_per_image.append(n)
            all_confs.extend(r.obb.conf.cpu().numpy().tolist())
            all_cls.extend(r.obb.cls.cpu().numpy().astype(int).tolist())

        confs = np.array(all_confs)
        boxes = np.array(boxes_per_image)
        classes = np.array(all_cls)

        print(f"  总预测框数 (conf≥0.01): {len(confs)}")
        print(f"  平均每图: {boxes.mean():.1f} ± {boxes.std():.1f}")
        print(f"  空预测图片: {empty_images}/{num_images} ({empty_images/num_images*100:.1f}%)")
        print(f"  置信度分布: min={confs.min():.4f}, Q25={np.percentile(confs,25):.4f}, "
              f"median={np.median(confs):.4f}, Q75={np.percentile(confs,75):.4f}, max={confs.max():.4f}")

        # 不同 conf 过滤后的预测框数
        for thresh in [0.1, 0.25, 0.5, 0.7]:
            n_keep = (confs >= thresh).sum()
            n_empty = (boxes == 0).sum()  # 原本就空的
            print(f"  conf≥{thresh:.2f}: {n_keep} 框, {n_empty} 张空图")

        # 类别分布
        if len(classes) > 0:
            cls_counts = np.bincount(classes, minlength=10)
            model_obj = model
            names = model_obj.names if hasattr(model_obj, 'names') else {}
            print(f"  类别分布 (conf≥0.01):")
            for c in range(10):
                name = names.get(c, f'cls_{c}')
                print(f"    {name:<20s}: {cls_counts[c]:>6d}")

    print()


def analyze_conf_sensitivity(model_path, data_dir, label):
    """分析不同 conf 阈值对 Competition F1 的影响"""
    print(f"  ── {label} ──")

    evaluator = CompetitionEvaluator(
        model_path=str(model_path),
        data_dir=str(data_dir),
        imgsz=800, batch=16, device='0',
    )

    # 低 conf 推理一次
    image_paths = evaluator.get_image_list()
    all_gts = evaluator._load_all_gt(image_paths)

    print("     低阈值推理 (conf=0.01)...", end=" ", flush=True)
    results, _ = evaluator._predict(conf=0.01, nms_iou=0.7)
    print("完成")

    # 在不同 conf 阈值下重新匹配
    conf_range = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]
    print(f"     {'Conf':<8s} {'TP':>6s} {'FP':>6s} {'FN':>6s} {'P':>8s} {'R':>8s} {'F1':>8s}")
    print(f"     {'-'*8} {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8}")

    for conf in conf_range:
        match = evaluator._match_all(results, all_gts, conf_filter=conf)
        m = evaluator.competition.compute_metrics(match['tp'], match['fp'], match['fn'])
        print(f"     {conf:<8.2f} {m['tp']:>6d} {m['fp']:>6d} {m['fn']:>6d} "
              f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f}")

    # 用默认参数完整评估
    print(f"\n     ── 默认参数 (conf=0.25, nms=0.7) ──")
    result = evaluator.evaluate(conf=0.25, nms_iou=0.7, verbose=False)
    m = result['overall']
    print(f"     TP={m['tp']}, FP={m['fp']}, FN={m['fn']}")
    print(f"     P={m['precision']:.4f}, R={m['recall']:.4f}, F1={m['f1']:.4f}")

    # 搜索最佳参数
    print(f"\n     ── 最佳参数搜索 ──")
    best_conf, best_f1, _ = evaluator.search_confidence(verbose=False)
    best_nms, best_f1_nms, _ = evaluator.search_nms(best_conf=best_conf, verbose=False)
    best_result = evaluator.evaluate(conf=best_conf, nms_iou=best_nms, verbose=False)
    print(f"     Best: conf={best_conf:.2f}, nms={best_nms:.2f}, F1={best_result['overall']['f1']:.4f}")
    print()


def main():
    data_dir = str(PROJECT_ROOT / 'dataset_yolo' / 'test')

    model_paths = {
        'YOLO11n': PROJECT_ROOT / 'runs/exp6_ep75/weights/best.pt',
        'YOLO11m': PROJECT_ROOT / 'runs/enhanced_m_1500ep/weights/best_f1.pt',
    }

    results = {}

    # 维度1: ProbIoU vs Polygon IoU
    n_path = model_paths['YOLO11n']
    if n_path.exists():
        results['iou_comparison'] = compare_iou_methods(n_path, data_dir, num_samples=200)
    else:
        print(f"⚠️  模型不存在: {n_path}")

    # 维度2: 预测分布对比
    analyze_predictions(model_paths, data_dir)

    # 维度3: conf 敏感性
    print("=" * 70)
    print("  维度3: Confidence 阈值敏感性分析")
    print("=" * 70)
    for name, path in model_paths.items():
        if path.exists():
            analyze_conf_sensitivity(path, data_dir, name)

    # 保存结果
    output_path = PROJECT_ROOT / 'runs' / 'diagnostic_results.json'
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"📁 结果保存至 {output_path}")


if __name__ == '__main__':
    main()
