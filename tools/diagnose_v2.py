#!/usr/bin/env python3
"""
诊断 v2：量化本地评测与官方差异的关键维度
1. ProbIoU vs Polygon IoU 对比
2. n/m 在不同 conf 下的 F1 表现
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
from competition_metrics import load_obb_labels


def polygon_iou_single(box1_xywhr, box2_xywhr):
    """shapely 多边形 IoU"""
    from shapely.geometry import Polygon
    def to_poly(xywhr):
        xyxyxyxy = xywhr2xyxyxyxy(xywhr.unsqueeze(0)).squeeze(0)
        pts = [(float(xyxyxyxy[i]), float(xyxyxyxy[i+1])) for i in range(0, 8, 2)]
        p = Polygon(pts)
        if not p.is_valid:
            p = p.buffer(0)
        return p
    try:
        p1 = to_poly(box1_xywhr)
        p2 = to_poly(box2_xywhr)
        inter = p1.intersection(p2).area
        union = p1.union(p2).area
        return inter / union if union > 1e-10 else 0.0
    except:
        return None


def compare_iou(data_dir, model_paths, num_pairs=500):
    """
    用 n 模型推理 test 集，对每对 GT-Pred 计算 ProbIoU 和 Polygon IoU，
    对比两种 IoU 在 0.3 阈值下的匹配差异。
    """
    print("=" * 70)
    print("  维度1: ProbIoU vs Polygon IoU (@0.3 阈值)")
    print("=" * 70)

    n_path = model_paths['YOLO11n']
    model = YOLO(str(n_path))
    img_dir = Path(data_dir) / 'images'
    lbl_dir = Path(data_dir) / 'labels'

    # 加载 GT（按 stem 索引）
    all_gts = {}
    for img_path in sorted(img_dir.glob('*.tif')):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        with Image.open(img_path) as im:
            w, h = im.size
        gt_bboxes, gt_classes = load_obb_labels(lbl_path, w, h)
        all_gts[img_path.stem] = (gt_bboxes, gt_classes)

    print(f"  GT 图片数: {len(all_gts)}")

    # 低 conf 推理（获取尽可能多的候选框）
    print("  推理中 (conf=0.01)...", end=" ", flush=True)
    results = model.predict(source=str(img_dir), imgsz=800, batch=16,
                           conf=0.01, iou=0.7, device=4,
                           verbose=False, stream=False)
    print(f"完成 ({len(results)} 张)")

    # 收集匹配对
    all_comparisons = []
    for result in results:
        stem = Path(result.path).stem
        gt_bboxes, gt_classes = all_gts.get(stem, (np.empty((0, 5)), []))
        M = len(gt_bboxes)
        if M == 0:
            continue
        if result.obb is None or len(result.obb.cls) == 0:
            continue

        pred_bboxes = result.obb.xywhr.cpu().numpy()  # (N, 5)
        pred_cls = result.obb.cls.cpu().numpy().astype(int)

        # ProbIoU 矩阵
        prob_iou = batch_probiou(
            torch.from_numpy(gt_bboxes).float(),
            torch.from_numpy(pred_bboxes).float(),
        ).cpu().numpy()

        # 找所有同类的 GT-Pred 对
        gt_cls_arr = np.array(gt_classes).reshape(-1, 1)
        pd_cls_arr = np.array(pred_cls).reshape(1, -1)
        same_cls = (gt_cls_arr == pd_cls_arr)

        for gi in range(M):
            for pi in range(len(pred_cls)):
                if not same_cls[gi, pi]:
                    continue
                p_val = prob_iou[gi, pi]
                if p_val < 0.05:  # 太低的不比较
                    continue
                poly_val = polygon_iou_single(
                    torch.from_numpy(gt_bboxes[gi]).float(),
                    torch.from_numpy(pred_bboxes[pi]).float(),
                )
                if poly_val is not None:
                    all_comparisons.append({
                        'probiou': float(p_val),
                        'polyiou': float(poly_val),
                        'diff': float(p_val - poly_val),
                    })
                if len(all_comparisons) >= num_pairs:
                    break
            if len(all_comparisons) >= num_pairs:
                break
        if len(all_comparisons) >= num_pairs:
            break

    if not all_comparisons:
        print("  ⚠️  无有效比较对！")
        return {}

    arr = np.array([(c['probiou'], c['polyiou'], c['diff']) for c in all_comparisons])
    prob, poly, diff = arr[:, 0], arr[:, 1], arr[:, 2]

    print(f"\n  📊 统计 ({len(all_comparisons)} 对):")
    print(f"  ProbIoU: {prob.mean():.4f} ± {prob.std():.4f}")
    print(f"  PolyIoU: {poly.mean():.4f} ± {poly.std():.4f}")
    print(f"  |Diff|:  mean={np.abs(diff).mean():.4f}, median={np.median(np.abs(diff)):.4f}, max={np.abs(diff).max():.4f}")
    print(f"  Bias (Prob - Poly): {diff.mean():+.4f}")

    # 🔥 关键分析：在 0.3 阈值附近的交叉
    # ProbIoU > 0.3 但 PolyIoU < 0.3 → 本地 TP，官方可能 FP
    false_tp = ((prob > 0.3) & (poly < 0.3)).sum()
    # ProbIoU < 0.3 但 PolyIoU > 0.3 → 本地 FP/FN，官方可能 TP
    false_fn = ((prob < 0.3) & (poly > 0.3)).sum()

    near_thresh = ((prob > 0.2) & (prob < 0.4)).sum()
    near_n = (np.abs(diff) > 0.1) & ((prob > 0.2) & (prob < 0.4))

    print(f"\n  🔥 IoU=0.3 阈值交叉分析:")
    print(f"  总比较对数: {len(all_comparisons)}")
    print(f"  ProbIoU > 0.3 但 PolyIoU < 0.3 (假阳性 TP): {false_tp} ({false_tp/len(all_comparisons)*100:.1f}%)")
    print(f"  ProbIoU < 0.3 但 PolyIoU > 0.3 (假阴性 FN): {false_fn} ({false_fn/len(all_comparisons)*100:.1f}%)")
    print(f"  阈值附近对 (ProbIoU 0.2-0.4): {near_thresh}")
    print(f"  其中差异 >0.1 的: {near_n.sum()} ({near_n.sum()/max(near_thresh,1)*100:.1f}%)")

    # 按 ProbIoU 区间分析
    bins = [(0.05, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.6), (0.6, 1.0)]
    print(f"\n  📐 按 ProbIoU 区间:")
    for lo, hi in bins:
        mask = (prob >= lo) & (prob < hi)
        n = mask.sum()
        if n > 0:
            print(f"  [{lo:.1f},{hi:.1f}): n={n:4d}, mean|diff|={np.abs(diff[mask]).mean():.4f}, "
                  f"mean probiou={prob[mask].mean():.3f}, mean polyiou={poly[mask].mean():.3f}")

    return {
        'num_pairs': len(all_comparisons),
        'false_tp_rate': float(false_tp / len(all_comparisons)),
        'false_fn_rate': float(false_fn / len(all_comparisons)),
        'mean_abs_diff': float(np.abs(diff).mean()),
        'bias': float(diff.mean()),
    }


def conf_sensitivity(model_path, data_dir, label, device=4):
    """快速 conf 敏感性分析（单次低conf推理+多次重新匹配）"""
    print(f"\n  ── {label} ──")
    from competition_metrics import CompetitionEvaluator

    evaluator = CompetitionEvaluator(
        model_path=str(model_path), data_dir=str(data_dir),
        imgsz=800, batch=16, device=str(device),
    )
    image_paths = evaluator.get_image_list()
    all_gts = evaluator._load_all_gt(image_paths)

    print(f"    推理 (conf=0.01)...", end=" ", flush=True)
    t0 = time.time()
    results, _ = evaluator._predict(conf=0.01, nms_iou=0.7)
    print(f"{time.time()-t0:.1f}s")

    conf_range = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    best_f1, best_conf = 0, 0.25

    print(f"     {'Conf':<8s} {'TP':>6s} {'FP':>6s} {'FN':>6s} {'P':>8s} {'R':>8s} {'F1':>8s}")
    print(f"     {'-'*8} {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8}")

    for conf in conf_range:
        match = evaluator._match_all(results, all_gts, conf_filter=conf)
        m = evaluator.competition.compute_metrics(match['tp'], match['fp'], match['fn'])
        marker = ' ⭐' if m['f1'] > best_f1 else ''
        if m['f1'] > best_f1:
            best_f1, best_conf = m['f1'], conf
        print(f"     {conf:<8.2f} {m['tp']:>6d} {m['fp']:>6d} {m['fn']:>6d} "
              f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f}{marker}")

    print(f"     🏆 Best: conf={best_conf:.2f}, F1={best_f1:.4f}")
    return best_conf, best_f1


def main():
    data_dir = str(PROJECT_ROOT / 'dataset_yolo' / 'test')
    model_paths = {
        'YOLO11n': PROJECT_ROOT / 'runs/exp6_ep75/weights/best.pt',
        'YOLO11m': PROJECT_ROOT / 'runs/enhanced_m_1500ep/weights/best_f1.pt',
    }

    # 验证模型存在
    for name, path in model_paths.items():
        if not path.exists():
            print(f"❌ 模型不存在: {path}")
            return

    results = {}

    # 维度1: ProbIoU vs Polygon IoU
    results['iou_compare'] = compare_iou(data_dir, model_paths, num_pairs=800)

    # 维度2: Conf 敏感性 (n + m)
    print("\n" + "=" * 70)
    print("  维度2: Confidence 阈值敏感性 (n vs m)")
    print("=" * 70)
    for name, path in model_paths.items():
        best_c, best_f = conf_sensitivity(path, data_dir, name)
        results[f'{name}_best_conf'] = best_c
        results[f'{name}_best_f1'] = best_f

    # 保存
    out = PROJECT_ROOT / 'runs' / 'diagnostic_v2_results.json'
    with open(out, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n📁 结果: {out}")


if __name__ == '__main__':
    main()
