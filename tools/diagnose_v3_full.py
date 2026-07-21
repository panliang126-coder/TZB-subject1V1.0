#!/usr/bin/env python3
"""
诊断 v3：完整官方评测一致性验证
=================================
覆盖:
1. NMS 0.45 vs 0.7 对 F1 的影响
2. m/l 模型的 ProbIoU vs Polygon IoU 对比
3. 全部模型 Prediction 分布统计
4. conf 敏感性分析 (n/s/m/l)
5. Domain Shift 鲁棒性测试 (明亮度/噪声/HSV)

用法:
    python tools/diagnose_v3_full.py --models n s m l  # 指定模型
    python tools/diagnose_v3_full.py --models n         # 快速测试 n
"""
import sys, json, time, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'ultralytics_src'))
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from ultralytics.utils.metrics import batch_probiou
from ultralytics.utils.ops import xywhr2xyxyxyxy
from competition_metrics import load_obb_labels, CompetitionEvaluator


# ═══════════════════════════════════════════════════════════════
# 模型路径注册
# ═══════════════════════════════════════════════════════════════

MODEL_PATHS = {
    'n': PROJECT_ROOT / 'runs/exp6_ep75/weights/best.pt',
    's': PROJECT_ROOT / 'runs/enhanced_s_1500ep/weights/best_f1.pt',
    'm': PROJECT_ROOT / 'runs/enhanced_m_1500ep/weights/best_f1.pt',
    'l': PROJECT_ROOT / 'runs/enhanced_l_1500ep/weights/best_f1.pt',
}

DATA_DIR = str(PROJECT_ROOT / 'dataset_yolo' / 'test')


# ═══════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════

def polygon_iou_single(box1_xywhr, box2_xywhr):
    """shapely 多边形 IoU"""
    from shapely.geometry import Polygon
    def to_poly(xywhr):
        xyxyxyxy = xywhr2xyxyxyxy(xywhr.unsqueeze(0)).squeeze(0)
        pts = [(float(xyxyxyxy[i]), float(xyxyxyxy[i+1])) for i in range(0, 8, 2)]
        p = Polygon(pts)
        return p.buffer(0) if not p.is_valid else p
    try:
        p1, p2 = to_poly(box1_xywhr), to_poly(box2_xywhr)
        inter = p1.intersection(p2).area
        union = p1.union(p2).area
        return inter / union if union > 1e-10 else 0.0
    except:
        return None


def quick_f1(model, conf, nms_iou, device=4):
    """快速计算 Competition F1"""
    evaluator = CompetitionEvaluator(
        model_path=str(model), data_dir=DATA_DIR,
        imgsz=800, batch=16, device=str(device),
    )
    image_paths = evaluator.get_image_list()
    all_gts = evaluator._load_all_gt(image_paths)
    results, _ = evaluator._predict(conf=conf, nms_iou=nms_iou)
    match = evaluator._match_all(results, all_gts)
    m = evaluator.competition.compute_metrics(match['tp'], match['fp'], match['fn'])
    return m, match


# ═══════════════════════════════════════════════════════════════
# 实验 1: NMS 0.45 vs 0.7 对比 (🔥 新发现的核心差异)
# ═══════════════════════════════════════════════════════════════

def experiment_nms_comparison(models_to_test):
    """
    run.py 中 NMS=0.45，但本地 competition_metrics.py 默认 NMS=0.7。
    量化 NMS 差异对 F1 的影响。
    """
    print("\n" + "=" * 75)
    print("  实验 1: NMS IoU 阈值差异 (0.45 官方 vs 0.70 本地)")
    print("=" * 75)
    print(f"  官方 run.py: NMS=0.45, conf=0.25")
    print(f"  本地评测:   NMS=0.70, conf=0.25")
    print()

    results = {}
    for name in models_to_test:
        model_path = MODEL_PATHS[name]
        if not model_path.exists():
            print(f"  ⚠️  模型不存在: {model_path}")
            continue

        nms_configs = [
            (0.45, 0.25, '官方 run.py 参数'),
            (0.70, 0.25, '本地默认参数'),
            (0.45, 0.40, '官方 NMS + 最佳 conf'),
            (0.70, 0.40, '本地 NMS + 最佳 conf'),
        ]

        print(f"  ── YOLO11{name} ({model_path.name}) ──")
        print(f"  {'NMS':<6s} {'Conf':<6s} {'TP':>7s} {'FP':>7s} {'FN':>7s} {'P':>8s} {'R':>8s} {'F1':>8s}  {'备注'}")
        print(f"  {'-'*6} {'-'*6} {'-'*7} {'-'*7} {'-'*7} {'-'*8} {'-'*8} {'-'*8}  {'-'*20}")

        model_results = {}
        for nms, conf, note in nms_configs:
            m, _ = quick_f1(model_path, conf, nms)
            print(f"  {nms:<6.2f} {conf:<6.2f} {m['tp']:>7d} {m['fp']:>7d} {m['fn']:>7d} "
                  f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f}  {note}")
            model_results[f'nms{nms}_conf{conf}'] = m

        if model_results:
            # 对比 NMS 差异
            f1_nms07 = model_results.get('nms0.7_conf0.25', {}).get('f1', 0)
            f1_nms045 = model_results.get('nms0.45_conf0.25', {}).get('f1', 0)
            if f1_nms07 > 0:
                delta = f1_nms045 - f1_nms07
                print(f"  >>> 相同 conf=0.25 下 NMS 0.45→0.7: ΔF1={delta:+.4f}")
            results[name] = model_results
        print()

    return results


# ═══════════════════════════════════════════════════════════════
# 实验 2: ProbIoU vs Polygon IoU 对比 (扩展到 m 模型)
# ═══════════════════════════════════════════════════════════════

def experiment_iou_comparison(model_name='m', num_pairs=1000):
    """对指定模型做 ProbIoU vs Polygon IoU 量化对比"""
    print("\n" + "=" * 75)
    print(f"  实验 2: ProbIoU vs Polygon IoU (YOLO11{model_name}, {num_pairs}+ 对)")
    print("=" * 75)

    model_path = MODEL_PATHS[model_name]
    if not model_path.exists():
        print(f"  ❌ 模型不存在: {model_path}")
        return {}

    model = YOLO(str(model_path))
    img_dir = Path(DATA_DIR) / 'images'
    lbl_dir = Path(DATA_DIR) / 'labels'

    print(f"  加载 GT 标注...")
    all_gts = {}
    img_paths = sorted(img_dir.glob('*.tif'))
    for img_path in img_paths:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        with Image.open(img_path) as im:
            w, h = im.size
        gt_bboxes, gt_classes = load_obb_labels(lbl_path, w, h)
        all_gts[img_path.stem] = (gt_bboxes, gt_classes)
    print(f"  GT 图片数: {len(all_gts)}")

    print("  推理中 (conf=0.01)...", end=" ", flush=True)
    t0 = time.time()
    results = model.predict(
        source=str(img_dir), imgsz=800, batch=16,
        conf=0.01, iou=0.7, device=4,
        verbose=False, stream=False,
    )
    print(f"完成 ({time.time()-t0:.1f}s)")

    # 收集同类 GT-Pred 对
    all_comparisons = []
    empty_count = 0
    for result in results:
        stem = Path(result.path).stem
        gt_bboxes, gt_classes = all_gts.get(stem, (np.empty((0, 5)), []))
        M = len(gt_classes)
        if M == 0:
            empty_count += 1
            continue
        if result.obb is None or len(result.obb.cls) == 0:
            empty_count += 1
            continue

        pred_bboxes = result.obb.xywhr.cpu().numpy()
        pred_cls = result.obb.cls.cpu().numpy().astype(int)
        N = len(pred_cls)

        # ProbIoU 矩阵
        prob_iou = batch_probiou(
            torch.from_numpy(gt_bboxes).float(),
            torch.from_numpy(pred_bboxes).float(),
        ).cpu().numpy()

        gt_cls_arr = np.array(gt_classes).reshape(-1, 1)
        pd_cls_arr = np.array(pred_cls).reshape(1, -1)
        same_cls = (gt_cls_arr == pd_cls_arr)

        for gi in range(M):
            for pi in range(N):
                if not same_cls[gi, pi]:
                    continue
                p_val = prob_iou[gi, pi]
                if p_val < 0.05:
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
        print("  ⚠️  无有效比较对!")
        return {}

    arr = np.array([(c['probiou'], c['polyiou'], c['diff']) for c in all_comparisons])
    prob, poly, diff = arr[:, 0], arr[:, 1], arr[:, 2]

    print(f"\n  📊 统计 ({len(all_comparisons)} 对 GT-Pred):")
    print(f"  ProbIoU 均值: {prob.mean():.4f} ± {prob.std():.4f}")
    print(f"  PolyIoU 均值: {poly.mean():.4f} ± {poly.std():.4f}")
    print(f"  |Diff| 均值:   {np.abs(diff).mean():.4f}")
    print(f"  |Diff| 中位数: {np.median(np.abs(diff)):.4f}")
    print(f"  |Diff| 最大值: {np.abs(diff).max():.4f}")
    print(f"  Bias (Prob-Poly): {diff.mean():+.4f}")

    # 0.3 阈值交叉
    false_tp = ((prob > 0.3) & (poly < 0.3)).sum()
    false_fn = ((prob < 0.3) & (poly > 0.3)).sum()
    print(f"\n  🔥 IoU=0.3 阈值交叉:")
    print(f"  ProbIoU>0.3 但 PolyIoU<0.3 (假 TP): {false_tp} ({false_tp/len(all_comparisons)*100:.1f}%)")
    print(f"  ProbIoU<0.3 但 PolyIoU>0.3 (假 FN): {false_fn} ({false_fn/len(all_comparisons)*100:.1f}%)")

    # 按区间分析
    bins = [(0.05, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.6), (0.6, 1.0)]
    print(f"\n  📐 按 ProbIoU 区间:")
    bin_stats = {}
    for lo, hi in bins:
        mask = (prob >= lo) & (prob < hi)
        n = mask.sum()
        if n > 0:
            s = f"  [{lo:.1f},{hi:.1f}): n={n:4d}, mean|diff|={np.abs(diff[mask]).mean():.4f}, prob={prob[mask].mean():.3f}, poly={poly[mask].mean():.3f}"
            print(s)
            bin_stats[f'{lo}-{hi}'] = {
                'n': int(n), 'mean_abs_diff': float(np.abs(diff[mask]).mean()),
                'mean_probiou': float(prob[mask].mean()), 'mean_polyiou': float(poly[mask].mean()),
            }

    return {
        'model': model_name,
        'num_pairs': len(all_comparisons),
        'mean_abs_diff': float(np.abs(diff).mean()),
        'median_abs_diff': float(np.median(np.abs(diff))),
        'bias': float(diff.mean()),
        'false_tp_count': int(false_tp),
        'false_tp_rate': float(false_tp / len(all_comparisons)),
        'false_fn_count': int(false_fn),
        'false_fn_rate': float(false_fn / len(all_comparisons)),
        'bin_stats': bin_stats,
    }


# ═══════════════════════════════════════════════════════════════
# 实验 3: 全模型 Prediction 分布统计
# ═══════════════════════════════════════════════════════════════

def experiment_pred_distribution(models_to_test):
    """统计所有模型的预测分布"""
    print("\n" + "=" * 75)
    print("  实验 3: 全模型 Prediction 分布统计")
    print("=" * 75)

    img_dir = Path(DATA_DIR) / 'images'
    num_images = len(list(img_dir.glob('*.tif')))
    print(f"  测试集图片数: {num_images}")

    dist_results = {}
    for name in models_to_test:
        model_path = MODEL_PATHS[name]
        if not model_path.exists():
            print(f"\n  ⚠️  模型不存在: {model_path}")
            continue

        print(f"\n  ── YOLO11{name} ({model_path.name}) ──")
        model = YOLO(str(model_path))

        # 用 run.py 的 NMS=0.45 参数 和 本地 NMS=0.7 各推理一次
        for tag, conf, nms in [('官方参数', 0.25, 0.45), ('本地参数', 0.01, 0.7)]:
            preds = model.predict(
                source=str(img_dir), imgsz=800, batch=16,
                conf=conf, iou=nms, device=4,
                verbose=False, stream=False,
            )

            all_confs = []
            all_cls = []
            boxes_per_image = []
            empty_images = 0

            for r in preds:
                if r.obb is None or len(r.obb.cls) == 0:
                    boxes_per_image.append(0)
                    empty_images += 1
                else:
                    boxes_per_image.append(len(r.obb.cls))
                    all_confs.extend(r.obb.conf.cpu().numpy().tolist())
                    all_cls.extend(r.obb.cls.cpu().numpy().astype(int).tolist())

            confs = np.array(all_confs)
            boxes = np.array(boxes_per_image)
            classes = np.array(all_cls) if all_cls else np.array([])

            print(f"\n    [{tag}] conf={conf}, NMS={nms}:")
            print(f"    总预测框: {len(confs)}")
            print(f"    平均每图: {boxes.mean():.1f} ± {boxes.std():.1f}")
            print(f"    空预测图: {empty_images}/{num_images}")
            if len(confs) > 0:
                print(f"    置信度: min={confs.min():.4f}, Q25={np.percentile(confs,25):.4f}, "
                      f"median={np.median(confs):.4f}, Q75={np.percentile(confs,75):.4f}, max={confs.max():.4f}")
                # 不同 conf 保留率
                for thresh in [0.05, 0.10, 0.25, 0.50, 0.70]:
                    n_keep = (confs >= thresh).sum()
                    print(f"    conf≥{thresh:.2f}: {n_keep} 框 ({n_keep/max(len(confs),1)*100:.1f}%)")

                # 类别分布
                if len(classes) > 0:
                    try:
                        model_obj = model
                        names = model_obj.names if hasattr(model_obj, 'names') else {}
                    except:
                        names = {}
                    cls_counts = np.bincount(classes, minlength=10)
                    print(f"    类别分布 Top5:")
                    sorted_cls = sorted(enumerate(cls_counts), key=lambda x: -x[1])
                    for c, cnt in sorted_cls[:5]:
                        cls_name = names.get(c, f'cls_{c}')
                        print(f"      {cls_name:<20s}: {cnt:>6d}")

            dist_results[f'{name}_{tag}'] = {
                'total_boxes': int(len(confs)),
                'avg_per_image': float(boxes.mean()),
                'std_per_image': float(boxes.std()),
                'empty_images': empty_images,
                'conf_median': float(np.median(confs)) if len(confs) > 0 else 0,
                'conf_q25': float(np.percentile(confs, 25)) if len(confs) > 0 else 0,
                'conf_q75': float(np.percentile(confs, 75)) if len(confs) > 0 else 0,
            }

    return dist_results


# ═══════════════════════════════════════════════════════════════
# 实验 4: Domain Shift 鲁棒性测试
# ═══════════════════════════════════════════════════════════════

def experiment_domain_shift(models_to_test, num_images=50):
    """对随机采样的图片施加变换，测试 recall 下降"""
    print("\n" + "=" * 75)
    print("  实验 4: Domain Shift 鲁棒性测试")
    print("=" * 75)

    img_dir = Path(DATA_DIR) / 'images'
    lbl_dir = Path(DATA_DIR) / 'labels'
    all_imgs = sorted(img_dir.glob('*.tif'))

    # 随机选 num_images 张
    rng = np.random.RandomState(42)
    selected = rng.choice(all_imgs, min(num_images, len(all_imgs)), replace=False)
    print(f"  随机采样 {len(selected)} 张图片")

    # 准备图片和 GT
    test_cases = {}
    for img_path in selected:
        gt_path = lbl_dir / f"{img_path.stem}.txt"
        with Image.open(img_path) as im:
            w, h = im.size
        gt_bboxes, gt_classes = load_obb_labels(gt_path, w, h)
        if len(gt_classes) == 0:
            continue
        img = np.array(Image.open(img_path).convert('RGB'))
        test_cases[img_path.stem] = {
            'img_orig': img,
            'gt_bboxes': gt_bboxes,
            'gt_classes': gt_classes,
            'w': w, 'h': h,
        }

    # 变换定义
    transforms = {
        'original': lambda x: x,
        'brightness_1.5': lambda x: np.clip(x * 1.5, 0, 255).astype(np.uint8),
        'brightness_0.5': lambda x: np.clip(x * 0.5, 0, 255).astype(np.uint8),
        'contrast_low': lambda x: np.clip((x.astype(float) - 128) * 0.5 + 128, 0, 255).astype(np.uint8),
        'gaussian_noise': lambda x: np.clip(x.astype(float) + np.random.randn(*x.shape) * 25, 0, 255).astype(np.uint8),
        'jpeg_compression': lambda x: _jpeg_compress(x, 30),
    }

    results = {}
    for name in models_to_test:
        model_path = MODEL_PATHS[name]
        if not model_path.exists():
            continue

        print(f"\n  ── YOLO11{name} ──")
        model = YOLO(str(model_path))

        model_results = {}
        for tf_name, tf_func in transforms.items():
            # 构造变换后的图片并保存为临时文件
            import tempfile, os
            tmp_dir = tempfile.mkdtemp()
            tmp_images = []
            for stem, case in test_cases.items():
                img_tf = tf_func(case['img_orig'])
                tmp_path = os.path.join(tmp_dir, f"{stem}.jpg")
                Image.fromarray(img_tf).save(tmp_path)
                tmp_images.append((tmp_path, stem, case))

            # 推理
            results_list = model.predict(
                source=[p for p, _, _ in tmp_images], imgsz=800, batch=16,
                conf=0.25, iou=0.45, device=4,
                verbose=False, stream=False,
            )

            # 匹配
            all_tp, all_fp, all_fn = 0, 0, 0
            for result, (_, stem, case) in zip(results_list, tmp_images):
                gt_bboxes = case['gt_bboxes']
                gt_classes = case['gt_classes']
                M = len(gt_classes)
                if M == 0:
                    continue
                if result.obb is None or len(result.obb.cls) == 0:
                    all_fn += M
                    continue
                pred_bboxes = result.obb.xywhr.cpu().numpy()
                pred_cls = result.obb.cls.cpu().numpy().astype(int)

                # ProbIoU 匹配
                prob_iou = batch_probiou(
                    torch.from_numpy(gt_bboxes).float(),
                    torch.from_numpy(pred_bboxes).float(),
                ).cpu().numpy()

                tp, fp, fn = _greedy_match(prob_iou, gt_classes, pred_cls)
                all_tp += tp; all_fp += fp; all_fn += fn

            total_gt = all_tp + all_fn
            p = all_tp / max(all_tp + all_fp, 1)
            r = all_tp / max(all_tp + all_fn, 1)
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
            model_results[tf_name] = {'tp': all_tp, 'fp': all_fp, 'fn': all_fn, 'p': p, 'r': r, 'f1': f1}

            import shutil
            shutil.rmtree(tmp_dir)

        ref_f1 = model_results.get('original', {}).get('f1', 1.0)
        print(f"  {'变换':<22s} {'TP':>6s} {'FP':>6s} {'FN':>6s} {'P':>8s} {'R':>8s} {'F1':>8s} {'ΔF1':>8s}")
        print(f"  {'-'*22} {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
        for tf_name in ['original', 'brightness_1.5', 'brightness_0.5', 'contrast_low', 'gaussian_noise', 'jpeg_compression']:
            if tf_name in model_results:
                m = model_results[tf_name]
                delta = m['f1'] - ref_f1 if tf_name != 'original' else 0
                print(f"  {tf_name:<22s} {m['tp']:>6d} {m['fp']:>6d} {m['fn']:>6d} "
                      f"{m['p']:>8.4f} {m['r']:>8.4f} {m['f1']:>8.4f} {delta:>+8.4f}")

        results[name] = model_results

    return results


def _jpeg_compress(img, quality):
    """JPEG 压缩"""
    import io
    pil_img = Image.fromarray(img)
    buf = io.BytesIO()
    pil_img.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf))


def _greedy_match(iou_matrix, gt_classes, pred_cls):
    """简化贪心匹配 (IoU>0.3)"""
    M, N = iou_matrix.shape
    gt_cls_arr = np.array(gt_classes).reshape(-1, 1)
    pd_cls_arr = np.array(pred_cls).reshape(1, -1)
    valid_mask = (iou_matrix > 0.3) & (gt_cls_arr == pd_cls_arr)

    matched_gt = set()
    matched_pd = set()
    tp = 0

    candidates = []
    for gi in range(M):
        for pi in range(N):
            if valid_mask[gi, pi]:
                candidates.append((iou_matrix[gi, pi], gi, pi))
    candidates.sort(reverse=True)

    for _, gi, pi in candidates:
        if gi not in matched_gt and pi not in matched_pd:
            matched_gt.add(gi)
            matched_pd.add(pi)
            tp += 1

    fp = N - len(matched_pd)
    fn = M - len(matched_gt)
    return tp, fp, fn


# ═══════════════════════════════════════════════════════════════
# 实验 5: 全模型 Conf 敏感性 + 最优参数搜索
# ═══════════════════════════════════════════════════════════════

def experiment_conf_sensitivity_all(models_to_test):
    """对所有模型做 conf 敏感性分析 (使用 NMS=0.45 官方参数)"""
    print("\n" + "=" * 75)
    print("  实验 5: conf 敏感性 (NMS=0.45 官方参数)")
    print("=" * 75)

    results = {}
    for name in models_to_test:
        model_path = MODEL_PATHS[name]
        if not model_path.exists():
            continue

        print(f"\n  ── YOLO11{name} (NMS=0.45) ──")
        evaluator = CompetitionEvaluator(
            model_path=str(model_path), data_dir=DATA_DIR,
            imgsz=800, batch=16, device='4',
        )
        image_paths = evaluator.get_image_list()
        all_gts = evaluator._load_all_gt(image_paths)

        # 低 conf 推理，NMS=0.45
        print("    推理中 (conf=0.01, nms=0.45)...", end=" ", flush=True)
        t0 = time.time()
        preds, _ = evaluator._predict(conf=0.01, nms_iou=0.45)
        print(f"完成 ({time.time()-t0:.1f}s)")

        conf_range = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
        best_f1, best_conf = 0, 0.25

        print(f"    {'Conf':<8s} {'TP':>6s} {'FP':>6s} {'FN':>6s} {'P':>8s} {'R':>8s} {'F1':>8s}")
        print(f"    {'-'*8} {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8}")

        all_data = []
        for conf in conf_range:
            match = evaluator._match_all(preds, all_gts, conf_filter=conf)
            m = evaluator.competition.compute_metrics(match['tp'], match['fp'], match['fn'])
            marker = ' ⭐' if m['f1'] > best_f1 else ''
            if m['f1'] > best_f1:
                best_f1, best_conf = m['f1'], conf
            print(f"    {conf:<8.2f} {m['tp']:>6d} {m['fp']:>6d} {m['fn']:>6d} "
                  f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f}{marker}")
            all_data.append({'conf': conf, **m})

        print(f"    🏆 Best: conf={best_conf:.2f}, F1={best_f1:.4f}")

        results[name] = {
            'best_conf': best_conf,
            'best_f1': best_f1,
            'all_data': all_data,
        }

    return results


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=['n', 'm', 's', 'l'],
                       help='要测试的模型 (n/s/m/l)')
    parser.add_argument('--skip-domain-shift', action='store_true',
                       help='跳过 Domain Shift 实验 (较慢)')
    parser.add_argument('--skip-iou-compare', action='store_true',
                       help='跳过 IoU 对比实验 (较慢)')
    args = parser.parse_args()

    models = args.models
    print("=" * 75)
    print("  诊断 v3: 完整官方评测一致性验证")
    print("=" * 75)
    print(f"  测试模型: {', '.join(models)}")
    print(f"  数据目录: {DATA_DIR}")

    # 验证模型
    valid_models = []
    for name in models:
        p = MODEL_PATHS.get(name)
        if p and p.exists():
            valid_models.append(name)
            print(f"  ✅ YOLO11{name}: {p}")
        else:
            print(f"  ❌ YOLO11{name}: 未找到 ({p})")

    if not valid_models:
        print("\n❌ 无有效模型!")
        return

    all_results = {'valid_models': valid_models}

    # 实验 1: NMS 对比 (最快)
    all_results['nms_comparison'] = experiment_nms_comparison(valid_models)

    # 实验 2: IoU 对比 (慢，只对 m 做)
    if not args.skip_iou_compare:
        for name in ['n', 'm']:  # 对 n 和 m 都做
            if name in valid_models:
                all_results[f'iou_compare_{name}'] = experiment_iou_comparison(name, num_pairs=1000)

    # 实验 3: Prediction 分布
    all_results['pred_distribution'] = experiment_pred_distribution(valid_models)

    # 实验 4: Domain Shift (较慢)
    if not args.skip_domain_shift:
        all_results['domain_shift'] = experiment_domain_shift(valid_models[:2], num_images=50)

    # 实验 5: Conf 敏感性 (用 NMS=0.45)
    all_results['conf_sensitivity_nms045'] = experiment_conf_sensitivity_all(valid_models)

    # 保存
    out_path = PROJECT_ROOT / 'runs' / 'diagnostic_v3_results.json'
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n{'='*75}")
    print(f"  📁 结果保存: {out_path}")
    print(f"{'='*75}")


if __name__ == '__main__':
    main()
