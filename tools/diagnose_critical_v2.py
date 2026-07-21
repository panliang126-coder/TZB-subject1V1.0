#!/usr/bin/env python3
"""
关键实验: Domain Shift 鲁棒性 + m 模型 ProbIoU vs Polygon IoU
"""
import sys, json, time, os, tempfile, shutil, io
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

DATA_DIR = str(PROJECT_ROOT / 'dataset_yolo' / 'test')

MODEL_PATHS = {
    'n': PROJECT_ROOT / 'runs/exp6_ep75/weights/best.pt',
    'm': PROJECT_ROOT / 'runs/enhanced_m_1500ep/weights/best_f1.pt',
}


def polygon_iou_single(box1_xywhr, box2_xywhr):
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


def _greedy_match(iou_matrix, gt_classes, pred_cls, iou_thres=0.3):
    M, N = iou_matrix.shape
    gt_cls_arr = np.array(gt_classes).reshape(-1, 1)
    pd_cls_arr = np.array(pred_cls).reshape(1, -1)
    valid_mask = (iou_matrix > iou_thres) & (gt_cls_arr == pd_cls_arr)

    matched_gt, matched_pd = set(), set()
    tp = 0
    candidates = []
    for gi in range(M):
        for pi in range(N):
            if valid_mask[gi, pi]:
                candidates.append((float(iou_matrix[gi, pi]), gi, pi))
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
# 实验 A: Domain Shift 鲁棒性 (n vs m)
# ═══════════════════════════════════════════════════════════════

def experiment_domain_shift(num_images=100):
    print("=" * 75)
    print("  实验 A: Domain Shift 鲁棒性测试 (n vs m)")
    print("=" * 75)

    img_dir = Path(DATA_DIR) / 'images'
    lbl_dir = Path(DATA_DIR) / 'labels'
    all_imgs = sorted(img_dir.glob('*.tif'))

    rng = np.random.RandomState(42)
    selected = rng.choice(all_imgs, min(num_images, len(all_imgs)), replace=False)
    print(f"  随机采样 {len(selected)} 张图片")

    # 准备测试用例
    test_cases = []
    for img_path in selected:
        gts, gt_cls = load_obb_labels(lbl_dir / f"{img_path.stem}.txt", 800, 800)
        if len(gt_cls) > 0:
            img = Image.open(img_path).convert('RGB')
            test_cases.append({'img': img, 'gts': gts, 'gt_cls': gt_cls, 'stem': img_path.stem})

    print(f"  有效图片: {len(test_cases)} (有 GT)")

    # 变换定义
    transforms = {
        'original': lambda x: x,
        'brightness_x1.5': lambda x: ImageEnhance.Brightness(x).enhance(1.5),
        'brightness_x0.5': lambda x: ImageEnhance.Brightness(x).enhance(0.5),
        'contrast_x0.5': lambda x: ImageEnhance.Contrast(x).enhance(0.5),
        'gaussian_noise_25': lambda x: Image.fromarray(
            np.clip(np.array(x).astype(float) + np.random.RandomState(42).randn(*np.array(x).shape) * 25, 0, 255).astype(np.uint8)),
        'jpeg_q30': lambda x: _jpeg_compress(x, 30),
    }

    all_results = {}
    for model_name in ['n', 'm']:
        model_path = MODEL_PATHS[model_name]
        if not model_path.exists():
            continue
        print(f"\n  ── YOLO11{model_name} ──")
        model = YOLO(str(model_path))

        model_results = {}
        tmp_dir = tempfile.mkdtemp()

        for tf_name, tf_func in transforms.items():
            # 保存变换后图片
            saved = []
            for case in test_cases:
                img_tf = tf_func(case['img'])
                fname = f"{case['stem']}_{tf_name}.jpg"
                fpath = os.path.join(tmp_dir, fname)
                img_tf.save(fpath)
                saved.append((fpath, case['gts'], case['gt_cls']))

            # 推理 (使用 run.py 参数: conf=0.25, NMS=0.45)
            img_paths = [s[0] for s in saved]
            results = model.predict(
                source=img_paths, imgsz=800, batch=16,
                conf=0.25, iou=0.45, device=4,
                verbose=False, stream=False,
            )

            # 匹配
            all_tp, all_fp, all_fn = 0, 0, 0
            for r, (_, gts, gt_cls) in zip(results, saved):
                M = len(gt_cls)
                if M == 0:
                    continue
                if r.obb is None or len(r.obb.cls) == 0:
                    all_fn += M
                    continue
                pred_bboxes = r.obb.xywhr.cpu().numpy()
                pred_cls = r.obb.cls.cpu().numpy().astype(int)
                prob_iou = batch_probiou(
                    torch.from_numpy(gts).float(),
                    torch.from_numpy(pred_bboxes).float(),
                ).cpu().numpy()
                tp, fp, fn = _greedy_match(prob_iou, gt_cls, pred_cls)
                all_tp += tp; all_fp += fp; all_fn += fn

            p = all_tp / max(all_tp + all_fp, 1)
            r = all_tp / max(all_tp + all_fn, 1)
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
            model_results[tf_name] = {'tp': all_tp, 'fp': all_fp, 'fn': all_fn, 'p': float(p), 'r': float(r), 'f1': float(f1)}

            # 清理临时图片
            for fp, _, _ in saved:
                try: os.unlink(fp)
                except: pass

        shutil.rmtree(tmp_dir)

        ref_f1 = model_results.get('original', {}).get('f1', 1.0)
        print(f"  {'变换':<22s} {'TP':>6s} {'FP':>6s} {'FN':>6s} {'P':>8s} {'R':>8s} {'F1':>8s} {'ΔF1':>8s} {'Δ%':>7s}")
        print(f"  {'-'*22} {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*7}")
        for tf_name in ['original', 'brightness_x1.5', 'brightness_x0.5', 'contrast_x0.5', 'gaussian_noise_25', 'jpeg_q30']:
            if tf_name in model_results:
                m = model_results[tf_name]
                delta = m['f1'] - ref_f1 if tf_name != 'original' else 0
                delta_pct = (delta / ref_f1 * 100) if ref_f1 > 0 and tf_name != 'original' else 0
                print(f"  {tf_name:<22s} {m['tp']:>6d} {m['fp']:>6d} {m['fn']:>6d} "
                      f"{m['p']:>8.4f} {m['r']:>8.4f} {m['f1']:>8.4f} {delta:>+8.4f} {delta_pct:>+6.1f}%")

        all_results[model_name] = model_results

    # 对比总结
    print(f"\n  {'='*60}")
    print(f"  📊 n vs m 鲁棒性对比 (F1 相对下降 %)")
    print(f"  {'变换':<22s} {'n Δ%':>8s} {'m Δ%':>8s} {'m-n差':>8s}")
    print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8}")
    for tf_name in ['brightness_x1.5', 'brightness_x0.5', 'contrast_x0.5', 'gaussian_noise_25', 'jpeg_q30']:
        n_f1 = all_results.get('n', {}).get('original', {}).get('f1', 1)
        m_f1 = all_results.get('m', {}).get('original', {}).get('f1', 1)
        n_delta = (all_results.get('n', {}).get(tf_name, {}).get('f1', n_f1) - n_f1) / n_f1 * 100
        m_delta = (all_results.get('m', {}).get(tf_name, {}).get('f1', m_f1) - m_f1) / m_f1 * 100
        more_robust = 'n' if abs(n_delta) < abs(m_delta) else 'm'
        print(f"  {tf_name:<22s} {n_delta:>+7.1f}% {m_delta:>+7.1f}% {more_robust:>6s} 更鲁棒")

    return all_results


def _jpeg_compress(img, quality):
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    return Image.open(buf)


# ═══════════════════════════════════════════════════════════════
# 实验 B: m 模型 ProbIoU vs Polygon IoU
# ═══════════════════════════════════════════════════════════════

def experiment_iou_compare_m(num_pairs=1000):
    print("\n" + "=" * 75)
    print("  实验 B: ProbIoU vs Polygon IoU (YOLO11m)")
    print("=" * 75)

    model_path = MODEL_PATHS['m']
    model = YOLO(str(model_path))
    img_dir = Path(DATA_DIR) / 'images'
    lbl_dir = Path(DATA_DIR) / 'labels'

    print("  加载 GT...")
    all_gts = {}
    for img_path in sorted(img_dir.glob('*.tif')):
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

    all_comparisons = []
    for result in results:
        stem = Path(result.path).stem
        gt_bboxes, gt_classes = all_gts.get(stem, (np.empty((0, 5)), []))
        M = len(gt_classes)
        if M == 0: continue
        if result.obb is None or len(result.obb.cls) == 0: continue

        pred_bboxes = result.obb.xywhr.cpu().numpy()
        pred_cls = result.obb.cls.cpu().numpy().astype(int)
        prob_iou = batch_probiou(
            torch.from_numpy(gt_bboxes).float(),
            torch.from_numpy(pred_bboxes).float(),
        ).cpu().numpy()

        gt_cls_arr = np.array(gt_classes).reshape(-1, 1)
        pd_cls_arr = np.array(pred_cls).reshape(1, -1)
        same_cls = (gt_cls_arr == pd_cls_arr)

        for gi in range(M):
            for pi in range(len(pred_cls)):
                if not same_cls[gi, pi]: continue
                p_val = prob_iou[gi, pi]
                if p_val < 0.05: continue
                poly_val = polygon_iou_single(
                    torch.from_numpy(gt_bboxes[gi]).float(),
                    torch.from_numpy(pred_bboxes[pi]).float(),
                )
                if poly_val is not None:
                    all_comparisons.append({
                        'probiou': float(p_val), 'polyiou': float(poly_val),
                        'diff': float(p_val - poly_val),
                    })
                if len(all_comparisons) >= num_pairs: break
            if len(all_comparisons) >= num_pairs: break
        if len(all_comparisons) >= num_pairs: break

    if not all_comparisons:
        print("  ⚠️  无有效比较对!")
        return {}

    arr = np.array([(c['probiou'], c['polyiou'], c['diff']) for c in all_comparisons])
    prob, poly, diff = arr[:, 0], arr[:, 1], arr[:, 2]

    false_tp = ((prob > 0.3) & (poly < 0.3)).sum()
    false_fn = ((prob < 0.3) & (poly > 0.3)).sum()

    print(f"\n  📊 统计 ({len(all_comparisons)} 对):")
    print(f"  ProbIoU 均值: {prob.mean():.4f} ± {prob.std():.4f}")
    print(f"  PolyIoU 均值: {poly.mean():.4f} ± {poly.std():.4f}")
    print(f"  Bias (Prob-Poly): {diff.mean():+.4f}")
    print(f"  |Diff| 均值: {np.abs(diff).mean():.4f}, 中位数: {np.median(np.abs(diff)):.4f}")
    print(f"\n  🔥 0.3 阈值交叉:")
    print(f"  ProbIoU>0.3 但 PolyIoU<0.3 (假 TP): {false_tp} ({false_tp/len(all_comparisons)*100:.1f}%)")
    print(f"  ProbIoU<0.3 但 PolyIoU>0.3 (假 FN): {false_fn} ({false_fn/len(all_comparisons)*100:.1f}%)")

    # 按区间
    bins = [(0.05, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.6), (0.6, 1.0)]
    print(f"\n  📐 按 ProbIoU 区间:")
    for lo, hi in bins:
        mask = (prob >= lo) & (prob < hi)
        n = mask.sum()
        if n > 0:
            print(f"  [{lo:.1f},{hi:.1f}): n={n:4d}, |diff|={np.abs(diff[mask]).mean():.4f}, prob={prob[mask].mean():.3f}, poly={poly[mask].mean():.3f}")

    return {
        'model': 'm',
        'num_pairs': len(all_comparisons),
        'mean_abs_diff': float(np.abs(diff).mean()),
        'bias': float(diff.mean()),
        'false_tp_rate': float(false_tp / len(all_comparisons)),
        'false_fn_rate': float(false_fn / len(all_comparisons)),
    }


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    all_results = {}

    # 实验 A: Domain Shift
    all_results['domain_shift'] = experiment_domain_shift(num_images=100)

    # 实验 B: m 模型 IoU 对比
    all_results['iou_compare_m'] = experiment_iou_compare_m(num_pairs=1000)

    # 保存
    out = PROJECT_ROOT / 'runs' / 'diagnostic_critical_v2.json'
    with open(out, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n{'='*75}")
    print(f"  📁 结果: {out}")
