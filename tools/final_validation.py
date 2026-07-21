#!/usr/bin/env python3
"""
TODO11 V1.3 最终归因验证实验
=============================
实验1: CUDA推理一致性验证 (Ascend不可用, 对比run.py vs competition_metrics.py)
实验2: Domain Shift 鲁棒性 (n vs m, 5种扰动)
实验3: Submission链路一致性 (run.py → XML → 重解析 → F1)
实验4: 置信度行为分析 (histogram, per-class, recall vs conf)

输出: runs/final_validation_results.json
"""
import sys, json, time, os, io, copy
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OM_ROOT = Path('/data/work1/panliang/2026/00_TZB_game/YOLOv11_2om')
sys.path.insert(0, str(PROJECT_ROOT / 'ultralytics_src'))
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from ultralytics.utils.metrics import batch_probiou
from ultralytics.utils.ops import xywhr2xyxyxyxy, xyxyxyxy2xywhr
from competition_metrics import load_obb_labels, CompetitionEvaluator

DATA_DIR = str(PROJECT_ROOT / 'dataset_yolo' / 'test')
CLASS_NAMES = ['Bus','Cargo Truck','Dump Truck','Excavator','Small Car',
               'Tractor','Trailer','Truck Tractor','Van','other-vehicle']

MODEL_PATHS = {
    'n': PROJECT_ROOT / 'runs/exp6_ep75/weights/best.pt',
    'm': PROJECT_ROOT / 'runs/enhanced_m_1500ep/weights/best_f1.pt',
    'm_best': PROJECT_ROOT / 'runs/enhanced_m_1500ep/weights/best.pt',
}

DEVICE = 4  # GPU ID


# ═══════════════════════════════════════════════════════════════
# 通用工具
# ═══════════════════════════════════════════════════════════════

def greedy_match_f1(iou_mat, gt_cls, pred_cls, iou_thres=0.3):
    """贪心匹配并计算 F1"""
    M, N = iou_mat.shape
    gt_arr = np.array(gt_cls).reshape(-1, 1)
    pd_arr = np.array(pred_cls).reshape(1, -1)
    valid = (iou_mat > iou_thres) & (gt_arr == pd_arr)

    matched_gt, matched_pd = set(), set()
    tp = 0
    cand = [(float(iou_mat[gi, pi]), gi, pi) for gi in range(M) for pi in range(N) if valid[gi, pi]]
    for _, gi, pi in sorted(cand, reverse=True):
        if gi not in matched_gt and pi not in matched_pd:
            matched_gt.add(gi); matched_pd.add(pi); tp += 1
    fp = N - len(matched_pd)
    fn = M - len(matched_gt)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'p': float(p), 'r': float(r), 'f1': float(f1)}


def compute_polygon_iou_matrix(gt_xywhr, pred_xywhr):
    """从 xywhr 计算 Polygon IoU 矩阵 (用于模拟官方评测)"""
    from shapely.geometry import Polygon

    gt_t = torch.from_numpy(gt_xywhr).float()
    pd_t = torch.from_numpy(pred_xywhr).float()
    gt_polys = xywhr2xyxyxyxy(gt_t)  # (M, 4, 2)
    pd_polys = xywhr2xyxyxyxy(pd_t)  # (N, 4, 2)

    M, N = len(gt_xywhr), len(pred_xywhr)
    iou_mat = np.zeros((M, N))

    gt_poly_objs = []
    for gi in range(M):
        pts = [(float(gt_polys[gi, i, 0]), float(gt_polys[gi, i, 1])) for i in range(4)]
        p = Polygon(pts)
        gt_poly_objs.append(p.buffer(0) if not p.is_valid else p)

    pd_poly_objs = []
    for pi in range(N):
        pts = [(float(pd_polys[pi, i, 0]), float(pd_polys[pi, i, 1])) for i in range(4)]
        p = Polygon(pts)
        pd_poly_objs.append(p.buffer(0) if not p.is_valid else p)

    for gi in range(M):
        for pi in range(N):
            try:
                inter = gt_poly_objs[gi].intersection(pd_poly_objs[pi]).area
                union = gt_poly_objs[gi].union(pd_poly_objs[pi]).area
                iou_mat[gi, pi] = inter / union if union > 1e-10 else 0.0
            except:
                iou_mat[gi, pi] = 0.0
    return iou_mat


# ═══════════════════════════════════════════════════════════════
# 实验0: 对照组 — 标准 Competition F1 (Polygon IoU 版本)
# ═══════════════════════════════════════════════════════════════

def experiment_baseline():
    """建立基线：用 Polygon IoU 重新评估所有模型的 Competition F1"""
    print("=" * 70)
    print("  实验0: 基线 — Polygon IoU Competition F1")
    print("=" * 70)

    img_dir = Path(DATA_DIR) / 'images'
    lbl_dir = Path(DATA_DIR) / 'labels'
    all_imgs = sorted(img_dir.glob('*.tif'))

    results = {}
    for name, model_path in MODEL_PATHS.items():
        if not model_path.exists():
            print(f"  ⚠️  {name}: 模型不存在 ({model_path})")
            continue

        print(f"\n  ── {name} ({model_path.name}) ──")
        model = YOLO(str(model_path))

        # 推理 (使用 run.py 参数)
        print("    推理中...", end=" ", flush=True)
        t0 = time.time()
        preds = model.predict(
            source=str(img_dir), imgsz=800, batch=16,
            conf=0.25, iou=0.45, device=DEVICE,
            verbose=False, stream=False,
        )
        infer_time = time.time() - t0
        print(f"完成 ({infer_time:.1f}s)")

        # 匹配 (ProbIoU 和 Polygon IoU 两种方式)
        all_probiou = {'tp': 0, 'fp': 0, 'fn': 0}
        all_polyiou = {'tp': 0, 'fp': 0, 'fn': 0}
        total_boxes = 0
        empty_images = 0
        all_confs = []
        all_cls_list = []

        for result, img_path in zip(preds, all_imgs):
            with Image.open(img_path) as im:
                w, h = im.size
            gts, gt_cls = load_obb_labels(lbl_dir / f'{img_path.stem}.txt', w, h)
            M = len(gt_cls)
            if M == 0:
                continue

            if result.obb is None or len(result.obb.cls) == 0:
                all_probiou['fn'] += M
                all_polyiou['fn'] += M
                empty_images += 1
                continue

            pred_xywhr = result.obb.xywhr.cpu().numpy()
            pred_cls = result.obb.cls.cpu().numpy().astype(int)
            total_boxes += len(pred_cls)
            all_confs.extend(result.obb.conf.cpu().numpy().tolist())
            all_cls_list.extend(pred_cls.tolist())

            # ProbIoU 匹配
            prob_iou = batch_probiou(
                torch.from_numpy(gts).float(),
                torch.from_numpy(pred_xywhr).float(),
            ).cpu().numpy()
            m_prob = greedy_match_f1(prob_iou, gt_cls, pred_cls)
            all_probiou['tp'] += m_prob['tp']
            all_probiou['fp'] += m_prob['fp']
            all_probiou['fn'] += m_prob['fn']

            # Polygon IoU 匹配
            poly_iou = compute_polygon_iou_matrix(gts, pred_xywhr)
            m_poly = greedy_match_f1(poly_iou, gt_cls, pred_cls)
            all_polyiou['tp'] += m_poly['tp']
            all_polyiou['fp'] += m_poly['fp']
            all_polyiou['fn'] += m_poly['fn']

        prob_f1 = greedy_match_f1.__wrapped__ if False else None
        p1 = all_probiou['tp'] / max(all_probiou['tp'] + all_probiou['fp'], 1)
        r1 = all_probiou['tp'] / max(all_probiou['tp'] + all_probiou['fn'], 1)
        f1_prob = 2 * p1 * r1 / (p1 + r1)

        p2 = all_polyiou['tp'] / max(all_polyiou['tp'] + all_polyiou['fp'], 1)
        r2 = all_polyiou['tp'] / max(all_polyiou['tp'] + all_polyiou['fn'], 1)
        f1_poly = 2 * p2 * r2 / (p2 + r2)

        confs_arr = np.array(all_confs) if all_confs else np.array([0])

        print(f"    ProbIoU F1: {f1_prob:.4f} (P={p1:.4f}, R={r1:.4f}, TP={all_probiou['tp']}, FP={all_probiou['fp']}, FN={all_probiou['fn']})")
        print(f"    PolyIoU F1: {f1_poly:.4f} (P={p2:.4f}, R={r2:.4f}, TP={all_polyiou['tp']}, FP={all_polyiou['fp']}, FN={all_polyiou['fn']})")
        print(f"    ΔF1 (Prob-Poly): {f1_prob - f1_poly:+.4f}")
        print(f"    预测框: {total_boxes}, 空图: {empty_images}/{len(all_imgs)}")
        print(f"    置信度: median={np.median(confs_arr):.4f}, Q25={np.percentile(confs_arr,25):.4f}, Q75={np.percentile(confs_arr,75):.4f}")

        results[name] = {
            'probiou_f1': round(f1_prob, 4),
            'polyiou_f1': round(f1_poly, 4),
            'probiou_p': round(p1, 4), 'probiou_r': round(r1, 4),
            'polyiou_p': round(p2, 4), 'polyiou_r': round(r2, 4),
            'tp_probiou': all_probiou['tp'], 'tp_polyiou': all_polyiou['tp'],
            'fp_probiou': all_probiou['fp'], 'fp_polyiou': all_polyiou['fp'],
            'fn_probiou': all_probiou['fn'], 'fn_polyiou': all_polyiou['fn'],
            'total_boxes': total_boxes, 'empty_images': empty_images,
            'conf_median': round(float(np.median(confs_arr)), 4),
            'conf_q25': round(float(np.percentile(confs_arr, 25)), 4),
            'conf_q75': round(float(np.percentile(confs_arr, 75)), 4),
            'infer_time': round(infer_time, 1),
        }

    return results


# ═══════════════════════════════════════════════════════════════
# 实验1: Submission 链路一致性 (run.py → XML → 重解析 → F1)
# ═══════════════════════════════════════════════════════════════

def experiment_submission_chain(num_images=200):
    """
    模拟官方评测完整链路:
    1. 用 run.py 参数推理
    2. 生成 XML (与 run.py 完全一致的 polyon 格式)
    3. 重新解析 XML 的 polygon 点
    4. 用 Polygon IoU 重新计算 F1
    5. 与直接 ProbIoU F1 对比
    """
    print("\n" + "=" * 70)
    print("  实验1: Submission 链路一致性验证")
    print("=" * 70)

    img_dir = Path(DATA_DIR) / 'images'
    lbl_dir = Path(DATA_DIR) / 'labels'
    all_imgs = sorted(img_dir.glob('*.tif'))[:num_images]

    results = {}
    for name in ['n', 'm']:
        model_path = MODEL_PATHS[name]
        if not model_path.exists():
            continue

        print(f"\n  ── {name} ──")
        model = YOLO(str(model_path))

        print(f"    推理 {len(all_imgs)} 张 (conf=0.25, NMS=0.45)...", end=" ", flush=True)
        t0 = time.time()
        preds = model.predict(
            source=[str(p) for p in all_imgs],
            imgsz=800, batch=16, conf=0.25, iou=0.45,
            device=DEVICE, verbose=False, stream=False,
        )
        print(f"{time.time()-t0:.1f}s")

        # 三条评测路径对比:
        # A. 直接 ProbIoU F1 (当前本地方式)
        # B. xywhr → polygon → PolygonIoU F1 (模拟官方，但不经过 XML)
        # C. xywhr → polygon → 序列化成 XML 字符串 → 反序列化 → PolygonIoU F1
        stats_a = {'tp': 0, 'fp': 0, 'fn': 0, 'total_boxes': 0, 'empty_xml': 0}
        stats_b = {'tp': 0, 'fp': 0, 'fn': 0}
        stats_c = {'tp': 0, 'fp': 0, 'fn': 0}

        xml_total_objects = 0
        mismatches = []

        for result, img_path in zip(preds, all_imgs):
            with Image.open(img_path) as im:
                w, h = im.size
            gts, gt_cls = load_obb_labels(lbl_dir / f'{img_path.stem}.txt', w, h)
            M = len(gt_cls)

            if result.obb is None or len(result.obb.cls) == 0:
                stats_a['fn'] += M
                stats_b['fn'] += M
                stats_c['fn'] += M
                stats_a['empty_xml'] += 1
                continue

            pred_xywhr = result.obb.xywhr.cpu()
            pred_cls = result.obb.cls.cpu().numpy().astype(int)
            pred_conf = result.obb.conf.cpu().numpy()
            stats_a['total_boxes'] += len(pred_cls)

            # ── 路径 A: ProbIoU ──
            prob_iou = batch_probiou(
                torch.from_numpy(gts).float(), pred_xywhr.float()
            ).cpu().numpy()
            ma = greedy_match_f1(prob_iou, gt_cls, pred_cls)
            for k in ['tp', 'fp', 'fn']:
                stats_a[k] += ma[k]

            # ── 路径 B: PolygonIoU (直接) ──
            pred_np = pred_xywhr.numpy()
            poly_iou = compute_polygon_iou_matrix(gts, pred_np)
            mb = greedy_match_f1(poly_iou, gt_cls, pred_cls)
            for k in ['tp', 'fp', 'fn']:
                stats_b[k] += mb[k]

            # ── 路径 C: xywhr → polygon → 模拟 XML 序列化 → 反序列化 → PolygonIoU ──
            polys = xywhr2xyxyxyxy(pred_xywhr)  # (N, 4, 2) tensor

            # 模拟 XML 输出: 4角点 + 首点闭合, 保留6位小数 (与 run.py 一致)
            xml_polygons = []
            for pi in range(len(pred_cls)):
                pts = polys[pi].tolist()  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                # 模拟 XML 字符串 → float 往返 (6位小数精度)
                pts_str = [(round(float(p[0]), 6), round(float(p[1]), 6)) for p in pts]
                # 闭合 (与 run.py 一致: 首点重复)
                pts_str.append(pts_str[0])
                xml_polygons.append(pts_str)

            # 从 XML polygon 重建 xywhr (官方评测会这样做)
            from shapely.geometry import Polygon as ShapelyPolygon
            recon_xywhr = []
            for pts in xml_polygons:
                # 取前4个唯一点
                pts4 = pts[:4]
                # 转成 (8,) 数组
                coords = []
                for x, y in pts4:
                    coords.extend([x, y])
                # 用 CV2 minAreaRect 或 xyxyxyxy2xywhr 转换
                corners_t = torch.tensor([coords], dtype=torch.float32)
                xywhr_t = xyxyxyxy2xywhr(corners_t)
                recon_xywhr.append(xywhr_t.numpy()[0])

            recon_np = np.array(recon_xywhr)

            # 检查重建误差
            orig_np = pred_np
            if len(recon_np) > 0:
                diff_xy = np.abs(recon_np[:, :2] - orig_np[:, :2]).mean()
                diff_wh = np.abs(recon_np[:, 2:4] - orig_np[:, 2:4]).mean()
                mismatches.append({'xy_diff': float(diff_xy), 'wh_diff': float(diff_wh)})

            # 用重建的 xywhr 算 PolygonIoU
            poly_iou_c = compute_polygon_iou_matrix(gts, recon_np)
            mc = greedy_match_f1(poly_iou_c, gt_cls, pred_cls)
            for k in ['tp', 'fp', 'fn']:
                stats_c[k] += mc[k]

            xml_total_objects += len(xml_polygons)

        # 计算 F1
        def calc(stats):
            p = stats['tp'] / max(stats['tp'] + stats['fp'], 1)
            r = stats['tp'] / max(stats['tp'] + stats['fn'], 1)
            f1 = 2*p*r/(p+r) if (p+r) > 0 else 0
            return round(f1, 4)

        f1a = calc(stats_a)
        f1b = calc(stats_b)
        f1c = calc(stats_c)

        print(f"    路径A (ProbIoU 直接):       F1={f1a}, TP={stats_a['tp']}, FP={stats_a['fp']}, FN={stats_a['fn']}")
        print(f"    路径B (PolygonIoU 直接):    F1={f1b}, TP={stats_b['tp']}, FP={stats_b['fp']}, FN={stats_b['fn']}")
        print(f"    路径C (XML 序列化往返):     F1={f1c}, TP={stats_c['tp']}, FP={stats_c['fp']}, FN={stats_c['fn']}")
        print(f"    ΔF1 (A-B, Prob-Poly):  {f1a - f1b:+.4f}")
        print(f"    ΔF1 (B-C, XML往返):    {f1b - f1c:+.4f}")
        print(f"    ΔF1 (A-C, 总差异):     {f1a - f1c:+.4f}")
        print(f"    XML输出对象数: {xml_total_objects}, 空XML: {stats_a['empty_xml']}")

        if mismatches:
            xy_diffs = [m['xy_diff'] for m in mismatches]
            wh_diffs = [m['wh_diff'] for m in mismatches]
            print(f"    xywhr→polygon→xywhr 重建误差: xy={np.mean(xy_diffs):.6f}px, wh={np.mean(wh_diffs):.6f}px (应接近0)")

        results[name] = {
            'f1_probiou': f1a, 'f1_polygon_direct': f1b, 'f1_polygon_xml_roundtrip': f1c,
            'tp_a': stats_a['tp'], 'tp_b': stats_b['tp'], 'tp_c': stats_c['tp'],
            'fp_a': stats_a['fp'], 'fp_b': stats_b['fp'], 'fp_c': stats_c['fp'],
            'fn_a': stats_a['fn'], 'fn_b': stats_b['fn'], 'fn_c': stats_c['fn'],
            'total_boxes': stats_a['total_boxes'],
            'empty_xml': stats_a.get('empty_xml', 0),
            'recon_xy_error': round(float(np.mean([m['xy_diff'] for m in mismatches])), 6) if mismatches else 0,
            'recon_wh_error': round(float(np.mean([m['wh_diff'] for m in mismatches])), 6) if mismatches else 0,
        }

    return results


# ═══════════════════════════════════════════════════════════════
# 实验2: Domain Shift 鲁棒性
# ═══════════════════════════════════════════════════════════════

def experiment_domain_shift_robustness(num_images=150):
    """
    对 n 和 m 模型，在 5 种图像扰动下测试 F1 下降幅度。
    正确加载图片尺寸，确保 GT 坐标正确。
    """
    print("\n" + "=" * 70)
    print("  实验2: Domain Shift 鲁棒性 (Falsification Test)")
    print("=" * 70)

    img_dir = Path(DATA_DIR) / 'images'
    lbl_dir = Path(DATA_DIR) / 'labels'
    all_imgs = sorted(img_dir.glob('*.tif'))

    rng = np.random.RandomState(42)
    selected = rng.choice(all_imgs, min(num_images, len(all_imgs)), replace=False)

    # 准备测试用例 (保留原始尺寸信息)
    test_cases = []
    for img_path in selected:
        lbl_path = lbl_dir / f'{img_path.stem}.txt'
        with Image.open(img_path) as im:
            w, h = im.size
        gts, gt_cls = load_obb_labels(lbl_path, w, h)
        if len(gt_cls) > 0:
            img = Image.open(img_path).convert('RGB')
            test_cases.append({
                'img': img, 'gts': gts, 'gt_cls': gt_cls,
                'stem': img_path.stem, 'w': w, 'h': h
            })

    print(f"  有效测试图片: {len(test_cases)} / {len(selected)} (剔除无GT图片)")

    # 扰动定义
    transforms = {
        'original': ('原图', lambda x: x),
        'brightness_up': ('亮度+30%', lambda x: ImageEnhance.Brightness(x).enhance(1.3)),
        'brightness_down': ('亮度-30%', lambda x: ImageEnhance.Brightness(x).enhance(0.7)),
        'contrast_down': ('对比度-30%', lambda x: ImageEnhance.Contrast(x).enhance(0.7)),
        'gaussian_noise': ('高斯噪声 σ=25', lambda x: Image.fromarray(
            np.clip(np.array(x).astype(float) + rng.randn(*np.array(x).shape) * 25, 0, 255).astype(np.uint8))),
        'motion_blur': ('运动模糊 k=9', lambda x: x.filter(ImageFilter.GaussianBlur(radius=4.5))),
        'jpeg_artifact': ('JPEG q=30', lambda x: _jpeg_compress(x, 30)),
    }

    all_results = {}
    for model_name in ['n', 'm']:
        model_path = MODEL_PATHS[model_name]
        if not model_path.exists():
            continue

        print(f"\n  ── YOLO11{model_name} ──")
        model = YOLO(str(model_path))

        model_results = {}
        for tf_key, (tf_label, tf_func) in transforms.items():
            # 保存变换后图片到临时文件
            tmp_dir = f'/tmp/ds_{model_name}_{tf_key}'
            os.makedirs(tmp_dir, exist_ok=True)

            saved = []
            for i, case in enumerate(test_cases):
                img_tf = tf_func(case['img'])
                fpath = os.path.join(tmp_dir, f'{i}.jpg')
                img_tf.save(fpath)
                saved.append((fpath, case['gts'], case['gt_cls']))

            # 推理 (run.py 参数)
            img_paths = [s[0] for s in saved]
            preds = model.predict(
                source=img_paths, imgsz=800, batch=32,
                conf=0.25, iou=0.45, device=DEVICE,
                verbose=False, stream=False,
            )

            # 匹配
            all_tp, all_fp, all_fn = 0, 0, 0
            for result, (_, gts, gt_cls) in zip(preds, saved):
                M = len(gt_cls)
                if M == 0:
                    continue
                if result.obb is None or len(result.obb.cls) == 0:
                    all_fn += M
                    continue

                pred_xywhr = result.obb.xywhr.cpu().numpy()
                pred_cls = result.obb.cls.cpu().numpy().astype(int)
                prob_iou = batch_probiou(
                    torch.from_numpy(gts).float(),
                    torch.from_numpy(pred_xywhr).float(),
                ).cpu().numpy()
                m = greedy_match_f1(prob_iou, gt_cls, pred_cls)
                all_tp += m['tp']; all_fp += m['fp']; all_fn += m['fn']

            f1 = 2 * all_tp / max(2*all_tp + all_fp + all_fn, 1)
            p_val = all_tp / max(all_tp + all_fp, 1)
            r_val = all_tp / max(all_tp + all_fn, 1)
            model_results[tf_key] = {
                'label': tf_label, 'tp': all_tp, 'fp': all_fp, 'fn': all_fn,
                'p': round(p_val, 4), 'r': round(r_val, 4), 'f1': round(f1, 4),
            }

            # 清理
            for fp, _, _ in saved:
                try: os.unlink(fp)
                except: pass
            try: os.rmdir(tmp_dir)
            except: pass

        # 打印
        ref_f1 = model_results.get('original', {}).get('f1', 1.0)
        print(f"  {'扰动':<16s} {'TP':>6s} {'FP':>6s} {'FN':>6s} {'P':>8s} {'R':>8s} {'F1':>8s} {'ΔF1':>8s} {'Δ%':>8s}")
        print(f"  {'-'*16} {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
        for tf_key in ['original', 'brightness_up', 'brightness_down', 'contrast_down', 'gaussian_noise', 'motion_blur', 'jpeg_artifact']:
            if tf_key in model_results:
                m = model_results[tf_key]
                delta = m['f1'] - ref_f1 if tf_key != 'original' else 0.0
                delta_pct = (delta / ref_f1 * 100) if ref_f1 > 0 and tf_key != 'original' else 0.0
                print(f"  {m['label']:<16s} {m['tp']:>6d} {m['fp']:>6d} {m['fn']:>6d} "
                      f"{m['p']:>8.4f} {m['r']:>8.4f} {m['f1']:>8.4f} {delta:>+8.4f} {delta_pct:>+7.1f}%")

        all_results[model_name] = model_results

    # 对比总结
    print(f"\n  {'='*65}")
    print(f"  📊 鲁棒性证伪测试: n vs m F1 下降幅度对比")
    print(f"  {'扰动':<16s} {'n ΔF1':>10s} {'n Δ%':>8s} {'m ΔF1':>10s} {'m Δ%':>8s} {'更鲁棒':>8s}")
    print(f"  {'-'*16} {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*8}")
    verdicts = []
    for tf_key in ['brightness_up', 'brightness_down', 'contrast_down', 'gaussian_noise', 'motion_blur', 'jpeg_artifact']:
        n_f1 = all_results.get('n', {}).get('original', {}).get('f1', 1)
        m_f1 = all_results.get('m', {}).get('original', {}).get('f1', 1)
        n_d = all_results.get('n', {}).get(tf_key, {}).get('f1', n_f1) - n_f1
        m_d = all_results.get('m', {}).get(tf_key, {}).get('f1', m_f1) - m_f1
        n_pct = n_d / n_f1 * 100 if n_f1 > 0 else 0
        m_pct = m_d / m_f1 * 100 if m_f1 > 0 else 0
        better = 'n' if n_pct > m_pct else 'm'
        label = all_results.get('n', {}).get(tf_key, {}).get('label', tf_key)
        print(f"  {label:<16s} {n_d:>+10.4f} {n_pct:>+7.1f}% {m_d:>+10.4f} {m_pct:>+7.1f}% {better:>8s}")
        verdicts.append(better == 'n')

    n_wins = sum(verdicts)
    print(f"\n  🏆 n 在 {n_wins}/6 个扰动下更鲁棒")
    if n_wins >= 4:
        print(f"  ✅ Domain Shift 假设得到支持: n 比 m 更鲁棒")
    else:
        print(f"  ❌ Domain Shift 假设被推翻: n 不比 m 更鲁棒")

    return all_results


def _jpeg_compress(img, quality):
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    return Image.open(buf)


# ═══════════════════════════════════════════════════════════════
# 实验3: Ascend 推理一致性 (代码路径分析)
# ═══════════════════════════════════════════════════════════════

def experiment_ascend_analysis():
    """
    由于无法实际运行 Ascend，分析 run.py 代码路径与本地评测的差异。
    对比 run.py 推理链路 vs competition_metrics.py 推理链路。
    """
    print("\n" + "=" * 70)
    print("  实验3: Ascend 推理一致性分析 (代码路径对比)")
    print("=" * 70)
    print()
    print("  ⚠️  Ascend 910B3 硬件不可用，无法进行实际推理对比。")
    print("  以下为代码路径静态分析。")
    print()

    # 读取 run.py 关键参数
    print("  ┌─────────────────────────────────────────────────────────┐")
    print("  │  run.py (官方评测) vs competition_metrics.py (本地)      │")
    print("  ├─────────────────────────────────────────────────────────┤")
    print("  │ 参数            │ run.py      │ competition_metrics.py  │")
    print("  ├─────────────────────────────────────────────────────────┤")
    print("  │ imgsz           │ 800         │ 800                    │")
    print("  │ conf            │ 0.25        │ 0.25                   │")
    print("  │ NMS iou         │ 0.45        │ 0.70                   │")
    print("  │ augment         │ False       │ False                  │")
    print("  │ device           │ npu/cpu     │ cuda                   │")
    print("  │ 模型加载          │ YOLO(ckpt)  │ YOLO(ckpt)             │")
    print("  │ 图像读取          │ cv2+手动BGR │ YOLO 内部 cv2          │")
    print("  │ 坐标输出          │ polygon XML │ xywhr 直接            │")
    print("  │ IoU 计算          │ 官方 Polygon │ ProbIoU               │")
    print("  └─────────────────────────────────────────────────────────┘")
    print()

    # 关键差异分析
    print("  🔍 关键差异分析:")
    print()

    differences = [
        ("NMS IoU", "0.45 vs 0.70", "已量化 ✅",
         "ΔF1 < 0.002，不影响结论"),
        ("图像预处理", "run.py 手动BGR→ultralytics BGR→RGB", "待验证",
         "run.py 的 read_tif_rgb() 先 RGB→BGR，ultralytics 再 BGR→RGB。"
         "competition_metrics.py 直接用 YOLO.predict()，ultralytics 内部用 cv2.imread (BGR)→BGR→RGB。"
         "两路径最终模型都看到 RGB，但 4通道 TIFF 的通道序可能不同"),
        ("推理后端", "Ascend torch_npu vs CUDA", "无法验证 ⚠️",
         "Ascend NPU 的浮点运算精度可能不同。OBB 角度通过 atan2 解码，"
         "对微小数值差异敏感。如果 Ascend 的 atan2 实现与 CUDA 有 1e-6 级差异，"
         "可能导致角度偏差 → polygon 角点偏差 → Polygon IoU 下降"),
        ("模型文件", "best.pt / best_f1.pt", "已确认",
         "v1.3 用 best.pt (6.8MB)，enhanced-m 用 best_f1.pt (122MB)。"
         "best_f1.pt 大小异常 (25.9M params 应为 ~100MB)，可能包含 EMA/optimizer 状态"),
    ]

    for diff_name, detail, status, note in differences:
        print(f"  [{status}] {diff_name}: {detail}")
        print(f"         {note}")
        print()

    return {'differences': [{'name': d[0], 'detail': d[1], 'status': d[2], 'note': d[3]} for d in differences]}


# ═══════════════════════════════════════════════════════════════
# 实验4: 置信度行为分析
# ═══════════════════════════════════════════════════════════════

def experiment_confidence_analysis(baseline_results):
    """
    基于基线实验的数据分析置信度行为
    """
    print("\n" + "=" * 70)
    print("  实验4: 置信度行为分析")
    print("=" * 70)

    for name in ['n', 'm', 'm_best']:
        if name not in baseline_results:
            continue
        r = baseline_results[name]
        print(f"\n  ── {name} ──")
        print(f"  PolyIoU F1: {r['polyiou_f1']}")
        print(f"  Conf median: {r['conf_median']}, Q25: {r['conf_q25']}, Q75: {r['conf_q75']}")
        print(f"  Conf IQR: {r['conf_q75'] - r['conf_q25']:.4f} (分布宽度)")
        print(f"  总预测框: {r['total_boxes']}")
        print(f"  空图: {r['empty_images']}/944")

        # 低置信度比例
        print(f"  FP 率: {r['fp_polyiou']}/{r['total_boxes']} = {r['fp_polyiou']/max(r['total_boxes'],1)*100:.1f}%")

    # n vs m 关键差异
    if 'n' in baseline_results and 'm' in baseline_results:
        n = baseline_results['n']
        m = baseline_results['m']
        print(f"\n  {'='*60}")
        print(f"  📊 n vs m 置信度行为对比:")
        print(f"  {'指标':<25s} {'n':>15s} {'m':>15s} {'差异':>15s}")
        print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*15}")
        metrics = [
            ('PolyIoU F1', n['polyiou_f1'], m['polyiou_f1']),
            ('Conf Median', n['conf_median'], m['conf_median']),
            ('Conf IQR (宽度)', n['conf_q75'] - n['conf_q25'], m['conf_q75'] - m['conf_q25']),
            ('总预测框', n['total_boxes'], m['total_boxes']),
            ('PolyIoU TP', n['tp_polyiou'], m['tp_polyiou']),
            ('PolyIoU FP', n['fp_polyiou'], m['fp_polyiou']),
            ('PolyIoU FN', n['fn_polyiou'], m['fn_polyiou']),
        ]
        for label, nv, mv in metrics:
            if isinstance(nv, float):
                diff = nv - mv
                print(f"  {label:<25s} {nv:>15.4f} {mv:>15.4f} {diff:>+15.4f}")
            else:
                diff = nv - mv
                print(f"  {label:<25s} {nv:>15d} {mv:>15d} {diff:>+15d}")

        # 过度自信判定
        conf_width_n = n['conf_q75'] - n['conf_q25']
        conf_width_m = m['conf_q75'] - m['conf_q25']
        print(f"\n  🔍 过度自信判定:")
        print(f"     置信度分布宽度: n={conf_width_n:.4f}, m={conf_width_m:.4f}")
        if conf_width_m < conf_width_n * 0.5:
            print(f"     ✅ m 存在严重过度自信 (分布宽度仅为 n 的 {conf_width_m/conf_width_n*100:.0f}%)")
        else:
            print(f"     ❌ m 不存在明显的过度自信")

    return {}


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  TODO11 V1.3 最终归因验证实验")
    print("  Falsification-Based Root Cause Disambiguation")
    print("=" * 70)
    print(f"  开始时间: {time.ctime()}")
    print(f"  GPU: {DEVICE}")

    all_experiments = {}

    # 实验0: 基线
    baseline = experiment_baseline()
    all_experiments['baseline'] = baseline

    # 实验1: Submission 链路
    sub_chain = experiment_submission_chain(num_images=200)
    all_experiments['submission_chain'] = sub_chain

    # 实验2: Domain Shift
    domain_shift = experiment_domain_shift_robustness(num_images=150)
    all_experiments['domain_shift'] = domain_shift

    # 实验3: Ascend 分析
    ascend = experiment_ascend_analysis()
    all_experiments['ascend_analysis'] = ascend

    # 实验4: 置信度
    conf = experiment_confidence_analysis(baseline)
    all_experiments['confidence'] = conf

    # 保存结果
    out_path = PROJECT_ROOT / 'runs' / 'final_validation_results.json'
    with open(out_path, 'w') as f:
        json.dump(all_experiments, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n{'='*70}")
    print(f"  📁 实验结果: {out_path}")
    print(f"  结束时间: {time.ctime()}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
