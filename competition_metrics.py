#!/usr/bin/env python3
"""
Competition Metrics — 官方比赛评分指标模块
=============================================
独立于 YOLO COCO mAP 评估体系，严格按照官方评分规范实现：

- IoU Threshold = 0.3 固定
- 贪心匹配（每个GT最多匹配1个Pred，每个Pred最多匹配1个GT）
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 × P × R / (P + R)

功能：
- 默认参数评估（conf=0.25, nms=0.7）
- 自动置信度阈值搜索
- 自动 NMS 阈值搜索
- JSON + Markdown 报告生成

用法：
    # CLI 调用
    python competition_metrics.py --weights runs/xxx/weights/best.pt --data dataset_yolo/test

    # 程序化调用
    from competition_metrics import CompetitionEvaluator
    evaluator = CompetitionEvaluator('best.pt', 'dataset_yolo/test')
    result = evaluator.evaluate()
    best = evaluator.search_best_params()
"""

import sys
import json
import time
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Optional

import numpy as np
import torch
from PIL import Image

# ── 确保 ultralytics 可导入 ──
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / 'ultralytics_src'))

from ultralytics import YOLO
from ultralytics.utils.metrics import batch_probiou
from ultralytics.utils.ops import xyxyxyxy2xywhr


# ══════════════════════════════════════════════════════════════════
#  GT 标签加载
# ══════════════════════════════════════════════════════════════════

def load_obb_labels(label_path: Path, img_w: int, img_h: int):
    """
    加载 YOLO OBB 标注文件，转换为像素坐标 xywhr 格式。

    YOLO OBB 标签格式: <cls> <x1> <y1> <x2> <y2> <x3> <y3> <x4> <y4>
    坐标是归一化到 [0,1] 的四边形顶点。

    Args:
        label_path: 标注文件路径
        img_w, img_h: 原始图像宽高（像素）

    Returns:
        bboxes: (M, 5) np.ndarray, xywhr 格式 (像素坐标)
        classes: list[int] 长度 M
    """
    if not label_path.exists():
        return np.empty((0, 5)), []

    polygons = []
    classes = []

    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            cls = int(parts[0])
            coords = [float(x) for x in parts[1:9]]
            # 反归一化到像素坐标
            coords_px = []
            for i in range(0, 8, 2):
                coords_px.append(coords[i] * img_w)
                coords_px.append(coords[i + 1] * img_h)
            classes.append(cls)
            polygons.append(coords_px)

    if not polygons:
        return np.empty((0, 5)), []

    # 四边形 → xywhr (使用与 ultralytics 一致的 cv2.minAreaRect)
    polygons_np = np.array(polygons, dtype=np.float32)
    bboxes_xywhr = xyxyxyxy2xywhr(torch.from_numpy(polygons_np)).numpy()

    return bboxes_xywhr, classes


# ══════════════════════════════════════════════════════════════════
#  匹配与指标计算
# ══════════════════════════════════════════════════════════════════

class CompetitionMetrics:
    """
    比赛评分指标计算器。

    严格按官方规范：
    - IoU = 0.3 固定
    - 贪心匹配（非匈牙利算法，与 YOLO match_predictions 一致）
    - F1 = 2 * P * R / (P + R)
    """

    def __init__(self, iou_threshold: float = 0.3, class_names: Optional[dict] = None):
        self.iou_threshold = iou_threshold
        self.class_names = class_names or {}

    # ── 单张图匹配 ──────────────────────────────────────────

    def match_boxes(
        self,
        gt_bboxes: np.ndarray,    # (M, 5) xywhr
        gt_classes: list,          # (M,)
        pred_bboxes: np.ndarray,   # (N, 5) xywhr
        pred_classes: list,        # (N,)
    ):
        """
        单张图贪心匹配。

        Returns:
            dict:
                'tp': int, 'fp': int, 'fn': int
                'tp_indices', 'fp_indices', 'fn_indices': lists
                'per_class': {cls_name: {'tp','fp','fn'}}
        """
        M, N = len(gt_bboxes), len(pred_bboxes)

        # 空情况
        if M == 0 and N == 0:
            return self._empty_result([], [], set(), set(), set(range(N)), set(range(M)))

        if M == 0:
            return self._empty_result([], pred_classes, set(), set(), set(range(N)), set())

        if N == 0:
            return self._empty_result(gt_classes, [], set(), set(), set(), set(range(M)))

        # 计算 probiou 矩阵 (M, N)
        iou = batch_probiou(
            torch.from_numpy(gt_bboxes).float(),
            torch.from_numpy(pred_bboxes).float(),
        ).cpu().numpy()

        # 类别过滤：仅同类可匹配
        gt_cls_arr = np.array(gt_classes).reshape(-1, 1)   # (M, 1)
        pd_cls_arr = np.array(pred_classes).reshape(1, -1)  # (1, N)
        correct_class = (gt_cls_arr == pd_cls_arr)           # (M, N)

        valid = (iou > self.iou_threshold) & correct_class

        # 贪心匹配：按 IoU 降序
        match_rows, match_cols = np.where(valid)
        if len(match_rows) > 0:
            iou_vals = iou[match_rows, match_cols]
            order = np.argsort(-iou_vals)
            match_rows = match_rows[order]
            match_cols = match_cols[order]

        matched_gt = set()
        matched_pd = set()

        for gi, pi in zip(match_rows, match_cols):
            if gi not in matched_gt and pi not in matched_pd:
                matched_gt.add(gi)
                matched_pd.add(pi)

        tp_indices = list(matched_gt)
        fp_indices = [i for i in range(N) if i not in matched_pd]
        fn_indices = [i for i in range(M) if i not in matched_gt]

        return self._result_from_indices(
            gt_classes, pred_classes, matched_gt, matched_pd,
            tp_indices, fp_indices, fn_indices,
        )

    # ── 指标计算 ──────────────────────────────────────────

    @staticmethod
    def compute_metrics(tp: int, fp: int, fn: int) -> dict:
        """由 TP/FP/FN 计算 Precision, Recall, F1。安全处理除零。"""
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return {
            'tp': int(tp), 'fp': int(fp), 'fn': int(fn),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
        }

    # ── 内部辅助 ──────────────────────────────────────────

    def _empty_result(self, gt_classes, pred_classes, matched_gt, matched_pd, fp_set, fn_set):
        """构造空匹配结果。"""
        tp_indices = list(matched_gt)
        fp_indices = list(fp_set)
        fn_indices = list(fn_set)
        return self._result_from_indices(
            gt_classes, pred_classes, matched_gt, matched_pd,
            tp_indices, fp_indices, fn_indices,
        )

    def _result_from_indices(self, gt_classes, pred_classes, matched_gt, matched_pd,
                             tp_indices, fp_indices, fn_indices):
        """从匹配索引构造完整结果字典。"""
        tp, fp, fn = len(tp_indices), len(fp_indices), len(fn_indices)

        # 逐类统计
        per_class = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
        for i in tp_indices:
            cls = int(gt_classes[i])
            name = self.class_names.get(cls, f'class_{cls}')
            per_class[name]['tp'] += 1
        for i in fp_indices:
            cls = int(pred_classes[i])
            name = self.class_names.get(cls, f'class_{cls}')
            per_class[name]['fp'] += 1
        for i in fn_indices:
            cls = int(gt_classes[i])
            name = self.class_names.get(cls, f'class_{cls}')
            per_class[name]['fn'] += 1

        return {
            'tp': tp, 'fp': fp, 'fn': fn,
            'tp_indices': tp_indices, 'fp_indices': fp_indices, 'fn_indices': fn_indices,
            'per_class': dict(per_class),
        }


# ══════════════════════════════════════════════════════════════════
#  CompetitionEvaluator — 完整评估流程
# ══════════════════════════════════════════════════════════════════

class CompetitionEvaluator:
    """
    比赛评估器。

    封装模型加载、推理、匹配、参数搜索、报告生成全流程。

    Usage:
        evaluator = CompetitionEvaluator('best.pt', 'dataset_yolo/test')
        result = evaluator.evaluate()                  # 默认参数
        best = evaluator.search_best_params()          # 自动搜索最佳参数
        evaluator.generate_report(result, 'output/')   # 生成报告
    """

    def __init__(
        self,
        model_path: str,
        data_dir: str,
        imgsz: int = 800,
        batch: int = 16,
        device: Optional[str] = None,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        self.model = YOLO(str(model_path))
        self.data_dir = Path(data_dir)
        self.imgsz = imgsz
        self.batch = batch
        self.device = device

        self.class_names = self.model.names or {}
        self.competition = CompetitionMetrics(iou_threshold=0.3, class_names=self.class_names)

        # 目录
        self.img_dir = self.data_dir / 'images'
        self.lbl_dir = self.data_dir / 'labels'
        if not self.img_dir.exists():
            raise FileNotFoundError(f"图片目录不存在: {self.img_dir}")

    # ── 图像索引 ──────────────────────────────────────────

    def get_image_list(self) -> list:
        """扫描图片目录，返回排序后的 Path 列表。"""
        exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tif', '*.tiff')
        images = []
        for ext in exts:
            images.extend(self.img_dir.glob(ext))
        return sorted(images)

    # ── 加载全部 GT ──────────────────────────────────────

    def _load_all_gt(self, image_paths: list) -> dict:
        """加载所有图片的 GT 标注。
        Returns: {stem: (bboxes_xywhr, classes_list)}
        """
        all_gts = {}
        for img_path in image_paths:
            lbl_path = self.lbl_dir / f"{img_path.stem}.txt"
            with Image.open(img_path) as im:
                w, h = im.size
            gt_bboxes, gt_classes = load_obb_labels(lbl_path, w, h)
            all_gts[img_path.stem] = (gt_bboxes, gt_classes)
        return all_gts

    # ── 推理（单次）──────────────────────────────────────

    def _predict(self, conf: float, nms_iou: float, verbose: bool = False) -> tuple:
        """执行单次推理，返回 (results_list, inference_time_seconds)。"""
        start = time.time()
        results = self.model.predict(
            source=str(self.img_dir),
            imgsz=self.imgsz,
            batch=self.batch,
            conf=conf,
            iou=nms_iou,
            device=self.device,
            verbose=verbose,
            stream=False,
        )
        elapsed = time.time() - start
        return results, elapsed

    # ── 从 results 中提取预测 ────────────────────────────

    @staticmethod
    def _extract_preds(result) -> tuple:
        """从单个 Results 对象提取 (bboxes_xywhr, classes, confs)。"""
        if result.obb is None or len(result.obb.cls) == 0:
            return np.empty((0, 5)), np.array([], dtype=int), np.array([])
        bboxes = result.obb.xywhr.cpu().numpy()
        classes = result.obb.cls.cpu().numpy().astype(int)
        confs = result.obb.conf.cpu().numpy()
        return bboxes, classes, confs

    # ── 匹配所有图片 ─────────────────────────────────────

    def _match_all(self, results, all_gts: dict, conf_filter: Optional[float] = None) -> dict:
        """
        对所有图片执行匹配并累加指标。

        Args:
            results: model.predict() 返回的 Results 列表
            all_gts: {stem: (bboxes, classes)}
            conf_filter: 如果设置，仅保留 conf > conf_filter 的预测

        Returns:
            {'tp': int, 'fp': int, 'fn': int,
             'per_class': {name: {'tp','fp','fn'}},
             'num_images': int}
        """
        total_tp = total_fp = total_fn = 0
        per_class_acc = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})

        for result in results:
            stem = Path(result.path).stem
            gt_bboxes, gt_classes = all_gts.get(stem, (np.empty((0, 5)), []))

            pred_bboxes, pred_classes, pred_confs = self._extract_preds(result)

            # 置信度过滤
            if conf_filter is not None and len(pred_confs) > 0:
                keep = pred_confs > conf_filter
                pred_bboxes = pred_bboxes[keep]
                pred_classes = pred_classes[keep]
                pred_confs = pred_confs[keep]

            # ── 过滤 class 10 (other 拒绝类): 不参与 F1 计算 ──
            nc_model = len(self.class_names)
            if nc_model >= 11:
                other_cls = nc_model - 1
                if len(pred_classes) > 0:
                    keep_p = pred_classes != other_cls
                    pred_bboxes = pred_bboxes[keep_p]
                    pred_classes = pred_classes[keep_p]
                if len(gt_classes) > 0:
                    keep_g = np.array(gt_classes) != other_cls
                    gt_bboxes = gt_bboxes[keep_g]
                    gt_classes = [c for c, k in zip(gt_classes, keep_g) if k]

            match = self.competition.match_boxes(
                gt_bboxes, list(gt_classes),
                pred_bboxes, list(pred_classes),
            )

            total_tp += match['tp']
            total_fp += match['fp']
            total_fn += match['fn']

            for cls_name, counts in match['per_class'].items():
                per_class_acc[cls_name]['tp'] += counts['tp']
                per_class_acc[cls_name]['fp'] += counts['fp']
                per_class_acc[cls_name]['fn'] += counts['fn']

        return {
            'tp': total_tp, 'fp': total_fp, 'fn': total_fn,
            'per_class': dict(per_class_acc),
        }

    # ═══════════════════════════════════════════════════════
    #  公开 API
    # ═══════════════════════════════════════════════════════

    def evaluate(
        self,
        conf: float = 0.25,
        nms_iou: float = 0.7,
        verbose: bool = True,
    ) -> dict:
        """
        单次评估：推理 + Competition Metrics 计算。

        Args:
            conf: 置信度阈值
            nms_iou: NMS IoU 阈值
            verbose: 是否打印结果

        Returns:
            dict 包含 overall / per_class / config / inference_time / fps 等
        """
        image_paths = self.get_image_list()
        if not image_paths:
            raise FileNotFoundError(f"{self.img_dir} 下无图片")

        if verbose:
            print(f"📂 {self.img_dir}")
            print(f"🖼️  {len(image_paths)} 张图片")
            print(f"⚙️  conf={conf}, nms_iou={nms_iou}, imgsz={self.imgsz}")
            print()

        # 加载 GT
        all_gts = self._load_all_gt(image_paths)

        # 推理
        if verbose:
            print("🔍 推理中...", end=" ", flush=True)
        results, elapsed = self._predict(conf=conf, nms_iou=nms_iou)
        if verbose:
            print(f"完成 ({elapsed:.1f}s)")

        # 匹配
        match = self._match_all(results, all_gts)

        # 计算指标
        overall = self.competition.compute_metrics(match['tp'], match['fp'], match['fn'])
        per_class = {
            name: self.competition.compute_metrics(c['tp'], c['fp'], c['fn'])
            for name, c in sorted(match['per_class'].items())
        }

        result = {
            'config': {
                'conf': conf,
                'nms_iou': nms_iou,
                'imgsz': self.imgsz,
                'iou_threshold': self.competition.iou_threshold,
            },
            'overall': overall,
            'per_class': per_class,
            'inference_time': elapsed,
            'fps': len(image_paths) / elapsed if elapsed > 0 else 0.0,
            'num_images': len(image_paths),
        }

        if verbose:
            self._print_results(result)

        return result

    def search_confidence(
        self,
        nms_iou: float = 0.7,
        conf_range: Optional[list] = None,
        verbose: bool = True,
    ) -> tuple:
        """
        搜索最佳置信度阈值。

        策略：用低 conf (0.01) 推理一次，然后在不同 conf 下过滤预测并重新匹配。
        不需要重新推理，非常快。

        Returns:
            (best_conf, best_f1, all_results_list)
        """
        if conf_range is None:
            conf_range = (
                list(np.arange(0.01, 0.10, 0.02))
                + list(np.arange(0.10, 0.50, 0.05))
                + list(np.arange(0.50, 0.95, 0.10))
            )

        if verbose:
            print(f"\n🔍 搜索最佳 Confidence Threshold (nms={nms_iou})")
            print(f"   范围: {min(conf_range):.2f} ~ {max(conf_range):.2f} ({len(conf_range)} 个值)")

        image_paths = self.get_image_list()
        all_gts = self._load_all_gt(image_paths)

        # 一次性用低 conf 推理，获取全部候选预测
        if verbose:
            print("   ⏳ 低阈值推理 (conf=0.01)...", end=" ", flush=True)
        results, _ = self._predict(conf=0.01, nms_iou=nms_iou)
        if verbose:
            print("完成")

        best_f1 = -1.0
        best_conf = 0.25
        all_results = []

        for conf in conf_range:
            match = self._match_all(results, all_gts, conf_filter=conf)
            m = self.competition.compute_metrics(match['tp'], match['fp'], match['fn'])
            all_results.append({
                'conf': round(conf, 4),
                'f1': m['f1'],
                'precision': m['precision'],
                'recall': m['recall'],
                'tp': m['tp'], 'fp': m['fp'], 'fn': m['fn'],
            })

            if m['f1'] > best_f1:
                best_f1 = m['f1']
                best_conf = conf

            if verbose:
                marker = ' ⭐' if m['f1'] == best_f1 else ''
                print(f"   conf={conf:.2f}  P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}{marker}")

        if verbose:
            print(f"\n   🏆 Best conf={best_conf:.2f}  F1={best_f1:.4f}")

        return best_conf, best_f1, all_results

    def search_nms(
        self,
        best_conf: Optional[float] = None,
        nms_range: Optional[list] = None,
        verbose: bool = True,
    ) -> tuple:
        """
        搜索最佳 NMS 阈值。

        策略：每个 NMS 值需要重新推理（NMS 影响哪些框被保留）。

        Returns:
            (best_nms, best_f1, all_results_list)
        """
        if best_conf is None:
            best_conf, _, _ = self.search_confidence(verbose=verbose)

        if nms_range is None:
            nms_range = list(np.arange(0.30, 0.95, 0.05))

        if verbose:
            print(f"\n🔍 搜索最佳 NMS Threshold (conf={best_conf:.2f})")
            print(f"   范围: {min(nms_range):.2f} ~ {max(nms_range):.2f} ({len(nms_range)} 个值)")

        image_paths = self.get_image_list()
        all_gts = self._load_all_gt(image_paths)

        best_f1 = -1.0
        best_nms = 0.7
        all_results = []

        for nms_val in nms_range:
            if verbose:
                print(f"   nms={nms_val:.2f}...", end=" ", flush=True)
            results, elapsed = self._predict(conf=best_conf, nms_iou=nms_val)
            match = self._match_all(results, all_gts)
            m = self.competition.compute_metrics(match['tp'], match['fp'], match['fn'])
            all_results.append({
                'nms': round(nms_val, 4),
                'f1': m['f1'],
                'precision': m['precision'],
                'recall': m['recall'],
                'tp': m['tp'], 'fp': m['fp'], 'fn': m['fn'],
            })

            if m['f1'] > best_f1:
                best_f1 = m['f1']
                best_nms = nms_val

            if verbose:
                marker = ' ⭐' if m['f1'] == best_f1 else ''
                print(f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}{marker}")

        if verbose:
            print(f"\n   🏆 Best nms={best_nms:.2f}  F1={best_f1:.4f}")

        return best_nms, best_f1, all_results

    def search_best_params(
        self,
        verbose: bool = True,
    ) -> dict:
        """
        联合搜索最佳 (conf, nms) 组合。

        流程：先搜 conf（不重复推理），再搜 nms（每个值推理一次）。

        Returns:
            {'best_conf': ..., 'best_nms': ..., 'best_f1': ...,
             'conf_search': [...], 'nms_search': [...], 'final': {...}}
        """
        header = "🏆 Competition Metrics — 最佳参数搜索"
        print()
        print("=" * 60)
        print(f"  {header}")
        print("=" * 60)

        # Step 1: 搜索置信度（一次推理）
        best_conf, _, conf_results = self.search_confidence(verbose=verbose)

        # Step 2: 搜索 NMS（每次推理）
        best_nms, _, nms_results = self.search_nms(best_conf=best_conf, verbose=verbose)

        # Step 3: 最终评估
        print(f"\n{'='*60}")
        print(f"  📊 最终评估 (conf={best_conf:.2f}, nms={best_nms:.2f})")
        print(f"{'='*60}")
        final_result = self.evaluate(conf=best_conf, nms_iou=best_nms, verbose=True)

        return {
            'best_conf': best_conf,
            'best_nms': best_nms,
            'best_f1': final_result['overall']['f1'],
            'conf_search': conf_results,
            'nms_search': nms_results,
            'final': final_result,
        }

    # ═══════════════════════════════════════════════════════
    #  报告生成
    # ═══════════════════════════════════════════════════════

    def generate_report(
        self,
        result: dict,
        output_dir: str,
        label: str = '',
    ) -> tuple:
        """
        生成 competition_report.md + competition_metrics.json。

        Args:
            result: evaluate() 或 search_best_params()['final'] 的返回值
            output_dir: 输出目录
            label: 文件名后缀（如 '_ep75'）

        Returns:
            (md_path, json_path)
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        overall = result['overall']
        cfg = result.get('config', {})
        model_name = self.model_path.stem

        # ── JSON ──
        json_path = output_dir / f'competition_metrics{label}.json'
        with open(json_path, 'w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False, default=str)
        print(f"\n📁 JSON → {json_path}")

        # ── Markdown ──
        md_path = output_dir / f'competition_report{label}.md'

        lines = [
            f"# Competition Report",
            f"",
            f"| 项目 | 值 |",
            f"|------|-----|",
            f"| 模型 | `{model_name}` |",
            f"| 数据集 | `{self.img_dir}` |",
            f"| 图片数 | {result['num_images']} |",
            f"| conf | {cfg.get('conf', 'N/A')} |",
            f"| nms_iou | {cfg.get('nms_iou', 'N/A')} |",
            f"| imgsz | {cfg.get('imgsz', 'N/A')} |",
            f"| IoU Threshold | {cfg.get('iou_threshold', 0.3)} |",
            f"",
            f"## Overall",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| TP | {overall['tp']} |",
            f"| FP | {overall['fp']} |",
            f"| FN | {overall['fn']} |",
            f"| Precision | {overall['precision']:.4f} |",
            f"| Recall | {overall['recall']:.4f} |",
            f"| **Official F1** | **{overall['f1']:.4f}** |",
            f"| Inference Time | {result['inference_time']:.2f} s |",
            f"| FPS | {result['fps']:.1f} |",
            f"",
            f"## Per Class",
            f"",
            f"| Class | TP | FP | FN | Precision | Recall | F1 |",
            f"|-------|----|----|----|-----------|--------|-----|",
        ]

        if result.get('per_class'):
            for cls_name, cm in result['per_class'].items():
                lines.append(
                    f"| {cls_name} | {cm['tp']} | {cm['fp']} | {cm['fn']} "
                    f"| {cm['precision']:.4f} | {cm['recall']:.4f} | {cm['f1']:.4f} |"
                )

        lines += [
            "",
            "---",
            f"*Generated by `competition_metrics.py` at {time.strftime('%Y-%m-%d %H:%M:%S')}*",
        ]

        with open(md_path, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        print(f"📁 Report → {md_path}")

        return str(md_path), str(json_path)

    # ═══════════════════════════════════════════════════════
    #  输出格式化
    # ═══════════════════════════════════════════════════════

    def _print_results(self, result: dict):
        """打印 Competition Metrics 到控制台。"""
        m = result['overall']
        print()
        print("=" * 50)
        print("  Competition Metrics")
        print("=" * 50)
        print(f"  IoU Threshold : 0.30")
        print()
        print(f"  TP : {m['tp']:>8}")
        print(f"  FP : {m['fp']:>8}")
        print(f"  FN : {m['fn']:>8}")
        print(f"  ─────────────────────")
        print(f"  Precision : {m['precision']:.4f}")
        print(f"  Recall    : {m['recall']:.4f}")
        print(f"  ═════════════════════")
        print(f"  🏆 Official F1 : {m['f1']:.4f}")
        print(f"  ═════════════════════")
        print(f"  Inference Time : {result['inference_time']:.2f} s")
        print(f"  FPS            : {result['fps']:.1f}")
        print(f"  Images         : {result['num_images']}")
        print("=" * 50)
        print(f"  Official Competition Score: {m['f1']:.4f} (F1)")
        print("=" * 50)

        # Per-Class 表格
        if result.get('per_class'):
            print()
            header = f"  {'Class':<20s} {'TP':>6s} {'FP':>6s} {'FN':>6s} {'P':>8s} {'R':>8s} {'F1':>8s}"
            print(header)
            print(f"  {'-'*20} {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8}")
            for cls_name, cm in result['per_class'].items():
                print(
                    f"  {cls_name:<20s} {cm['tp']:>6d} {cm['fp']:>6d} {cm['fn']:>6d} "
                    f"{cm['precision']:>8.4f} {cm['recall']:>8.4f} {cm['f1']:>8.4f}"
                )


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Competition Metrics — 官方比赛评分评估 (IoU=0.3, F1)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 默认参数评估
    python competition_metrics.py --weights best.pt --data dataset_yolo/test

    # 自定义参数
    python competition_metrics.py --weights best.pt --data dataset_yolo/test --conf 0.3 --nms 0.5

    # 自动搜索最佳参数（会重新推理多次用于 NMS 搜索）
    python competition_metrics.py --weights best.pt --data dataset_yolo/test --search

    # 跳过搜索，只用默认值
    python competition_metrics.py --weights best.pt --data dataset_yolo/test --no-search
        """)

    parser.add_argument('--weights', type=str, required=True, help='模型权重路径 (.pt)')
    parser.add_argument('--data', type=str, required=True, help='数据集目录 (包含 images/ 和 labels/)')
    parser.add_argument('--imgsz', type=int, default=800, help='推理图像尺寸 (default: 800)')
    parser.add_argument('--batch', type=int, default=16, help='批量大小 (default: 16)')
    parser.add_argument('--conf', type=float, default=None, help='置信度阈值 (不指定则自动搜索)')
    parser.add_argument('--nms', type=float, default=None, help='NMS IoU 阈值 (不指定则自动搜索)')
    parser.add_argument('--device', type=str, default=None, help='设备 (如 cuda:0)')
    parser.add_argument('--output', type=str, default=None, help='输出目录 (默认: 权重所在目录)')
    parser.add_argument('--label', type=str, default='', help='输出文件标签')
    parser.add_argument('--search', action='store_true', default=False, help='强制搜索最佳参数')
    parser.add_argument('--no-search', action='store_true', default=False, help='跳过参数搜索，使用默认值')

    args = parser.parse_args()

    # 输出目录
    weights_path = Path(args.weights).resolve()
    output_dir = args.output or str(weights_path.parent.parent)

    evaluator = CompetitionEvaluator(
        model_path=str(weights_path),
        data_dir=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )

    print("=" * 60)
    print("  🏆 Competition Metrics Evaluator")
    print("=" * 60)
    print(f"  模型: {weights_path}")
    print(f"  数据: {args.data}")
    print(f"  输出: {output_dir}")

    if args.search or (args.conf is None and args.nms is None and not args.no_search):
        # 自动搜索
        print(f"  模式: 自动搜索最佳参数")
        best = evaluator.search_best_params(verbose=True)

        # 保存搜索记录
        search_path = Path(output_dir) / f'competition_search{args.label}.json'
        search_data = {k: v for k, v in best.items() if k != 'final'}
        with open(search_path, 'w') as f:
            json.dump(search_data, f, indent=2, ensure_ascii=False, default=str)
        print(f"📁 搜索记录 → {search_path}")

        # 最终报告
        evaluator.generate_report(best['final'], output_dir, args.label)
    else:
        # 使用指定参数
        conf = args.conf if args.conf is not None else 0.25
        nms = args.nms if args.nms is not None else 0.7
        print(f"  模式: 固定参数 (conf={conf}, nms={nms})")
        result = evaluator.evaluate(conf=conf, nms_iou=nms, verbose=True)
        evaluator.generate_report(result, output_dir, args.label)

    print("\n✅ 评估完成!")


if __name__ == '__main__':
    main()
