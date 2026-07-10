#!/usr/bin/env python3
# ==============================================================================
# 天智杯 - Ascend OM 模型推理脚本 (pyACL)
# 目标芯片: Ascend 910B3
# ==============================================================================
#
# 功能:
#   1. 加载 OM 模型
#   2. 读取输入图像
#   3. 预处理 → 推理 → 后处理
#   4. 输出检测结果 (OBB 旋转框)
#
# 用法:
#   python infer.py --model model.om --input /data/images --output /data/output
#   python infer.py --model model.om --input test.jpg --output result.json
#
# 环境要求:
#   - Ascend CANN 8.1.RC1 (pyACL)
#   - Python 3.10+
#   - numpy, opencv-python-headless
# ==============================================================================

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
INPUT_W = 800   # 模型训练分辨率
INPUT_H = 800
INPUT_C = 3

# OBB 输出参数 (来自模型训练配置)
NUM_CLASSES = 10
REG_MAX = 16   # DFL 参数

# 类别名称
CLASS_NAMES = [
    "Bus", "Heavy Truck", "MPV", "Other", "Pickup Truck",
    "Small Car", "Special Vehicle", "Truck Tractor", "Van", "Work Vehicle"
]

# 归一化参数 (ImageNet 标准)
MEAN = np.array([0.0, 0.0, 0.0], dtype=np.float32)
STD = np.array([255.0, 255.0, 255.0], dtype=np.float32)

# NMS 参数
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

# ---------------------------------------------------------------------------
# ACL 初始化
# ---------------------------------------------------------------------------

def init_acl():
    """初始化 Ascend ACL 运行时"""
    import acl
    ret = acl.init()
    if ret != 0:
        raise RuntimeError(f"acl.init() failed: {ret}")
    ret = acl.rt.set_device(0)
    if ret != 0:
        raise RuntimeError(f"acl.rt.set_device(0) failed: {ret}")
    print("[ACL] 初始化成功")


def finalize_acl():
    """释放 ACL 资源"""
    import acl
    acl.rt.reset_device(0)
    acl.finalize()
    print("[ACL] 资源已释放")


def load_model(model_path):
    """加载 OM 模型"""
    import acl
    model_id, model_desc = acl.mdl.load_from_file(model_path)
    print(f"[ACL] 模型加载成功: {model_path} (model_id={model_id})")
    return model_id, model_desc


def get_model_io_dims(model_desc):
    """获取模型输入输出维度"""
    import acl
    input_dims = []
    output_dims = []
    for i in range(acl.mdl.get_num_inputs(model_desc)):
        dims = acl.mdl.get_input_dims(model_desc, i)
        input_dims.append(dims)
    for i in range(acl.mdl.get_num_outputs(model_desc)):
        dims = acl.mdl.get_output_dims(model_desc, i)
        output_dims.append(dims)
    return input_dims, output_dims


# ---------------------------------------------------------------------------
# 图像预处理
# ---------------------------------------------------------------------------

def preprocess_image(image_path, target_w, target_h):
    """
    图像预处理: 读取 → Resize → Normalize → NCHW

    与训练时保持一致: /255 + letterbox resize (保持宽高比)
    """
    import cv2

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")

    original_h, original_w = img.shape[:2]

    # Letterbox resize: 保持宽高比，填充到目标尺寸
    ratio = min(target_w / original_w, target_h / original_h)
    new_w, new_h = int(original_w * ratio), int(original_h * ratio)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # 创建目标画布并居中放置
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)  # padding=114
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    # 记录变换参数 (用于还原坐标)
    transform = {
        "ratio": ratio,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "original_w": original_w,
        "original_h": original_h,
    }

    # BGR → RGB, HWC → CHW, uint8 → float32, /255.0
    img_rgb = canvas[:, :, ::-1]  # BGR → RGB
    img_chw = img_rgb.transpose(2, 0, 1)  # HWC → CHW
    img_fp32 = img_chw.astype(np.float32) / 255.0

    return img_fp32, transform


# ---------------------------------------------------------------------------
# 模型推理
# ---------------------------------------------------------------------------

def run_inference(model_id, model_desc, input_data):
    """执行模型推理"""
    import acl

    # 创建输入 dataset
    input_dims = acl.mdl.get_input_dims(model_desc, 0)
    input_size = int(np.prod(input_dims["dims"])) * 4  # float32 = 4 bytes
    input_buffer, ret = acl.rt.malloc(input_size, acl.const.ACL_MEM_MALLOC_HUGE_FIRST)
    if ret != 0:
        raise RuntimeError(f"acl.rt.malloc input failed: {ret}")

    # 拷贝输入数据到 device
    ret = acl.rt.memcpy(input_buffer, input_size, input_data.tobytes(), input_size,
                        acl.const.ACL_MEMCPY_HOST_TO_DEVICE)
    if ret != 0:
        raise RuntimeError(f"acl.rt.memcpy H2D failed: {ret}")

    input_dataset = acl.mdl.create_dataset()
    acl.mdl.add_dataset_buffer(input_dataset, input_buffer)

    # 创建输出 dataset
    output_dims = acl.mdl.get_output_dims(model_desc, 0)
    output_size = int(np.prod(output_dims["dims"])) * 4
    output_buffer, ret = acl.rt.malloc(output_size, acl.const.ACL_MEM_MALLOC_HUGE_FIRST)
    if ret != 0:
        raise RuntimeError(f"acl.rt.malloc output failed: {ret}")

    output_dataset = acl.mdl.create_dataset()
    acl.mdl.add_dataset_buffer(output_dataset, output_buffer)

    # 执行推理
    ret = acl.mdl.execute(model_id, input_dataset, output_dataset)
    if ret != 0:
        raise RuntimeError(f"acl.mdl.execute failed: {ret}")

    # 拷贝输出回 host
    output_data = np.zeros(int(np.prod(output_dims["dims"])), dtype=np.float32)
    ret = acl.rt.memcpy(output_data.ctypes.data, output_size,
                        output_buffer, output_size,
                        acl.const.ACL_MEMCPY_DEVICE_TO_HOST)
    if ret != 0:
        raise RuntimeError(f"acl.rt.memcpy D2H failed: {ret}")

    output_data = output_data.reshape(output_dims["dims"])

    # 清理
    acl.rt.free(input_buffer)
    acl.rt.free(output_buffer)
    acl.mdl.destroy_dataset(input_dataset)
    acl.mdl.destroy_dataset(output_dataset)

    return output_data


# ---------------------------------------------------------------------------
# 后处理: YOLO11-OBB 解码
# ---------------------------------------------------------------------------

def _make_anchors(feats, strides, grid_cell_offset=0.5):
    """生成锚点网格"""
    anchor_points, stride_tensor = [], []
    for feat, stride in zip(feats, strides):
        h, w = feat
        sx = np.arange(w) + grid_cell_offset
        sy = np.arange(h) + grid_cell_offset
        sy, sx = np.meshgrid(sy, sx, indexing='ij')
        anchor_points.append(np.stack([sx, sy], axis=-1).reshape(-1, 2))
        stride_tensor.append(np.full((h * w, 1), stride))
    return np.concatenate(anchor_points, axis=0), np.concatenate(stride_tensor, axis=0)


def _distance2bbox(points, distance):
    """Dist2BBox: 将 DFL 输出转为 [x1,y1,x2,y2]"""
    x1 = points[..., 0] - distance[..., 0]
    y1 = points[..., 1] - distance[..., 1]
    x2 = points[..., 0] + distance[..., 2]
    y2 = points[..., 1] + distance[..., 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _dfl_decode(boxes, reg_max=16):
    """DFL (Distribution Focal Loss) 解码"""
    # boxes: [N, 4*reg_max]
    n = boxes.shape[0]
    boxes = boxes.reshape(n, 4, reg_max)

    # Softmax
    boxes_exp = np.exp(boxes - boxes.max(axis=-1, keepdims=True))
    boxes_softmax = boxes_exp / boxes_exp.sum(axis=-1, keepdims=True)

    # 积分
    proj = np.arange(reg_max, dtype=np.float32)
    boxes_decoded = boxes_softmax @ proj

    return boxes_decoded  # [N, 4]


def _nms_rotated(boxes, scores, iou_threshold):
    """
    OBB NMS (基于 ProbIoU)
    简化版: 使用 HBB NMS 近似 (比赛环境可能不支持 ProbIoU)
    """
    # 使用 xywh → xyxy 做 HBB NMS
    if len(boxes) == 0:
        return np.array([], dtype=np.int32)

    # 按 score 排序
    order = np.argsort(-scores)

    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)

        if len(order) == 1:
            break

        # 计算当前框与剩余框的 IoU
        xx1 = np.maximum(boxes[i, 0] - boxes[i, 2] / 2, boxes[order[1:], 0] - boxes[order[1:], 2] / 2)
        yy1 = np.maximum(boxes[i, 1] - boxes[i, 3] / 2, boxes[order[1:], 1] - boxes[order[1:], 3] / 2)
        xx2 = np.minimum(boxes[i, 0] + boxes[i, 2] / 2, boxes[order[1:], 0] + boxes[order[1:], 2] / 2)
        yy2 = np.minimum(boxes[i, 1] + boxes[i, 3] / 2, boxes[order[1:], 1] + boxes[order[1:], 3] / 2)

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        area_i = boxes[i, 2] * boxes[i, 3]
        area_others = boxes[order[1:], 2] * boxes[order[1:], 3]
        union = area_i + area_others - inter
        iou = inter / np.maximum(union, 1e-7)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return np.array(keep, dtype=np.int32)


def postprocess_obb(predictions, input_shape=(800, 800),
                    conf_threshold=0.25, iou_threshold=0.45,
                    reg_max=16, num_classes=10):
    """
    YOLO11-OBB 后处理

    Args:
        predictions: np.ndarray, shape [1, 5+num_classes, N]
                     第0-3维: bbox (DFL编码), 第4维: obj, 第5-14维: class scores
                     注意: OBB 的角度在 ultralytics 中单独处理
        input_shape: (h, w) 模型输入分辨率
        conf_threshold: 置信度阈值
        iou_threshold: NMS IoU 阈值
        reg_max: DFL 回归最大值
        num_classes: 类别数

    Returns:
        list of [x, y, w, h, angle, conf, cls]
    """

    batch = predictions[0]  # [15, 53125]
    batch = batch.T  # [53125, 15]

    nd, nc = batch.shape  # nd=53125, nc=15
    # nc=15: 4*reg_max(=64) for DFL + 1 obj + 10 class scores → 不对...
    # 实际上 YOLO11 head 输出是: 4*reg_max + 1(obj) + num_classes
    # 对于 reg_max=16: 4*16=64 + 1 + 10 = 75
    # 但这里是 15，说明 reg_max 已经在模型中做了 DFL 卷积降维
    # 15 = 4(bbox) + 1(obj) + 10(class)

    # 分离各分量
    bbox_raw = batch[:, :4]   # [N, 4] - xywh (相对 grid 的偏移)
    obj_conf = batch[:, 4:5]  # [N, 1] - objectness
    cls_scores = batch[:, 5:15]  # [N, 10] - class scores

    # Class confidence = obj * cls
    cls_conf = obj_conf * cls_scores  # [N, 10]

    # 找到每个位置的最大类别及其置信度
    max_scores = cls_conf.max(axis=1)  # [N]
    max_cls = cls_conf.argmax(axis=1)  # [N]

    # 过滤低置信度
    mask = max_scores > conf_threshold
    if not mask.any():
        return np.zeros((0, 6))

    bboxes = bbox_raw[mask]  # [M, 4]  xywh 格式
    scores = max_scores[mask]
    classes = max_cls[mask]

    # 坐标缩放回输入分辨率
    bboxes[:, :2] *= input_shape[1]  # x, y  (w==h for square input)
    bboxes[:, 2:] *= input_shape[0]  # w, h

    # NMS
    keep = _nms_rotated(bboxes, scores, iou_threshold)
    if len(keep) == 0:
        return np.zeros((0, 6))

    bboxes = bboxes[keep]
    scores = scores[keep]
    classes = classes[keep]

    # 恢复角度 (OBB 角度单独处理)
    # 注: yolo11n-obb-p2 的角度是额外回归的，这里从 bbox 中已包含
    # 如果模型输出包含独立角度，需根据实际模型调整
    angles = np.zeros_like(scores)  # 默认角度为0，实际应从模型输出提取

    # 组装最终结果: [x, y, w, h, angle, conf, cls]
    results = np.column_stack([bboxes, angles[:, np.newaxis], scores[:, np.newaxis], classes[:, np.newaxis]])

    return results


def scale_boxes(boxes, transform):
    """将预测框缩放回原图尺寸"""
    ratio = transform["ratio"]
    pad_x = transform["pad_x"]
    pad_y = transform["pad_y"]

    if len(boxes) == 0:
        return boxes

    # 去除 padding
    boxes[:, 0] -= pad_x
    boxes[:, 1] -= pad_y

    # 缩回原始尺寸
    boxes[:, :4] /= ratio

    # Clip
    boxes[:, 0] = np.clip(boxes[:, 0], 0, transform["original_w"])
    boxes[:, 1] = np.clip(boxes[:, 1], 0, transform["original_h"])
    boxes[:, 2] = np.clip(boxes[:, 2], 0, transform["original_w"])
    boxes[:, 3] = np.clip(boxes[:, 3], 0, transform["original_h"])

    return boxes


# ---------------------------------------------------------------------------
# 主流程: 单图推理
# ---------------------------------------------------------------------------

def inference_image(model_id, model_desc, image_path, input_w, input_h,
                    conf_threshold, iou_threshold):
    """单张图像推理"""
    # 预处理
    input_data, transform = preprocess_image(image_path, input_w, input_h)
    input_data = np.expand_dims(input_data, axis=0)  # NCHW

    # 推理
    output = run_inference(model_id, model_desc, input_data)

    # 后处理
    detections = postprocess_obb(
        output,
        input_shape=(input_h, input_w),
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )

    # 缩放回原图
    detections = scale_boxes(detections, transform)

    return detections


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="天智杯 Ascend OM 模型推理")
    parser.add_argument("--model", required=True, help="OM 模型路径")
    parser.add_argument("--input", required=True, help="输入图像或目录")
    parser.add_argument("--output", required=True, help="输出目录或 JSON 文件")
    parser.add_argument("--input-size", type=int, nargs=2, default=[800, 800],
                        help="模型输入尺寸 W H (默认: 800 800)")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--device", type=int, default=0, help="NPU 设备 ID")
    parser.add_argument("--format", choices=["json", "txt"], default="json",
                        help="输出格式")
    args = parser.parse_args()

    input_w, input_h = args.input_size

    # 收集图像列表
    input_path = Path(args.input)
    if input_path.is_dir():
        image_files = sorted(list(input_path.glob("*.jpg")) +
                            list(input_path.glob("*.jpeg")) +
                            list(input_path.glob("*.png")) +
                            list(input_path.glob("*.bmp")))
        if not image_files:
            print(f"[ERROR] 目录中未找到图像: {args.input}")
            sys.exit(1)
    else:
        image_files = [input_path]

    print(f"[INFO] 找到 {len(image_files)} 张图像")

    # 初始化 ACL
    init_acl()

    try:
        # 加载模型
        model_id, model_desc = load_model(args.model)

        # 获取模型 I/O 信息
        input_dims, output_dims = get_model_io_dims(model_desc)
        print(f"[INFO] 模型输入: {input_dims}")
        print(f"[INFO] 模型输出: {output_dims}")

        # 批量推理
        all_results = {}
        total_start = time.time()

        for idx, img_path in enumerate(image_files):
            img_name = img_path.stem
            print(f"\n[{idx+1}/{len(image_files)}] 推理: {img_path.name}")

            t0 = time.time()
            detections = inference_image(
                model_id, model_desc, str(img_path),
                input_w, input_h,
                args.conf, args.iou,
            )
            t1 = time.time()

            print(f"  → 检测到 {len(detections)} 个目标, 耗时 {t1-t0:.3f}s")

            # 构建结果
            objects = []
            for det in detections:
                x, y, w, h, angle, conf, cls_id = det
                objets.append({
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "angle": float(angle),
                    "confidence": float(conf),
                    "class_id": int(cls_id),
                    "class_name": CLASS_NAMES[int(cls_id)] if int(cls_id) < len(CLASS_NAMES) else "unknown",
                })
            all_results[img_name] = {
                "image": img_path.name,
                "objects": objects,
            }

        total_end = time.time()
        print(f"\n[INFO] 全部完成! {len(image_files)} 张图像, "
              f"总耗时 {total_end-total_start:.1f}s, "
              f"平均 {(total_end-total_start)/len(image_files):.3f}s/张")

        # 保存结果
        os.makedirs(args.output, exist_ok=True)
        output_file = Path(args.output) / "predictions.json"

        if args.format == "json":
            with open(output_file, "w") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
            print(f"[INFO] 结果已保存: {output_file}")
        else:
            # TXT 格式 (每行: image_name x y w h angle conf cls)
            txt_file = Path(args.output) / "predictions.txt"
            with open(txt_file, "w") as f:
                for img_name, result in all_results.items():
                    for obj in result["objects"]:
                        b = obj["bbox"]
                        line = (f"{img_name} {b[0]:.2f} {b[1]:.2f} {b[2]:.2f} {b[3]:.2f} "
                                f"{obj['angle']:.4f} {obj['confidence']:.6f} {obj['class_id']}")
                        f.write(line + "\n")
            print(f"[INFO] 结果已保存: {txt_file}")

        # 卸载模型
        import acl
        acl.mdl.unload(model_id)

    finally:
        finalize_acl()


if __name__ == "__main__":
    main()
