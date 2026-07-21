# 本地 val 与官方成绩对照表

> 统计时间：2026-07-20 | 所有指标来自各实验 results.csv 最后一行（或指定 epoch 行）

---

## 一、已提交官方评测的模型

| 模型 | 架构 | 数据 | 本地 mAP50-95 | 本地 comp_f1 | 官方分 | 备注 |
|------|------|------|:---:|:---:|:---:|------|
| b72-2 ep652 | yolo11m-obb 21M | +FAIR1M 11cls | **?** | **?** | **43.63** 🏆 | 未收敛，无本地日志 |
| b72-2 ep848 | yolo11m-obb 21M | +FAIR1M 11cls | **?** | **?** | 40.12 | 收敛，无本地日志 |
| finetune_v2 ep179 | yolo11m-obb 21M | +FAIR1M 11cls | 0.866 | 0.927 | 38.55 | 计划500ep，只跑了179ep |
| YOLO26m (hd) | YOLO26m-OBB ~25M | 原始 10cls | — | 0.752 | 33.39 | 训练1024，推理1280 |
| yolo11n exp6_ep75 | yolo11n-obb-p2 2.7M | 原始 10cls | 0.412 | 0.790 | 29.80 | 续训25ep，P2检测头 |
| enhanced_m_1500ep | yolo11m-obb 21M | 原始 11cls | 0.606 | 0.829 | 23.80 ⚠️ | 11类训练→10类推理，部署事故 |

---

## 二、仅本地评估（未提交）

| 模型 | 架构 | 数据 | 本地 mAP50-95 | 本地 comp_f1 | 备注 |
|------|------|------|:---:|:---:|------|
| b72 父 ep652 | yolo11m-obb 21M | +FAIR1M 11cls | 0.790 | 0.833 | 父实验中途 |
| b72 父 ep848 | yolo11m-obb 21M | +FAIR1M 11cls | 0.809 | 0.863 | 父实验中途 |
| b72 父 ep1500 | yolo11m-obb 21M | +FAIR1M 11cls | 0.863 | 0.927 | 父实验终点 |
| exp01_pseudo-2 | yolo11m-obb 21M | +FAIR1M + 伪标签 11cls | 0.881 | 0.927 | 自监督实验 |
| exp01_final_submit-3 | yolo11m-obb 21M | +FAIR1M + 伪标签 + test真标签 11cls | 0.875 | 0.965 | 最终提交候选 |

---

## 三、训练中的实验

| 模型 | 架构 | 数据 | 当前 epoch | 本地 mAP50-95 | 本地 comp_f1 |
|------|------|------|:---:|:---:|:---:|
| enhanced_m_10cls_b72_700ep | yolo11m-obb 21M | +FAIR1M 10cls (去other) | ~130 | 建设中 | 建设中 |
| enhanced_m_11cls_b72_700ep-2 | yolo11m-obb 21M | +FAIR1M 11cls | 516 (已停) | 0.813 | 0.852 |

---

## 四、已知问题

1. **b72-2 的 val 日志缺失**：b72-2 从 b72/last.pt 续训（resume=false），results.csv 仅保留了父实验的 1500 行，续训 848 epoch 的 val 指标未被记录。ep652 和 ep848 的本地 mAP50-95/comp_f1 不可知。
2. **finetune_v2 未跑完**：args.yaml 设定 500 epoch，实际只跑了 179 epoch 就停了。
3. **enhanced_m_1500ep 部署事故**：训练 11 类（含 other），推理用 10 类 CLASS_NAMES，类别映射错位导致 23.80 异常低分。
4. **val 集差异**：YOLOv11 项目 val 指向 `test/images`(1888张)，YOLOv11_2om 项目 val 为 fold 内 val/images，两者不可直接对比。
