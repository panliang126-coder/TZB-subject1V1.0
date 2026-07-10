# 🔬 官方成绩异常最终归因验证实验（Final Root Cause Disambiguation）

> 当前状态：本地 F1 正常（0.77~0.87），官方成绩异常（n=29 > m=21）  
> 当前问题：已排除 IoU / NMS / Conf / XML格式 / 评测逻辑差异  
> 当前假设剩余：Domain Shift / Ascend推理差异 / Submission链路问题 / 模型泛化差异  

---

# 🎯 实验目标（非常重要）

不要再做“分析型推断”，只做：

> **逐项证伪（falsification-based debugging）**

最终目标：

✔ 找出导致“本地 m > n，但官方 n > m”的唯一主因  
✔ 排除所有非关键因素  
✔ 输出可复现证据链

---

# 📦 实验数据基础

使用以下模型：

- YOLO11n (best.pt)
- YOLO11m (best.pt / best_f1.pt)

统一条件：

- imgsz = 800
- conf = 0.25
- NMS = 0.7
- 同一后处理代码
- 同一 Competition Evaluator（Polygon IoU版本）

---

# 🧪 实验1：CUDA vs Ascend 推理一致性验证（最高优先级）

## 目标

验证：

> 官方 Ascend 910B3 推理结果是否与本地 CUDA 推理一致

---

## 步骤

对同一批 ≥200 张图片：

分别运行：

### 1. CUDA 推理
- 输出: preds_cuda.json

### 2. Ascend 模拟推理（通过 docker 镜像）
- 输出: preds_ascend.json

---

## 对比指标

逐框比较：

- class一致率
- confidence差异
- bbox / polygon IoU差异
- missing detection rate
- extra detection rate

---

## 输出报告

generate:

ASCEND_CUDA_DIFF_REPORT.md

必须包含：

- 平均 IoU difference
- detection mismatch rate
- class mismatch matrix
- 是否存在系统性偏移

---

# 🧪 实验2：Domain Shift 鲁棒性验证（关键实验）

## 目标

验证：

> m 是否在分布变化下比 n 更脆弱

---

## 方法

对同一 test set 构造 5 个扰动版本：

- brightness ±30%
- contrast ±30%
- HSV jitter
- Gaussian noise
- motion blur

---

## 输出

分别计算：

| 模型 | Original F1 | Perturbed F1 | Drop |
|------|------------|--------------|------|
| n | | | |
| m | | | |

---

## 判断标准

如果：

- m drop > n drop（显著）

则：

✔ 支持 Domain Shift 假设

否则：

❌ 推翻 Domain Shift 作为主因

---

# 🧪 实验3：Submission链路一致性检查（必须做）

## 目标

验证：

> 本地输出 == Docker submission 输出

---

## 步骤

使用 YOLOv11_2om 镜像：

路径：

/data/work1/panliang/2026/00_TZB_game/YOLOv11_2om

执行：

- 本地 run.py 推理结果
- Docker 镜像推理结果
- 官方 submission xml

---

## 对比内容

必须逐项检查：

- image数量
- xml数量
- 每张图预测框数
- class分布
- bbox/polygon数值一致性
- empty prediction rate

---

## 输出

SUBMISSION_CONSISTENCY_REPORT.md

---

# 🧪 实验4：模型置信度行为分析（辅助）

## 目标

验证：

> m 是否存在“过度自信 + 低召回风险”

---

## 输出统计

对 n / m：

- confidence histogram
- avg confidence per class
- low confidence detection ratio (<0.3)
- recall vs confidence curve

---

# 📊 最终输出要求（必须严格执行）

生成：

FINAL_ROOT_CAUSE_VALIDATION_REPORT.md

必须包含：

## 1. 所有实验结果

## 2. 每个假设的验证状态

| 假设 | 是否成立 | 证据 |
|------|---------|------|
| Domain Shift | | |
| Ascend差异 | | |
| Submission错误 | | |
| 模型过拟合 | | |

## 3. Root Cause Ranking（必须基于实验）

★★★★★ 真实原因  
★★★★☆ 次要原因  
★★★☆☆ 已排除原因  

---

# ⚠️ 重要约束

- 不允许“推测性结论”
- 不允许“经验判断”
- 所有结论必须来自实验数据
- 每个结论必须有量化证据
- 如果无法证明 → 标记 UNKNOWN

---

# 🎯 最终目标

把当前问题从：

> “猜测为什么掉分”

变成：

> “用实验唯一确定为什么掉分”