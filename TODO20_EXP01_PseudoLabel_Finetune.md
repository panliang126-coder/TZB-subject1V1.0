# EXP01：FAIR1M Test 伪标签微调（稳健方案）

> Priority：★★★★★（第一优先级）
>
> Goal：
>
> 在不破坏当前最佳模型的前提下，
> 利用 FAIR1M Test 无标签数据提升模型泛化能力，
> 最终提交官方平台验证是否能够进一步提升排行榜成绩。

---

# 一、实验背景

目前已有：

✅ Official Train 训练得到最佳模型

↓

Official Train + FAIR1M Train（去重）

↓

联合训练

↓

得到当前最佳模型

目前已经证明：

- FAIR1M Train 与官方训练集存在约32.9%重复
- 去重后联合训练可以提高泛化能力
- 当前模型已经具有较好的官方训练集拟合能力

但是：

FAIR1M Test（无标签）尚未利用。

由于 FAIR1M 与 TZB 数据来源接近，推测：

> FAIR1M Test 与官方 Hidden Test 存在一定程度的数据分布一致性。

因此：

利用 FAIR1M Test 做 Self-Training（Pseudo Label）有望进一步提升 Domain Generalization。

---

# 二、总体流程

```

Current Best Model
│
├──────────────┐
│              │
│              ▼
│      FAIR1M Test
│
│      Inference
│
│      conf>0.90
│
│
▼

Generate Pseudo Label

│

▼

Pseudo Dataset

│

▼

Official Train
+
FAIR1M Train
+
Pseudo Dataset

│

▼

Fine-tuning

│

▼

Best Model

│

▼

Official Submission

```

---

# 三、数据组成

## 真实标签

Official Train（85%）

+

FAIR1M Train（去重）

Loss Weight = 1.0

---

## 伪标签

来源：

FAIR1M Test

Teacher：

当前最佳模型

要求：

conf >= 0.90

NMS：

0.45

imgsz：

与之前实验保持一致

保存：

YOLO OBB Label

Loss Weight：

0.30

---

# 四、为什么 conf=0.90？

伪标签最大的风险：

错误标签。

如果：

conf 太低：

```

大量 FP

↓

错误监督

↓

模型退化

```

如果：

conf>=0.90：

虽然数量减少，

但是 Precision 极高。

对于比赛：

宁可少，

不要错。

---

# 五、训练策略

## 初始化

直接加载：

Current Best Model

不是重新训练。

---

## Learning Rate

建议：

```yaml
lr0: 3e-5

lrf: 0.01
```

不要超过：

```
1e-4
```

原因：

目前属于：

Fine-tuning

不是重新学习。

---

## Epoch

建议：

```
15 Epoch
```

最多：

```
20
```

不要超过。

---

## Batch

保持：

```
16

或者

32
```

保持一致。

---

## Optimizer

继续：

```
MuSGD
```

保持一致。

不要切 Adam。

---

# 六、Loss 设置（重点）

真实标签：

```
Loss Weight = 1.0
```

Pseudo：

```
Loss Weight = 0.30
```

例如：

```
Loss

=

Real Loss

+

0.30 × Pseudo Loss
```

切记：

不要：

```
Loss = Real + Pseudo
```

否则：

伪标签会污染训练。

---

# 七、是否冻结 Backbone？

建议：

前5 Epoch：

```
Freeze Backbone
```

只训练：

Detection Head

+

Neck

原因：

避免：

Pseudo Label

影响底层特征。

---

第6 Epoch：

```
Unfreeze

全模型训练
```

继续：

10 Epoch。

---

# 八、Early Stop

模型选择：

永远：

只看：

Official Validation（15%）

不要：

使用：

Pseudo Data

挑模型。

否则：

会产生反馈循环。

---

# 九、验证指标

重点观察：

Official Validation

Competition F1

Precision

Recall

如果：

Recall 上升

Precision 不下降

说明：

Pseudo 有效。

---

# 十、最终模型

输出：

```
best_exp01.pt
```

用于：

官方平台提交。

---

# 十一、需要 CC 完成

请严格完成：

① 自动生成 FAIR1M Test Pseudo Label

② conf>=0.90

③ Loss Weight=0.30

④ Freeze Backbone 5 Epoch

⑤ Learning Rate=3e-5

⑥ Early Stop 使用 Official Validation

⑦ 输出：

best_exp01.pt

⑧ 保存：

训练日志

Loss 曲线

F1 曲线

Precision

Recall

Pseudo Label 数量统计

平均 Confidence

最终生成完整实验报告。