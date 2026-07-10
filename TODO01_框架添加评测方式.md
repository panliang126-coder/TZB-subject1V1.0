# 任务：修改推理与评估系统，新增官方比赛评分指标（Competition Metrics）

## 背景

当前推理框架默认统计的是 YOLO/COCO 风格指标，例如：

* mAP50
* mAP50-95
* Precision
* Recall

这些指标保留，但**不再作为比赛的最终评价指标。**

根据官方评分规范，本比赛最终排名采用：

**F1 Score**

并且：

* IoU Threshold 固定为 **0.3**
* 根据 TP、FP、FN 计算 Precision、Recall
* 最终按照官方公式计算 F1
* 排行榜按照历史最高 F1 排序
* 若 F1 完全相同，则按照推理运行时间排序

因此，请修改整个推理评估框架，使其能够完整复现官方评分逻辑。

---

# 第一部分：严格按照官方评分规范实现

请严格按照官方材料实现。

不要自行修改。

不要采用 COCO mAP 的计算方式替代。

不要采用 sklearn 默认 F1 替代。

不要自行增加任何修正。

必须严格按照官方公式。

流程如下：

第一步：

使用

IoU = 0.3

作为唯一匹配阈值。

第二步：

统计：

TP

FP

FN

第三步：

计算：

Precision

Precision = TP / (TP + FP)

Recall

Recall = TP / (TP + FN)

第四步：

严格按照官方公式计算：

F1 = 2 × Precision × Recall / (Precision + Recall)

计算方式必须与官方文档完全一致。

任何除零情况均需要安全处理。

---

# 第二部分：新增 Competition Metrics 模块

新增独立模块：

competition_metrics.py

负责：

* TP统计
* FP统计
* FN统计
* Precision
* Recall
* Official F1

不要修改原有 COCO Evaluation。

保持：

YOLO默认评估

和

官方比赛评估

互相独立。

---

# 第三部分：推理结果增加官方指标输出

每次推理结束后，

新增输出：

========================

Competition Metrics

========================

IoU Threshold : 0.30

TP :

FP :

FN :

Precision :

Recall :

Official F1 :

Inference Time :

FPS :

========================

Official Competition Score :

Official F1

========================

要求：

Official F1

必须单独高亮显示。

作为整个推理结果最重要指标。

---

# 第四部分：新增 Competition Report

每次验证结束，

自动生成：

competition_report.md

内容包括：

# Overall

TP

FP

FN

Precision

Recall

Official F1

Inference Time

FPS

---

# Per Class

每个类别分别统计：

TP

FP

FN

Precision

Recall

F1

例如：

| Class | TP | FP | FN | Precision | Recall | F1 |

所有类别全部输出。

---

# 第五部分：支持自动搜索最佳推理参数（重点）

由于比赛最终评分采用 Official F1，

请新增自动参数搜索功能。

自动扫描：

Confidence Threshold：

例如：

0.01

0.03

0.05

...

直到

0.90

每一个Threshold，

重新计算：

TP

FP

FN

Official F1

最终输出：

Best Confidence Threshold

Best Official F1

不要默认采用：

conf=0.25。

而是：

自动寻找最高Official F1对应的Threshold。

---

同时支持：

NMS Threshold

自动搜索。

例如：

0.30

0.35

...

0.90

最终输出：

Best NMS

Best F1

最终推荐：

conf

*

NMS

组合。

---

# 第六部分：Checkpoint评估

以后：

每一个best.pt

都必须输出：

COCO Metrics：

mAP50

mAP50-95

Precision

Recall

以及：

Competition Metrics：

Official F1

TP

FP

FN

并记录：

哪个Checkpoint

Official F1最高。

注意：

最终比赛模型，

应优先依据

Official F1

而不是

mAP50-95

进行选择。

---

# 第七部分：代码要求

要求：

1.

新增模块。

不要破坏YOLO原有评估流程。

2.

代码结构清晰。

Competition Metrics

独立维护。

3.

所有计算过程可复现。

4.

所有公式必须与官方评分规范一致。

5.

所有统计结果支持JSON保存。

例如：

competition_metrics.json

方便后续统计。

6.

整个框架以后能够方便接入官方评测程序。

---

# 第八部分：最终交付

请完成：

1.

Competition Metrics模块。

2.

Competition Evaluator。

3.

Competition Report。

4.

自动Threshold Search。

5.

自动NMS Search。

6.

完整代码修改说明。

7.

生成：

COMPETITION_METRICS.md

详细说明：

* 实现位置
* 计算流程
* 与YOLO默认评估区别
* 如何调用
* 如何扩展

最终目标：

以后每一次训练和推理结束，都能够直接得到与官方评分规范一致的 Official F1，并将其作为整个系统最重要的比赛评价指标。
