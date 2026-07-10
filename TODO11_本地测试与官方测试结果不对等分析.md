# 任务：全面分析本地评测与官方评测差异，定位官方成绩异常的根本原因（Root Cause Analysis）

## 背景

目前已经完成多个模型训练，并基于本地 Competition Evaluator（IoU=0.3）进行了测试。

结果如下：

| Model       | Params | Precision | Recall | Competition F1 |
| ----------- | ------ | --------- | ------ | -------------- |
| YOLO11n-OBB | 2.7M   | 0.7181    | 0.8285 | 0.7694         |
| YOLO11s-OBB | 11.2M  | 0.8280    | 0.8579 | 0.8427         |
| YOLO11m-OBB | 25.9M  | 0.8547    | 0.8824 | 0.8683         |
| YOLO11l-OBB | 46.5M  | 0.8359    | 0.8762 | 0.8556         |

其中：

YOLO11n 实际训练约1075 epoch（1000+75续训）。

YOLO11m 实际训练约1068 epoch。

因此训练轮数不是导致差异的原因。

但是：

官方平台提交结果出现明显异常：

YOLO11n

官方约29分

YOLO11m

官方约21分

即：

本地最好模型，

官方反而更差。

这与本地评测完全不一致。

因此希望全面定位原因。

---

# 分析目标

不要直接修改模型。

不要继续训练。

而是系统分析：

为什么：

本地 Competition F1

与

官方排行榜结果

出现明显矛盾。

最终输出：

最可能原因排序。

以及：

对应验证方案。

---

# 第一部分：检查评测逻辑是否一致（最高优先级）

请阅读：

整个 Competition Evaluator。

确认：

是否完全按照官方评分规范实现。

重点检查：

1.

TP匹配规则

是否：

一个GT

只能匹配一个Prediction。

2.

FP统计

是否：

重复预测

正确计为FP。

3.

FN统计

是否正确。

4.

Precision

Recall

F1

计算公式

是否与官方一致。

5.

IoU计算

是否真正采用：

OBB Polygon IoU。

还是：

Axis-aligned IoU。

6.

类别匹配规则

是否：

类别错误

同时产生：

FP+FN。

7.

是否存在：

任何与官方不一致的地方。

输出：

差异列表。

---

# 第二部分：检查推理流程

比较：

YOLO11n

YOLO11m

推理全过程。

包括：

* imgsz
* conf
* NMS
* batch
* TTA
* augment
* fp16
* 推理代码
* 后处理
* OBB解码
* 导出流程

确认：

是否完全一致。

不要遗漏任何参数。

输出：

Diff。

---

# 第三部分：检查Submission

自动统计：

submission文件。

例如：

统计：

每个模型：

图片数量

平均预测框数量

空图片数量

预测框总数

类别分布

score分布

是否存在：

NaN

Inf

非法坐标

非法角度

非法Polygon

重复图片

缺失图片

格式错误

输出：

Submission Health Report。

---

# 第四部分：分析Prediction分布

统计：

YOLO11n

YOLO11m

分别：

平均每张图片：

预测框数量。

TP

FP

FN

平均Score。

Score Histogram。

Confidence分布。

是否：

YOLO11m

预测明显更多。

或者：

明显更少。

导致：

Recall

或者

Precision

下降。

输出：

统计图。

---

# 第五部分：分析泛化能力

分析：

YOLO11n

YOLO11m

是否存在：

过拟合。

例如：

比较：

Train

Val

Test

Competition F1

Precision

Recall

Loss

判断：

是否：

YOLO11m

虽然：

本地Val更高。

但是：

泛化能力更差。

输出：

证据。

不要猜测。

必须依据实验数据。

---

# 第六部分：检查官方运行环境影响

分析：

官方环境：

是否可能导致：

YOLO11m：

推理失败。

例如：

OOM。

Timeout。

部分图片未完成推理。

模型加载异常。

Docker兼容性。

Ascend兼容性。

ARM兼容性。

分析：

哪些问题：

可能导致：

官方成绩下降。

输出：

风险等级。

---

# 第七部分：构建原因优先级

请不要直接下结论。

请依据已有代码、日志、统计结果，

建立：

Root Cause Ranking。

例如：

★★★★★

评测逻辑差异。

★★★★★

Submission格式问题。

★★★★☆

推理参数不同。

★★★★☆

官方环境问题。

★★★☆☆

模型过拟合。

★★☆☆☆

数据集Domain Shift。

每一个原因：

必须：

给出：

证据。

不能凭经验猜测。

---

# 第八部分：输出最终报告

生成：

ROOT_CAUSE_ANALYSIS.md

内容包括：

1.

问题描述。

2.

所有分析过程。

3.

所有统计结果。

4.

推理流程检查。

5.

评测流程检查。

6.

Submission检查。

7.

官方环境分析。

8.

Root Cause Ranking。

9.

每一个原因对应验证方法。

10.

最优先建议开展的实验。

要求：

整个分析过程基于代码、日志和实验数据进行，不允许主观猜测；所有结论必须给出证据支撑。如果证据不足，应明确说明无法确定，并提出进一步验证的方法。
