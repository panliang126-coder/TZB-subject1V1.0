# 任务：官方评测一致性验证（Official Evaluation Alignment）

## 背景

目前本地 Competition Evaluator 已经实现了 IoU=0.3 的 F1 统计，但出现了明显异常：

* 本地 Competition F1：

  * YOLO11n：0.769
  * YOLO11s：0.843
  * YOLO11m：0.868（最高）
  * YOLO11l：0.856

但是官方平台：

* YOLO11n：约29分
* YOLO11m：约21分

即：

本地评测排序：

m > l > s > n

官方平台：

n > m

两者出现明显矛盾。

因此，不再继续训练，而是对整个评测、推理、镜像、提交流程进行全面一致性验证（Official Evaluation Alignment）。

---

# 重要参考目录

提交镜像工程位于：

```
/data/work1/panliang/2026/00_TZB_game/YOLOv11_2om
```

请首先阅读该目录下所有 Markdown 文档。

重点理解：

* Docker 打包流程
* 官方推理入口
* 模型加载流程
* Submission 生成流程
* 官方要求
* 镜像运行方式

不要跳过任何 md 文件。

先建立整个工程流程。

---

# 第一部分：全面检查 Competition Evaluator

检查当前 Competition Evaluator 是否真正与官方一致。

重点检查：

## 1. IoU实现

确认目前使用的是：

* ProbIoU？
* Rotated IoU？
* Polygon IoU？

如果不是 Polygon IoU，

请说明原因。

分析：

与官方Polygon IoU差异。

输出：

误差分析。

---

## 2. TP匹配

检查：

GT是否只能匹配一个Prediction。

重复Prediction是否全部计FP。

匹配顺序是否正确。

---

## 3. Precision

Recall

F1

检查公式。

确认：

是否100%与官方一致。

不能依赖经验。

必须依据代码。

---

## 4. 类别匹配

检查：

类别错误：

是否同时：

FP++

FN++

---

## 第二部分：真实 Polygon IoU 验证

不要直接修改。

先建立实验。

随机抽取：

不少于1000对

Prediction

GT

分别计算：

ProbIoU

Polygon IoU

输出：

* 平均误差
* 最大误差
* 阈值交叉数量
* IoU分布
* 可视化统计

分析：

ProbIoU 是否足以解释：

官方成绩下降。

不要猜测。

必须量化。

---

# 第三部分：推理流程一致性检查

检查：

YOLO11n

YOLO11m

YOLO11l

整个推理流程。

比较：

* imgsz
* conf
* NMS
* FP16
* Batch
* TTA
* OBB Decode
* Polygon转换
* Submission生成

输出：

Diff Report。

确认：

不同模型：

是否真正使用完全一致的推理参数。

---

# 第四部分：Submission一致性检查

统计：

每个Submission：

图片数量。

预测框总数。

平均每图预测框。

类别分布。

Score分布。

空图片数量。

非法Polygon。

非法角度。

非法坐标。

NaN。

Inf。

重复图片。

遗漏图片。

输出：

Submission Health Report。

比较：

YOLO11n

YOLO11m

Submission

所有差异。

---

# 第五部分：官方镜像流程验证（重点）

重点检查：

YOLOv11_2om

整个官方镜像流程。

包括：

模型加载。

预处理。

推理。

后处理。

Submission导出。

确认：

本地推理流程

与

镜像推理流程

是否一致。

重点检查：

是否存在：

* 推理参数改变
* 默认conf变化
* 默认NMS变化
* 输入尺寸变化
* 图像预处理变化
* Polygon转换变化
* Submission导出变化

输出：

Pipeline Diff。

---

# 第六部分：泛化能力分析

分析：

YOLO11n

YOLO11m

Prediction统计。

输出：

每张图：

预测框数量。

平均Score。

Confidence Histogram。

TP。

FP。

FN。

Recall。

Precision。

分析：

为什么：

YOLO11m

本地最好。

官方却更差。

必须依据统计。

不能主观推测。

---

# 第七部分：Domain Shift模拟实验（新增）

为了验证：

官方测试集

是否存在Domain Shift。

请构建轻量测试。

分别对Test集增加：

* Brightness
* Contrast
* HSV
* Gaussian Noise
* Motion Blur
* JPEG Compression

重新测试：

YOLO11n

YOLO11m

比较：

Recall下降。

Precision下降。

F1下降。

分析：

哪个模型：

泛化能力更强。

---

# 第八部分：Root Cause Ranking

最终：

不要直接给建议。

请建立：

Root Cause Ranking。

例如：

★★★★★

评测逻辑问题。

★★★★★

镜像流程问题。

★★★★★

Submission问题。

★★★★☆

Domain Shift。

★★★★☆

模型泛化。

★★★★☆

推理参数。

……

每一个原因：

必须提供：

代码证据。

统计证据。

实验结果。

不能凭经验判断。

---

# 第九部分：最终输出

生成：

OFFICIAL_ALIGNMENT_REPORT.md

报告内容包括：

1.

工程结构。

2.

官方流程梳理。

3.

Competition Evaluator检查。

4.

Polygon IoU验证。

5.

推理流程检查。

6.

镜像流程检查。

7.

Submission检查。

8.

Prediction统计。

9.

Domain Shift实验。

10.

Root Cause Ranking。

11.

下一步最值得修改的Top5项。

要求：

* 所有分析基于代码和实验结果。
* 所有结论必须有证据支撑。
* 不允许凭经验猜测。
* 如果无法确认，应明确说明原因，并给出进一步验证方案。

最终目标：

让本地评测、镜像推理、官方评测三者尽可能保持一致，定位导致官方成绩与本地成绩不一致的真正原因，为后续训练提供可靠依据，而不是继续盲目调参。
