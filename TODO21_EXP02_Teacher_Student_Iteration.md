# EXP02：Teacher-Student 迭代自训练（激进方案）

> Priority：★★★★☆
>
> Goal：
>
> 在 EXP01 基础上进一步挖掘 FAIR1M Test 无标签数据价值。
>
> 利用 Teacher → Pseudo Label → Student → New Teacher 的方式，
> 进行一次迭代式自训练。
>
> 目标：
>
> 提升 Domain Generalization，
> 提升官方 Hidden Test 排行榜成绩。

---

# 一、实验定位

EXP01 本质：

Teacher

↓

Pseudo Label

↓

Fine-tuning

↓

Submit

只利用一次伪标签。

---

EXP02：

Teacher

↓

Pseudo Label V1

↓

Student V1

↓

生成更高质量 Pseudo Label V2

↓

Student V2

↓

Submit

属于：

Teacher-Student Iteration

---

# 二、为什么做 Teacher-Student

当前情况：

Official Train

↓

训练充分

↓

对 Train Domain 拟合很好

↓

Official Hidden Test 泛化不足

---

问题：

当前 Teacher 的伪标签存在噪声。

如果：

直接一次微调：

只能利用 Teacher 能力。

---

Teacher-Student：

相当于：

Teacher

教 Student

↓

Student 泛化更强

↓

Student 成为 New Teacher

↓

重新生成更高质量伪标签

↓

继续优化

---

很多半监督检测论文：

都是这样做的。

---

# 三、总体流程

Current Best Model

↓

Teacher V1

↓

Inference FAIR1M Test

↓

Pseudo Label V1

↓

Student V1 Fine-tuning

↓

Best Exp01

↓

Teacher V2

↓

重新推理 FAIR1M Test

↓

Pseudo Label V2

↓

Student V2 Fine-tuning

↓

Best Exp02

↓

Official Submission

---

# 四、阶段一（Teacher V1）

Teacher：

当前最佳模型

即：

Official Train

+

FAIR1M Train

联合训练模型

---

推理参数

imgsz:

800

conf:

0.90

iou:

0.45

augment:

False

---

输出：

Pseudo Label V1

---

# 五、阶段二（Student V1）

数据组成

Official Train

+

FAIR1M Train

+

Pseudo Label V1

---

Loss

Real Label

Weight=1.0

Pseudo

Weight=0.30

---

Learning Rate

3e-5

Epoch

15

Freeze Backbone

5 Epoch

---

输出：

best_exp01.pt

---

# 六、阶段三（Teacher V2）

Teacher：

best_exp01.pt

重新推理：

FAIR1M Test

---

重要变化

Teacher 已经学习：

FAIR1M Train

+

Pseudo Domain

因此：

生成的伪标签质量通常更高。

---

推理参数

imgsz:

800

conf:

0.88

iou:

0.45

---

为什么从0.90降到0.88

第一轮：

保守

只要最准的框

---

第二轮：

Teacher 更强

可以适当扩大覆盖率

提升 Recall

---

输出：

Pseudo Label V2

---

# 七、阶段四（Student V2）

数据组成

Official Train

+

FAIR1M Train

+

Pseudo Label V2

---

Loss

Real Label Weight

1.0

Pseudo Weight

0.20

注意：

第二轮反而降低伪标签权重。

---

原因：

Teacher V2 虽然更强，

但伪标签数量更多，

如果权重不降：

容易污染训练。

---

# 八、训练超参数

Learning Rate

1e-5

不要超过：

3e-5

---

Epoch

10

最多：

15

---

Optimizer

MuSGD

保持一致

---

Batch

保持原训练配置

---

# 九、冻结策略

前3 Epoch

Freeze Backbone

---

后续

全部解冻

---

# 十、模型选择

严格使用：

Official Validation（15%）

---

禁止：

使用 FAIR1M Test

挑模型

---

禁止：

使用伪标签指标

挑模型

---

模型选择标准

Priority 1：

Competition F1

Priority 2：

Recall

Priority 3：

Precision

---

# 十一、监控指标

每轮记录：

Competition F1

Precision

Recall

mAP50

mAP50-95

---

额外统计：

Pseudo Label 数量

Pseudo Label 平均 Confidence

Pseudo Label 类别分布

---

重点观察：

Recall 是否持续提升

---

# 十二、终止条件

如果：

Official Validation

连续3 Epoch

无提升

停止。

---

如果：

Precision 下降超过 2%

停止。

---

如果：

Recall 提升

Precision 基本稳定

继续。

---

# 十三、最终输出

输出：

best_exp02.pt

用于：

官方排行榜提交。

---

# 十四、与 EXP01 的区别

EXP01

Teacher

↓

Pseudo

↓

Fine-tune

↓

Submit

---

EXP02

Teacher

↓

Pseudo V1

↓

Student V1

↓

Pseudo V2

↓

Student V2

↓

Submit

---

本质：

利用 FAIR1M Test 两次。

进一步逼近 Hidden Test Domain。

---

# 十五、CC执行要求

请严格完成：

① Teacher V1 生成 Pseudo Label V1

conf=0.90

② Student V1

lr=3e-5

epoch=15

pseudo weight=0.30

③ Teacher V2

重新生成伪标签

conf=0.88

④ Student V2

lr=1e-5

epoch=10

pseudo weight=0.20

⑤ Freeze Backbone

第一阶段5 Epoch

第二阶段3 Epoch

⑥ 模型选择

仅使用 Official Validation

⑦ 输出

best_exp02.pt

⑧ 生成完整实验报告

包含：

F1

Precision

Recall

Loss

Pseudo Label统计

Teacher-Student增益分析

最终提交建议。