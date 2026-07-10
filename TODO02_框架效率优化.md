# 任务目标

请对当前 YOLO11-OBB 训练框架（Ultralytics）进行一次完整的性能优化分析。

## 我的环境

- GPU：8 × A100 40GB
- 训练方式：DDP
- 框架：Ultralytics YOLO11-OBB
- 数据集：FAIR1M（OBB）
- batch 已达到当前安全上限，不考虑继续增大 batch
- 当前 GPU 利用率约 56%~90%，存在明显波动
- 我的目标是：

> **在完全不影响训练结果（mAP、Loss、收敛曲线）的前提下，提高 GPU 利用率、减少等待时间、提高 samples/sec。**

**注意：**
不要修改模型结构、Loss、TaskAlignedAssigner、数据增强策略、训练超参数，也不要为了速度牺牲精度。

---

# 第一部分：分析 DataLoader 是否成为瓶颈（最高优先级）

请完整检查训练过程中 DataLoader 的实现。

重点分析：

- Dataset
- DataLoader
- DDP DataLoader
- workers 配置
- pin_memory
- persistent_workers
- prefetch_factor
- multiprocessing_context
- collate_fn
- cache
- 数据读取流程
- Mosaic 等增强是否阻塞 DataLoader

请回答：

1. GPU 是否存在等待 DataLoader 的情况？
2. DataLoader 是否已经成为训练瓶颈？
3. 是否存在 CPU 利用率不足？
4. workers 是否设置合理？
5. prefetch 是否生效？
6. 是否存在重复初始化 worker？
7. 是否存在数据读取串行化？
8. 是否存在磁盘 IO 瓶颈？

输出：

- 当前实现
- 存在的问题
- 修改建议
- 修改后的代码
- 为什么不会影响训练效果

---

# 第二部分：分析 DDP 是否存在负载不均（重点）

我怀疑 GPU 利用率波动来自 DDP 每张 GPU 分到的数据计算量不同。

请重点分析：

Dataset →
Sampler →
DistributedSampler →
BatchSampler →
DataLoader →
每张 GPU

整个数据分配流程。

尤其分析：

## 每张图片

统计：

- bbox 数量
- polygon 数量
- OBB 数量

因为 FAIR1M 每张图片目标数量差异很大。

请检查：

TaskAlignedAssigner

是否因为目标数量差异导致：

GPU0

300 targets

GPU1

20 targets

GPU2

80 targets

GPU3

250 targets

……

导致某些 GPU 提前结束等待其它 GPU。

请：

1. 分析当前 batch 构建方式。
2. 分析 DDP 每张 GPU 是否负载均衡。
3. 统计每 batch 每 GPU 平均目标数量。
4. 判断 GPU 利用率下降是否来自负载不均。

如果可以优化：

请设计一种

"计算量均衡"

Sampler。

例如：

- 按目标数量排序
- Bucket Sampling
- Dynamic Batch
- Smart Batch
- Length-aware Sampler

要求：

- 不改变 epoch 数据量
- 不改变随机性
- 不影响收敛
- 保持 DDP 正确性

输出：

- 当前流程图
- 问题分析
- 优化方案
- 修改代码
- 为什么不会影响精度

---

# 第三部分：检查 PyTorch 训练优化（不改变精度）

请检查整个训练流程是否可以安全启用以下优化：

## cudnn

检查：

torch.backends.cudnn.benchmark

是否可以开启。

说明原因。

---

## channels_last

检查：

model

images

是否可以改为：

memory_format=torch.channels_last

评估：

- 是否兼容 OBB
- 是否兼容 AMP
- 是否兼容 DDP

---

## torch.compile()

如果当前 PyTorch >=2.x

请分析：

是否适合：

torch.compile(model)

要求：

- 不影响训练结果
- 不影响 checkpoint
- 不影响 EMA
- 不影响 DDP

如果可以：

直接修改。

如果不能：

说明原因。

---

## AMP

检查：

autocast

GradScaler

是否已经达到最佳实现。

是否还有优化空间。

---

## CUDA

检查：

- non_blocking
- async copy
- cuda stream
- host→device copy

是否还有优化空间。

---

# 第四部分：性能 Profiling

请不要猜测。

请增加 Profiling。

输出：

每个 epoch

Data Time

Forward

Loss

Assigner

Backward

Optimizer

DDP Sync

CPU

GPU

DataLoader

耗时占比。

最好生成：

训练耗时火焰图（Flame Graph）或耗时统计表。

让我明确知道：

训练时间到底花在哪里。

---

# 第五部分：输出要求

最后输出：

## GPU 利用率瓶颈排名

例如：

① DDP Sync

② TaskAlignedAssigner

③ DataLoader

④ IO

⑤ Forward

……

按照影响程度排序。

---

## 每项优化收益预估

例如：

| 优化项 | 难度 | 收益 | 是否影响精度 |
|--------|------|------|--------------|
| persistent_workers | ★ | +3% | 否 |
| prefetch_factor | ★ | +2% | 否 |
| channels_last | ★★ | +5% | 否 |
| torch.compile | ★★ | +8% | 否 |
| Smart Sampler | ★★★ | +10~20% | 否 |

---

## 最终要求

不要一次性修改大量代码。

请采用：

> **分析 → Profiling → 修改 → Benchmark → 验证**

每完成一项优化：

1. 输出修改内容
2. 输出 Benchmark
3. 确认没有影响训练结果
4. 再进行下一项优化

确保整个优化过程可回滚、可验证、可复现。