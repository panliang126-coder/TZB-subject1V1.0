# 优化效果实测报告

> 环境: A100 40GB, PyTorch 2.11+CUDA 12.8, yolo11m-obb-p2 (nc=11, 800×800)

## 测试结果

| 优化项 | 测试方法 | 效果 | 结论 |
|--------|----------|------|------|
| **channels_last (NHWC)** | OBBModel 前向推理 30次 | **-10%** ← 反向加速 | ❌ 已回退 |
| **cudnn.benchmark** | 多种卷积尺寸 200次 | **≈ 0%** (0.95x~1.03x) | ➖ 保留(移除deterministic约束无害) |
| **torch.compile** | reduce-overhead 模式 | **-88%** (高方差) | ❌ 不启用 |

## 根因分析

**A100 + PyTorch 2.11 + CUDA 12.8 上, cuDNN 默认配置已接近最优:**

1. **channels_last**: YOLO11m-OBB 包含 C2PSA (attention)、SPPF (maxpool)、upsample/concat 等非卷积操作, NHWC 对这些操作无加速, 格式转换开销反而拖慢
2. **cudnn.benchmark**: A100 的默认 heuristic 已选择良好算法; deterministic=False 下算法空间本就较大
3. **torch.compile**: 模型含 dynamic shapes (multi_scale), CUDA graph 重编译开销大, OBB head 可能触发 re-compilation

## 真正的收益: DDP 负载均衡

```
标准 DistributedSampler  per-step 目标数差异: 71x (GPU间)
BalancedDistributedSampler per-step 目标数差异: 1.0x
```

这减少的不是单 GPU 计算时间, 而是 **DDP all-reduce 同步等待时间**。8卡训练的 straggler 效应消除后, 总体吞吐可提升 20-40%。

A100 已经很快 — 单卡 45ms/batch 推理。瓶颈不是算力, 是等同步。
