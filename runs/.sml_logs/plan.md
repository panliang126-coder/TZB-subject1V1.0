# S→M→L 串行训练计划

> 启动时间: 2026-07-03 22:51
> 脚本: `runs/run_sml_chain.sh`
> 日志: `/tmp/train_sml_chain.log`

## 训练链路

```
Step 1: enhanced_s 续训 (809 → 1500)
  ↓ 完成后自动
Step 2: enhanced_m 从头训 (1 → 1500)
  ↓ 完成后自动
Step 3: enhanced_l 从头训 (1 → 1500)
```

## 配置一览

| | s | m | l |
|------|------|------|------|
| 模型 | yolo11s-obb-p2 | yolo11m-obb-p2 | yolo11l-obb-p2 |
| 参数量 | 11.2M | 25.9M | 46.5M |
| Batch | 48 | 24 | 16 |
| ImgSz | 800 | 800 | 800 |
| Close Mosaic | 600 | 600 | 600 |
| Epochs | 1500 | 1500 | 1500 |
| GPU | 0,1,2,3 | 0,1,2,3 | 0,1,2,3 |
| Config | `configs/enhanced_s.yaml` | `configs/enhanced_m.yaml` | `configs/enhanced_l.yaml` |
| 模式 | **续训** (从best.pt) | 从头训 | 从头训 |

## 产出

每个实验产出:
```
runs/enhanced_{s|m|l}_1500ep/
├── results.csv              ← 含 metrics/competition_f1(B)
├── training_metrics.png     ← 含 Competition F1 曲线
├── weights/
│   ├── last.pt
│   ├── best.pt              ← mAP50-95 最优
│   └── best_f1.pt           ← Competition F1 最优
```

## 时间预估

| 步骤 | 每轮 | 总数 | 剩余/预计 | 完成时间 (估) |
|------|------|------|-----------|------------|
| s | ~42s | 1500 | 655 轮 / ~7.7h | 7/4 凌晨 |
| m | ~90s | 1500 | 0 轮 / ~38h | 7/5 下午 |
| l | ~120s | 1500 | 0 轮 / ~50h | 7/7 傍晚 |
| **合计** | | | **~96h (4天)** | |

> 注: m/l 为粗略估值，实际耗时受 GPU 负载和数据加载影响。

## 监控

```bash
# 实时日志
tail -f /tmp/train_sml_chain.log

# GPU
watch -n2 nvidia-smi

# 指标图 (另开终端)
python plot_metrics.py runs/enhanced_s_1500ep/results.csv --watch 60
```

## 中断恢复

如果训练中断（SSH 断开不影响，nohup 运行中）:

1. 查看日志找到中断点
2. 清理 DDP 僵尸:
   ```bash
   nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9
   ```
3. 确保 `last.pt` 正常（>50MB），否则 `cp best.pt last.pt`
4. 重新启动未完成的步骤

## Competition F1 基准

训练中每轮 val 计算 Competition F1 (IoU=0.3):

| 模型 | 预期 F1 范围 |
|------|------------|
| n (exp6_ep75) | 0.577 | ← 已知上限 |
| s | 0.62+ |
| m | 0.65+ |
| l | 0.67+ |

最终比赛模型应选择 `best_f1.pt`（Competition F1 最高），而非 `best.pt`（mAP50-95 最高）。
