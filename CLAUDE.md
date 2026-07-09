# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 常用命令

```bash
# 训练
python train.py --enhanced --fold 0                          # enhanced 配置
python train.py --baseline --fold 0                          # baseline 配置
python train.py --cfg configs/exp_mosaic_base.yaml --fold 0  # 自定义 YAML 配置
python train.py --fold 0 --model yolo11n-obb-p2.yaml --use-focal  # ablation

# CLI 覆盖常用参数
python train.py --cfg configs/exp_mosaic_base.yaml --fold 0 --name my_exp \
    --close-mosaic 30 --device 0,1,2,3 --batch 48

# 预训练权重微调
python train_pretrain.py            # 官方 yolo11n.pt → OBB (4×A100, baseline.yaml)
python train_pretrain_enhanced.py   # 官方 yolo11n.pt → OBB (enhanced 配置)

# 断点续训（必须用完整目录名）
python train.py --enhanced --fold 0 --epochs 1000 --name enhanced_fold0_1000ep-10 --resume

# Profiling
python tools/benchmark_dataloader.py --config enhanced --full

# 训练后手动 test 评估
python -c "from ultralytics import YOLO; m=YOLO('runs/xxx/weights/best.pt'); m.val(data='dataset_yolo/fold_0/data.yaml', split='test')"

# Competition Metrics 评估 (IoU=0.3, F1)
python competition_metrics.py --weights runs/xxx/weights/best.pt --data dataset_yolo/test
python competition_metrics.py --weights runs/xxx/weights/best.pt --data dataset_yolo/test --search  # 自动搜索最佳 conf/NMS

# s → m → l 串行训练链 (4×GPU 0-3, nohup 后台)
nohup bash runs/run_sml_chain.sh > /dev/null 2>&1 &

# Checkpoint 评估 (val+test, per-class, Head/Mid/Tail 分组)
python runs/exp6_test50/eval_checkpoint.py --weights runs/xxx/weights/best.pt --label epXX

# 监控
python plot_metrics.py runs/xxx/results.csv --watch 60  # 含 Competition F1 曲线
watch -n2 nvidia-smi
```

## 架构要点

完整架构见 `CLAUDE.system.md`。这里只记关键关系：

- `train.py` → `ultralytics.YOLO` → `task_map["obb"]` → `OBBTrainer/OBBValidator/OBBPredictor`
- DDP 通过 `generate_ddp_file()` 序列化 trainer 到临时 `.py`，再 `torch.distributed.run` 启动子进程
- `BaseTrainer._do_train()` 是核心训练循环（`engine/trainer.py:390`）
- `v8OBBLoss` 是 OBB Loss 入口（`utils/loss.py:986`），含 ProbIoU + BCE/Focal + DFL + Angle
- `RotatedTaskAlignedAssigner` 用点积测试判断锚点是否在旋转框内（`utils/tal.py:359`）

### Competition Metrics 体系（2026-07-03 新增）

独立于 COCO mAP 的比赛评分系统：

- **`competition_metrics.py`**: 独立评估模块，IoU=0.3 贪心匹配，F1 计算，conf/NMS 参数搜索，JSON/MD 报告
- **`obb/val.py:OBBValidator`**: 训练时在 `_process_batch` 中复用 probiou 矩阵并行做 IoU=0.3 匹配，零额外推理开销
- **`metrics.py:Metric`**: 新增 `competition_f1` 字段，`DetMetrics.keys` 追加 `metrics/competition_f1(B)`
- **`trainer.py`**: `validate()` 追踪 `best_competition_f1`，`save_model()` 保存双 best（`best.pt` 按 mAP50-95，`best_f1.pt` 按 Competition F1）
- **`plot_metrics.py`**: 重写，增加 Competition F1 曲线和摘要面板，训练时每 epoch 自动刷新 `training_metrics.png`

数据流：`_process_batch` → IoU=0.3 贪心匹配 → comp_tp/fp/fn 累加 → `gather_stats` DDP 汇聚 → `get_stats` 计算 F1 → `results_dict` 包含 `competition_f1` → CSV + best_f1.pt

## 重要注意事项

### DDP 内禁止调用 model.val()
训练中调用 `YOLO().val()` 会尝试再次启动 DDP 子进程，与已在运行的训练进程 GPU 冲突导致死锁。test 评估回调已因此移除，改为训练结束后手动评估。

### cache=ram 禁止用于 DDP
DDP fork 触发 copy-on-write，8 进程 × 10GB+ 图像缓存 = 系统 OOM。

### cache=disk 在 128 workers 下极慢
8495 个 `.npy` 小文件随机读取导致磁盘 I/O 饱和，每 epoch 10-18 分钟。使用默认 `cache=false`（JPEG 实时解码）即可。

### batch 上限
enhanced 配置（P2+800 分辨率）下 batch=96 是安全上限。更大的 batch 会导致 TaskAlignedAssigner CUDA OOM（319K 锚点 × 目标数矩阵过大）。

### yolo11n 在 A100 上吃不饱
2.6M 参数在 A100 上几毫秒算完一个 batch，nvidia-smi 显示 100% 但功耗仅 ~60W（实际负载 ~5%）。不影响训练正确性，~40s/epoch 是正常速度。

### 数据集
5-fold 交叉验证，每个 fold 的 data.yaml 共享同一个 test 集（`../test/images`）。

## 项目对 ultralytics 的修改

| 文件 | 变更 |
|------|------|
| `train.py` | **训练入口**: 支持 `--cfg`/`--close-mosaic`/`--device`/`--batch` CLI 覆盖; 断点续训保护 |
| `utils/loss.py` | `v8OBBLoss` 增强：Focal/WiseIoU/KLD/SlideLoss/ScaleAware 开关 |
| `utils/tal.py` | `RotatedTaskAlignedAssigner`：点积测试判断锚点在旋转框内 |
| `utils/callbacks/base.py` | 移除训练内 test 回调（DDP 死锁），改为 no-op |
| `data/build.py` | `persistent_workers=True` + worker 数量公式优化 |
| `utils/profile_loader.py` | **新增** DataLoader Profiling 框架 |
| `engine/trainer.py` | Profiling 集成; **双 best 保存** (best.pt mAP50-95 + best_f1.pt Competition F1); 自定义 plot_metrics |
| `cfg/default.yaml` | 新增增强超参数注册 |
| `cfg/models/11/yolo11-obb-p2.yaml` | **新增** P2 检测层模型定义 |
| `utils/loss.py` | **Bug修复**: FocalLoss标量→per-element; WiseIoU rbox2dist参数修复 |
| `models/utils/loss.py` | 适配FocalLoss per-element返回值 |
| `utils/metrics.py` | `Metric` 新增 `competition_f1` 字段; `DetMetrics.keys` 追加 competition_f1 |
| `models/yolo/obb/val.py` | `_competition_match()` IoU=0.3 贪心匹配; `gather_stats`/`get_stats` DDP兼容 |
| `competition_metrics.py` | **新增** 独立比赛评分模块: IoU=0.3, F1, conf/NMS搜索, JSON/MD报告 |
| `plot_metrics.py` | **重写** 含 Competition F1 曲线和摘要，训练时每epoch自动刷新 |
| `configs/enhanced_s.yaml` | **新增** yolo11s-obb-p2, batch=48, close_mosaic=600 |
| `configs/enhanced_m.yaml` | **新增** yolo11m-obb-p2, batch=24, close_mosaic=600 |
| `configs/enhanced_l.yaml` | **新增** yolo11l-obb-p2, batch=16, close_mosaic=600 |
| `runs/run_sml_chain.sh` | **新增** s→m→l 串行训练链 (4×GPU 0-3, nohup) |
| `runs/exp6_test50/eval_checkpoint.py` | **新增** Checkpoint val+test 评估 (per-class, Head/Mid/Tail) |

## 调优经验 (2026-06-29)

### 实验总结

| 实验 | 策略 | 结果 |
|------|------|------|
| Exp2 | 高lr warm restart (MuSGD, lr0=0.02, 从best.pt) | ✅ +0.014, mAP50-95=0.388 |
| Exp3 | Focal gamma=1.0 + 高lr | ❌ 收敛慢一倍 |
| Exp1 | Focal gamma=2.0 从零训练 | ❌ cls_loss=1e-5, 分类不学 |
| Exp5 | 低lr精调Exp2 best (lr0=0.005) | ❌ 未超Exp2, 模型容量到顶 |
| **Exp6** | **Mosaic重开续训50ep (lr=0.0003)** | **✅ +0.043, mAP50-95=0.417, 所有类无下降** |
| **Exp6+** | **续训冲分 (25ep×2, 逐块评估)** | **ep75峰值 0.4178, ep100回退** |

### ⭐ 容量天花板确认 (Exp6+, 2026-06-29)

Exp6 后继续续训，每 25 epoch 评估一次：
- ep50 (起点): test mAP50-95=0.4149
- **ep75 (🏆 最佳): test mAP50-95=0.4178** (+0.0029, Truck Tractor +0.026)
- ep100: test mAP50-95=0.4144 (-0.0034 回退)

**结论**: yolo11n (2.7M params) 在 ep75 达到容量上限 0.418。再训 25 epoch 即出现 overfitting（Tractor -0.024, Bus -0.006）。
Head 类别完全饱和 (Small Car/Van ±0.001)，唯一持续受益的是极长尾 Truck Tractor (24 test 样本, +24.7%)。
最佳模型: `runs/exp6_ep75/weights/best.pt`

### 关键Bug及修复

1. **FocalLoss返回标量** (`loss.py:86`): `return loss.mean(1).sum()` → `return loss`。标量再除target_scores_sum(~5100万)导致cls_loss=1e-5。
2. **WiseIoU rbox2dist调用** (`loss.py:1263`): 参数`(anchor_points, target_bboxes)`反了，且缺`[...,:4]`剥离角度。修复为`(target_bboxes[...,:4], anchor_points, ..., reg_max=...)`。
3. **RTDETR适配** (`models/utils/loss.py:114`): FocalLoss改为per-element后需补`.mean(1).sum()`。

### optimizer=auto隐藏行为

`engine/trainer.py:1112-1120`: 当optimizer=auto时强制覆盖:
- `lr0` → 0.01 (忽略自定义值)
- `momentum` → 0.9
- `warmup_bias_lr` → **0.0** (硬编码!)

要自定义lr/warmup_bias_lr，**必须用 `optimizer=MuSGD`**。

### DDP pickle截断

症状: `_pickle.UnpicklingError: pickle data was truncated`

原因: 多次DDP崩溃后multiprocessing forkserver僵尸进程干扰IPC。

修复: 每次启动DDP前清理:
```bash
ps aux | grep -E "multiprocessing|forkserver|resource_tracker" | grep $(whoami) | awk '{print $2}' | xargs kill -9
```

### GPU隔离

YAML `device: 4,5,6,7` + ultralytics内部`select_device()`自动设CUDA_VISIBLE_DEVICES。**不要额外export CUDA_VISIBLE_DEVICES**。8卡切4+4并行不可靠，建议串行。

### 当前实验配置

| 文件 | 用途 | 关键参数 |
|------|------|----------|
| `configs/baseline.yaml` | 基线 yolo11n-obb 640 | 标准 |
| `configs/enhanced.yaml` | P2+800增强 (n) | 已弃用，用 s/m/l 替代 |
| `configs/enhanced_s.yaml` | **yolo11s-obb-p2** | batch=48, close_mosaic=600 |
| `configs/enhanced_m.yaml` | **yolo11m-obb-p2** | batch=24, close_mosaic=600 |
| `configs/enhanced_l.yaml` | **yolo11l-obb-p2** | batch=16, close_mosaic=600 |
| `configs/exp_mosaic_base.yaml` | **Mosaic策略对比基准** | Focal γ=2.0, 唯一变量close_mosaic |
| `configs/exp_mosaic_reopen.yaml` | **Exp6式重开** | MuSGD, lr0=0.0003, close_mosaic=30 |

### ⭐ Mosaic 策略对比实验 (已完成, 2026-07-02)

| 方案 | close_mosaic | 实验名 | val mAP50-95 | 备注 |
|------|-------------|--------|-------------|------|
| A | 15 | exp_mosaic_A_close15 | 0.2147 | P=0.42/R=0.35, 高P低R (漏检) |
| C | 100 | exp_mosaic_C_close100-2 | 0.2201 | |
| **D** | **300** | exp_mosaic_D_close300 | **0.2347** | P/R均衡, 最佳 |
| E | 500 | exp_mosaic_E_close500 | — | ep21 中止 |
| F | 0 (永不关) | 未运行 | — | |

**核心结论**: **close_mosaic 越晚越好**，D(300) > C(100) > A(15)，D 领先 A 0.020 (+9.3%)。

三阶段行为:
1. ep1-100: 三者几乎重合（Mosaic 全开）
2. ep100-300: A 领先（最早关 Mosaic，早期收敛快，但这是**虚假繁荣**——空间记忆捷径）
3. ep300-500: **D 反超**（关 Mosaic 后 50ep 涨 0.014，是 A 同期 3.5 倍）

A 的高 P 低 R (0.42/0.35) 是空间先验过拟合的典型症状——只在熟悉位置认车，漏检多。

详细分析见 `docs/experiment_notes_v2-未固化.md`。

> ⚠️ `exp_mosaic_base.yaml` 使用 `optimizer: auto` → lr0 被强制 0.01、warmup_bias_lr 被强制 0.0。如需自定义这些值，改用 `optimizer: MuSGD`。

### ⭐ Mosaic 关键发现 (Exp6, 2026-06-29)

原训练 `close_mosaic=15` → ep16 后永久关 Mosaic → 984 轮无增强 → 模型学僵。
从 best.pt 续训 + 重开 Mosaic (`close_mosaic=30`), 仅 50 epoch, lr=0.0003:
- **val mAP50-95: 0.374 → 0.417 (+0.043)**
- **test mAP50-95: 0.371 → 0.415 (+0.044)**
- **全部 10 个类别无一下降**
- 增益与样本量成反比: Bus (+0.105) >> Small Car (+0.019)

**教训**: close_mosaic 不宜过早。Mosaic 对长尾类别是"场景解耦"手段，不仅是数据增强。

### ⭐ Exp6 重开并非万能 — 前提是「先学僵」(2026-07-02)

Exp6 重开有效的前提是模型已经**深度固化**（984ep 无 Mosaic）。500ep 级别下尝试对 A/C 做重开 (close=30, lr=0.0003)，无任何提升:
- A_reopen ep14: 0.2144 (原值 0.2147)
- C_reopen ep9: 0.2127 (原值 0.2201)

**500 epoch 不足以形成深度的空间先验过拟合**。如需在 500ep 后做重开，应先把训练延长到 1000 epoch。重开配置用 `configs/exp_mosaic_reopen.yaml` (MuSGD, lr=0.0003, close=30)。

### results.csv 列位说明

ultralytics 的 CSV 列顺序容易搞混:
- 第 7 列: `metrics/precision(B)`
- 第 8 列: `metrics/recall(B)`
- 第 9 列: `metrics/mAP50(B)`
- **第 10 列: `metrics/mAP50-95(B)`** ← COCO 主流指标
- **第 11 列: `metrics/competition_f1(B)`** ← 比赛 Official F1 (IoU=0.3)

### DDP worker 清理

仅杀父进程不够，DDP worker 会残留占用 GPU 显存：

```bash
# 找出所有 DDP worker 并杀掉
nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader | awk '{print $1}' | xargs -r kill -9
# 或按用户清
ps aux | grep -E "multiprocessing|forkserver|resource_tracker|torch.distributed" | grep $(whoami) | awk '{print $2}' | xargs -r kill -9
```

### 训练必须后台运行

预计 >5h 的训练任务必须用 `nohup` 启动，不要依赖 Bash 工具 `run_in_background`（session 结束后会清理）。正确做法：

```bash
nohup bash runs/run_sml_chain.sh > /dev/null 2>&1 &
# 或
nohup python train.py --cfg ... > /tmp/train.log 2>&1 &
```

### last.pt 可能被 strip

`final_eval()` 会调用 `strip_optimizer(self.last)` 把 last.pt 的 model/ema 清空（只剩元数据）。如果 last.pt 大小只有 ~160KB（正常应为 50MB+），需要用 `best.pt` 续训。先 `cp best.pt last.pt`，再 `--resume`。

### 目录名冲突

ultralytics 检测到目录已存在时自动加 `-2` 后缀（如 `exp_mosaic_C_close100` → `exp_mosaic_C_close100-2`）。自动化脚本中写死目录名可能找不到正确路径。解决办法: 启动前删除/移走旧残留目录。

### ⚠️ 禁止修改 build_dataloader 函数签名 (2026-07-09)

**绝对不能**修改 `ultralytics/data/build.py` 中的 `build_dataloader` 函数签名或在该模块添加新的 Sampler 类。即使新代码路径未被调用，仅添加参数/类就会导致 DDP 训练在首个 batch 处死锁（480s+/batch 而非正常 2s/batch）。原因与 Python 3.14 `forkserver` 多进程模式下的序列化有关。如需自定义 Sampler，在 `train.py` 层面 monkey-patch。

### ⚠️ cache=disk 在 FAIR1M 合并数据集上会导致 DataLoader 卡死 (2026-07-09)

`cache: disk` 在 24,983 张 TIFF 图片的数据集上会导致 DataLoader worker 无法正常创建，训练卡在第一个 batch。根因可能是 24,983 个 `.npy` 文件 + 96 workers + `forkserver` 的某种交互 bug。使用默认 `cache: false`（实时 TIFF 解码）正常工作。

### 数据集格式与加载 (2026-07-09)

训练集 24,983 张图片全部为 TIFF 格式（原始 8,495 + FAIR1M 16,488）。`cache=false` 下实时 TIFF 解码可正常工作，epoch 1 ~8-17 分钟。需缓存加速时，**不要用 `cache=disk`**，改用 TIFF→JPEG 批量转换（quality=95，训练无损）。

```bash
# 当前可用配置
python train.py --cfg configs/enhanced_m.yaml --fold 0 --name enhanced_m_11cls \
    --epochs 1500 --batch 48 --max-det 400 --close-mosaic 600
```

### DDP 训练死锁排查 (2026-07-09)

症状: "Starting training" 后首个 batch 时间 >100s（正常 <5s），GPU 利用率 0-100% 剧烈波动。
根因: 修改了 ultralytics 核心模块（build.py）的函数签名或类定义 → Python 3.14 forkserver 序列化异常 → worker 创建失败 → DataLoader 卡死。
修复: `git checkout -- ultralytics_src/ultralytics/data/build.py` 回退所有修改。
