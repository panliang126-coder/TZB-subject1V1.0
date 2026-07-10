# YOLO11-OBB → Ascend 910B3 算子兼容 & 避坑指南

## 当前模型概览

| 项目 | 值 |
|------|-----|
| 模型 | yolo11n-obb-p2 |
| ONNX 输入 | `[1, 3, 800, 800]` |
| ONNX 输出 | `[1, 15, 53125]` |
| 算子类型 | 16 种 |
| 总节点 | 421 个 |
| ONNX opset | 12 |

## 算子分布

| 算子 | 数量 | Ascend 支持 | 风险 |
|------|------|-------------|------|
| `Conv` | 117 | ✅ 原生支持 | 无 |
| `Mul` | 106 | ✅ 原生支持 | 无 (SiLU 分解产物) |
| `Sigmoid` | 101 | ✅ 原生支持 | 无 (SiLU 分解产物) |
| `Concat` | 27 | ✅ 原生支持 | 无 |
| `Add` | 19 | ✅ 原生支持 | 无 |
| `Reshape` | 17 | ✅ 原生支持 | 无 |
| `Split` | 14 | ✅ 原生支持 | 无 |
| `Transpose` | 4 | ✅ 原生支持 | 需关注 NCHW/NHWC 转换 |
| `MaxPool` | 3 | ✅ 原生支持 | 无 |
| `Resize` | 3 | ⚠️ 部分支持 | **上采样兼容性** |
| `Sub` | 3 | ✅ 原生支持 | 无 |
| `MatMul` | 2 | ✅ 原生支持 | 无 |
| `Softmax` | 2 | ✅ 原生支持 | 无 |
| `Cos` | 1 | ✅ 原生支持 | OBB 角度计算 |
| `Sin` | 1 | ✅ 原生支持 | OBB 角度计算 |
| `Div` | 1 | ✅ 原生支持 | 无 |

## 一、潜在问题清单

### 1. SiLU 激活函数 (已解决)

YOLO11 使用 SiLU = `x * sigmoid(x)`。

**ONNX 导出表现**: 模型中的 SiLU 已被 PyTorch ONNX exporter 自动分解为 `Mul + Sigmoid`（共 207 个节点）。

**Ascend 支持**: ✅ Ascend CANN 8.1.RC1 原生支持 `Mul` 和 `Sigmoid`，此问题不存在。

**验证方法**:
```bash
# 检查 ONNX 中是否有 SiLU 节点
python -c "
import onnx
m = onnx.load('model.onnx')
silu_ops = [n for n in m.graph.node if n.op_type == 'SiLU']
print(f'SiLU 节点: {len(silu_ops)}')  # 应该为 0
"
```

---

### 2. Resize/Upsample (⚠️ 高风险)

YOLO11 P2 模型包含 3 个 `Resize` 节点（上采样层），这在 Ascend 上是常见问题源。

**问题表现**:
```
ATC error: unsupported op 'Resize' with mode=nearest
ATC error: dynamic size not supported for Resize
```

**根因**: ONNX `Resize` 算子在 opset 11+ 支持多种插值模式和动态尺寸参数，Ascend 的 ATC 可能不支持所有组合。

**解决方案**:

```python
# 方案 1: ONNX 导出时指定 opset=12 (已做)
model.export(format='onnx', opset=12, simplify=True)

# 方案 2: 如果 opset 12 的 Resize 仍不被支持，尝试 opset 11
model.export(format='onnx', opset=11, simplify=True)

# 方案 3: 手动修改 ONNX，将 Resize 的 sizes 设为 Const 而非动态
import onnx
from onnx import helper, numpy_helper
# 找到 Resize 节点，固定其 sizes 输入
```

**当前模型状态**: opset=12, Resize 使用 `nearest` 模式 + 固定 scale。Ascend CANN 8.1 应支持此配置。

---

### 3. Cos/Sin (OBB 角度计算)

YOLO11-OBB 使用了 1 个 `Cos` 和 1 个 `Sin` 节点，用于角度编码/解码。

**Ascend 支持**: ✅ 原生支持。CANN 8.1.RC1 包含 Cos/Sin 的 ai_core 高性能实现。

**注意事项**: 确保 `--precision_mode` 不是 `force_fp16`（否则 Cos/Sin 精度损失可能影响角度回归）。建议使用 `allow_fp32_to_fp16`。

---

### 4. Transpose 与数据布局

4 个 `Transpose` 节点涉及 NCHW ↔ NHWC 转换。

**Ascend 910B3 特性**: Ascend 内部数据布局是 **NHWC** (NC1HWC0)，而 ONNX 模型是 **NCHW**。

**ATC 处理**: ATC 的 `--input_format=NCHW` 会自动插入 transdata 算子进行转换，不影响推理精度。但会增加约 1-3ms 推理延迟。

**优化**: 如果追求极致性能，可将 PyTorch 模型改为 NHWC 格式再导出 ONNX，但工程成本高，精度收益 ≈0，不推荐。

---

### 5. NMS (⚠️ 不可放入模型)

**关键原则**: **NMS 永远不要放在 ONNX 模型内部！**

原因:
1. Ascend ATC 不支持 `NonMaxSuppression` 算子
2. 即使支持，NMS 是 CPU 友好型计算，NPU 执行效率低
3. NMS 参数 (iou_threshold, max_output_size) 应灵活调整

**正确做法**: NMS 在 `infer.py` 中的后处理阶段用 numpy 完成（已实现）。

---

### 6. DFL (Distribution Focal Loss) 解码

YOLO11 的回归分支包含 DFL 解码逻辑（Softmax + 积分）。

**当前模型**: 输出 `[1, 15, 53125]` 中前 4 个通道是已解码的 bbox 坐标，DFL 的 Softmax 已在模型内部完成。

**Ascend 支持**: ✅ Softmax 和 MatMul 均原生支持，无问题。

---

## 二、ATC 编译参数建议

### 推荐配置 (比赛提交用)

```bash
atc \
  --model=best.onnx \
  --framework=5 \
  --output=best \
  --soc_version=Ascend910B3 \
  --input_shape="images:1,3,800,800" \
  --input_format=NCHW \
  --precision_mode=allow_fp32_to_fp16 \
  --output_type=FP32 \
  --op_select_implmode=high_performance \
  --buffer_optimize=off_optimize \
  --log=info \
  --check_report=best_report.json
```

### 参数解读

| 参数 | 推荐值 | 原因 |
|------|--------|------|
| `precision_mode` | `allow_fp32_to_fp16` | Cos/Sin/Angle ops 保留 FP32，其余 FP16 加速 |
| `op_select_implmode` | `high_performance` | 优先使用 ai_core 高性能实现 |
| `output_type` | `FP32` | 输出保持 FP32，避免后处理精度损失 |
| `input_format` | `NCHW` | 与 ONNX 模型一致 |
| `buffer_optimize` | `off_optimize` | 910B3 推荐关闭，减少编译时间 |

### 要不要 Dynamic Shape?

| 场景 | 推荐 | 原因 |
|------|------|------|
| 🏆 **比赛提交** | ❌ **固定 shape** | 固定 shape 编译后推理最快，内存最优 |
| 🔬 **调试/测试** | ✅ 动态 shape | 方便在不同分辨率下测试 |

```bash
# 固定 shape (比赛推荐)
--input_shape="images:1,3,800,800"

# 动态 shape (灵活)
--dynamic_dims="1,3,640,640;1,3,800,800;1,3,1024,1024"
```

---

## 三、算子替换建议

### 不需要替换的算子 (当前模型全部兼容)

本模型 16 种算子全部被 Ascend CANN 8.1.RC1 原生支持，无需替换。

### 如果其他 YOLO 变体遇到问题

| 问题算子 | 替换方案 |
|----------|----------|
| `HardSigmoid` | 用 `Relu6` 模拟: `min(max(x+3,0),6)/6` |
| `GELU` | 用 `Sigmoid` 近似: `x * sigmoid(1.702*x)` |
| `LayerNorm` | 手动展开为 `ReduceMean + Sub + Pow + Sqrt + Div + Mul + Add` |
| `GridSample` | ❌ 无法直接替换，建议修改模型 Forward |
| `NMS` | ❌ 必须移到后处理 |

---

## 四、ONNX 模型优化建议

### 优化流程 (在 ATC 之前)

```bash
# 1. ONNX Simplifier (已做)
python -c "
from ultralytics import YOLO
m = YOLO('best.pt')
m.export(format='onnx', opset=12, simplify=True)
"

# 2. 检查算子兼容性
python -c "
import onnx
m = onnx.load('best.onnx')
ops = set(n.op_type for n in m.graph.node)
print('算子列表:', sorted(ops))
# 全部应在 CANN 8.1 支持列表中
"

# 3. (可选) ONNX 图优化 - 消除冗余 Transpose
import onnx
from onnxsim import simplify
model_sim, check = simplify('best.onnx')
onnx.save(model_sim, 'best_simplified.onnx')

# 4. (可选) ONNX opset 升级/降级
# 如果 ATC 报告有兼容性问题，尝试不同 opset:
# opset 11: 最保守，兼容性最好
# opset 12: 当前使用 (推荐)
# opset 13: 新特性更多
```

### 当前模型优化状态

- ✅ ONNX Simplifier 已应用
- ✅ opset=12
- ✅ 无冗余无算子
- ✅ 无训练专用算子（BN 已 fuse 进 Conv）

---

## 五、精度验证流程

```bash
# 1. PyTorch baseline 推理
python -c "
from ultralytics import YOLO
m = YOLO('best.pt')
results = m.val(data='dataset_yolo/fold_0/data.yaml', split='test')
" | tee pt_metrics.txt

# 2. ONNX 推理验证
python -c "
from ultralytics import YOLO
m = YOLO('best.onnx')
results = m.val(data='dataset_yolo/fold_0/data.yaml', split='test')
" | tee onnx_metrics.txt

# 3. OM 推理验证 (需要在 Ascend 环境)
python infer.py --model best.om --input test_images/ --output om_results/

# 4. 对比 mAP
# PyTorch mAP50-95: 0.4178 (baseline)
# ONNX  mAP50-95: 应与 PyTorch 一致 (误差 < 1e-4)
# OM    mAP50-95: 允许 FP16 精度损失 < 0.002
```

---

## 六、A800/A100 → Ascend 910B3 迁移总结

| 迁移项 | 状态 | 操作 |
|--------|------|------|
| 模型架构 | ✅ 兼容 | 无需修改 |
| ONNX 算子 | ✅ 全部支持 | 无需替换 |
| 输入格式 (NCHW) | ✅ 支持 | ATC 自动转换 |
| SiLU | ✅ 已分解 | Mul+Sigmoid |
| Resize | ⚠️ 需验证 | 见上文解决方案 |
| Cos/Sin (角度) | ✅ 支持 | 注意精度模式 |
| NMS | ❌ 移到后处理 | infer.py 中实现 |
| DFL 解码 | ✅ 支持 | 模型内已完成 |
| 推理分辨率 | ✅ 固定 800 | --input_shape="images:1,3,800,800" |

---

## 七、性能预估

| 阶段 | 耗时 (预估) |
|------|------------|
| 预处理 (resize+norm) | ~2 ms |
| 模型推理 (Ascend 910B3) | ~5-10 ms |
| 后处理 (decode+NMS) | ~2-5 ms |
| **总耗时/张** | **~10-17 ms** |
| **FPS** | **~60-100 FPS** (batch=1) |

> yolo11n 仅 2.7M 参数，在 910B3 上属于超小模型，功耗极低。

---

## 八、快速诊断命令

```bash
# 进入转换容器
docker run --rm -it -v $(pwd):/workspace --entrypoint bash tzb-convert:latest

# 检查环境
which atc && atc --version
echo $ASCEND_HOME_PATH
ls $ASCEND_HOME_PATH/opp/op_impl/ai_core/tbe/  # 查看可用算子

# 手动执行 ATC 看详细报错
atc --model=best.onnx --framework=5 --output=test \
  --soc_version=Ascend910B3 \
  --input_shape="images:1,3,800,800" \
  --log=debug

# 解析编译报告
python3 -c "
import json
with open('best_report.json') as f:
    report = json.load(f)
print('不支持的算子:', report.get('unsupported_ops', []))
print('融合的算子:', report.get('fused_ops', []))
"
```
