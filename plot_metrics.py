#!/usr/bin/env python3
"""
训练指标可视化 — 含 Competition F1
====================================
用法:
    # 手动调用
    python plot_metrics.py                          # 自动找最新的 results.csv
    python plot_metrics.py runs/xxx/results.csv     # 指定文件
    python plot_metrics.py --watch 60               # 每60秒自动刷新
    python plot_metrics.py --watch 10 --once        # 只画一次立即退出

    # 程序化调用（训练时）
    from plot_metrics import plot_training_metrics
    plot_training_metrics(csv_path, save_path, title='...')
"""

import sys
import time
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 无 GUI 后端
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════════════════
#  工具函数
# ══════════════════════════════════════════════════════════════════

def find_latest_csv() -> Path | None:
    """自动查找最新的 results.csv"""
    runs_dir = Path(__file__).parent / 'runs'
    if not runs_dir.exists():
        return None
    csvs = sorted(runs_dir.rglob('results.csv'), key=lambda p: p.stat().st_mtime, reverse=True)
    return csvs[0] if csvs else None


def load_data(csv_path: Path) -> pd.DataFrame:
    """加载并清洗 results.csv"""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    return df


# ══════════════════════════════════════════════════════════════════
#  主绘图函数
# ══════════════════════════════════════════════════════════════════

def plot_training_metrics(csv_path, save_path=None, title=''):
    """
    绘制完整训练指标面板（含 Competition F1）。

    Args:
        csv_path:   results.csv 路径 (str | Path)
        save_path:  图片保存路径，默认为 csv 同目录下的 training_metrics.png
        title:      图表标题
    """
    csv_path = Path(csv_path)
    df = load_data(csv_path)
    epochs = df['epoch'].values

    if save_path is None:
        save_path = str(csv_path.parent / 'training_metrics.png')

    fig, axes = plt.subplots(3, 3, figsize=(22, 17))
    title_text = title or f'YOLO11-OBB Training Metrics (Epoch {len(df)})'
    fig.suptitle(title_text, fontsize=16, fontweight='bold', y=0.98)

    # 配色
    c_train = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    c_val   = ['#17becf', '#e377c2', '#8c564b', '#bcbd22']
    c_metrics = ['#1f77b4', '#ff7f0e', '#e377c2']

    # ── Row 1 ──────────────────────────────────────────────────

    # [0,0] Train Loss
    ax = axes[0, 0]
    for col, color in zip(['train/box_loss', 'train/cls_loss', 'train/dfl_loss', 'train/angle_loss'], c_train):
        if col in df.columns:
            ax.plot(epochs, df[col], color=color, alpha=0.7, lw=0.8, label=col.split('/')[1])
    ax.set_title('Train Loss', fontweight='bold')
    ax.set_ylabel('Loss')
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(epochs) * 1.02)

    # [0,1] Val Loss
    ax = axes[0, 1]
    for col, color in zip(['val/box_loss', 'val/cls_loss', 'val/dfl_loss', 'val/angle_loss'], c_val):
        if col in df.columns:
            ax.plot(epochs, df[col], color=color, alpha=0.7, lw=0.8, label=col.split('/')[1])
    ax.set_title('Val Loss', fontweight='bold')
    ax.set_ylabel('Loss')
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(epochs) * 1.02)

    # [0,2] DFL + Angle Loss (train & val)
    ax = axes[0, 2]
    for prefix, style in [('train', '-'), ('val', '--')]:
        for loss_name, color in [('dfl_loss', '#1f77b4'), ('angle_loss', '#2ca02c')]:
            col = f'{prefix}/{loss_name}'
            if col in df.columns:
                ax.plot(epochs, df[col], color=color, lw=0.8, alpha=0.7, linestyle=style,
                        label=f'{prefix} {loss_name.split("_")[0]}')
    ax.set_title('DFL & Angle Loss', fontweight='bold')
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(epochs) * 1.02)

    # ── Row 2 ──────────────────────────────────────────────────

    # [1,0]  mAP + Competition F1 (核心指标区)
    ax = axes[1, 0]
    # mAP50, mAP50-95
    for col, color, lbl in [
        ('metrics/mAP50(B)', '#1f77b4', 'mAP50'),
        ('metrics/mAP50-95(B)', '#ff7f0e', 'mAP50-95'),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], color=color, lw=1.2, label=lbl, alpha=0.8)
            max_idx = df[col].idxmax()
            ax.annotate(f'{df[col].max():.4f}', (epochs[max_idx], df[col].max()),
                        textcoords="offset points", xytext=(0, 10), fontsize=7,
                        color=color, ha='center',
                        arrowprops=dict(arrowstyle='->', color=color, alpha=0.5))
    #  Competition F1 — 高亮
    f1_col = 'metrics/competition_f1(B)'
    if f1_col in df.columns and df[f1_col].max() > 0:
        ax.plot(epochs, df[f1_col], color='#e74c3c', lw=2.0, label='Competition F1', zorder=5)
        max_idx = df[f1_col].idxmax()
        ax.annotate(f'{df[f1_col].max():.4f}',
                    (epochs[max_idx], df[f1_col].max()),
                    textcoords="offset points", xytext=(0, 14), fontsize=9,
                    color='#e74c3c', ha='center', fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='#e74c3c', alpha=0.7, lw=1.5))
        # 虚线上限
        ax.axhline(y=df[f1_col].max(), color='#e74c3c', linestyle=':', alpha=0.4, lw=0.8)
    ax.set_title('Val Metrics (mAP + Competition F1)', fontweight='bold')
    ax.set_ylabel('Score')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(epochs) * 1.02)

    # [1,1] Precision & Recall
    ax = axes[1, 1]
    for col, color in zip(['metrics/precision(B)', 'metrics/recall(B)'], c_metrics[:2]):
        if col in df.columns:
            ax.plot(epochs, df[col], color=color, lw=1.0, label=col.split('/')[1].replace('(B)', ''))
    ax.set_title('Precision & Recall', fontweight='bold')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(epochs) * 1.02)

    # [1,2] Box & Cls Loss (train vs val)
    ax = axes[1, 2]
    for loss_name, colors in [('box_loss', ('#1f77b4', '#ff7f0e')), ('cls_loss', ('#2ca02c', '#d62728'))]:
        t_col = f'train/{loss_name}'
        v_col = f'val/{loss_name}'
        if t_col in df.columns:
            ax.plot(epochs, df[t_col], color=colors[0], alpha=0.6, lw=0.8, label=f'train {loss_name.split("_")[0]}')
        if v_col in df.columns:
            ax.plot(epochs, df[v_col], color=colors[1], alpha=0.6, lw=0.8, linestyle='--', label=f'val {loss_name.split("_")[0]}')
    ax.set_title('Box & Cls Loss (Train vs Val)', fontweight='bold')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(epochs) * 1.02)

    # ── Row 3 ──────────────────────────────────────────────────

    # [2,0] Learning Rate
    ax = axes[2, 0]
    lr_cols = [c for c in df.columns if c.startswith('lr/')]
    if lr_cols:
        colors_lr = plt.cm.viridis(np.linspace(0, 0.85, len(lr_cols)))
        for col, color in zip(lr_cols, colors_lr):
            ax.plot(epochs, df[col], color=color, lw=0.8, label=col, alpha=0.7)
    ax.set_title('Learning Rate Schedule', fontweight='bold')
    ax.set_ylabel('LR')
    ax.set_xlabel('Epoch')
    if lr_cols:
        ax.legend(fontsize=6, loc='upper right', ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(epochs) * 1.02)

    # [2,1] Time
    ax = axes[2, 1]
    if 'time' in df.columns:
        time_hours = df['time'] / 3600.0
        ax.plot(epochs, time_hours, color='#555555', lw=1.2)
        ax.fill_between(epochs, 0, time_hours, color='#555555', alpha=0.1)
        ax.set_title('Cumulative Time', fontweight='bold')
        ax.set_ylabel('Time (hours)')
        ax.set_xlabel('Epoch')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, max(epochs) * 1.02)

    # [2,2] Summary Panel
    ax = axes[2, 2]
    ax.axis('off')

    lines = [
        f"Experiment: {Path(save_path).stem}",
        f"Total Epochs: {len(df)}",
        f"",
        f"═══ Best mAP ═══",
    ]
    for col in ['metrics/mAP50(B)', 'metrics/mAP50-95(B)']:
        if col in df.columns:
            name = col.split('/')[1].replace('(B)', '')
            best = df[col].max()
            ep = int(df.loc[df[col].idxmax(), 'epoch'])
            lines.append(f"  {name}: {best:.4f} @ ep{ep}")

    lines.append("")
    lines.append("═══ Competition F1 (IoU=0.3) ═══")
    if f1_col in df.columns and df[f1_col].max() > 0:
        best_f1 = df[f1_col].max()
        f1_ep = int(df.loc[df[f1_col].idxmax(), 'epoch'])
        lines.append(f"   Best F1: {best_f1:.4f} @ ep{f1_ep}")
        lines.append(f"    Final F1: {df[f1_col].iloc[-1]:.4f}")
    else:
        lines.append("  (not available)")

    lines.append("")
    lines.append("═══ Final Loss ═══")
    for col in ['train/box_loss', 'train/cls_loss', 'train/dfl_loss', 'train/angle_loss']:
        if col in df.columns:
            name = col.split('/')[1]
            lines.append(f"  {name}: {df[col].iloc[-1]:.4f}")

    lines.append("")
    lines.append(f"═══ Info ═══")
    lines.append(f"  Data points: {len(df)}")
    if 'time' in df.columns:
        total_h = df['time'].iloc[-1] / 3600
        lines.append(f"  Total time: {total_h:.1f}h")
        if len(df) > 0:
            lines.append(f"  ~{total_h / len(df) * 60:.0f}s/epoch")

    ax.text(0.05, 0.95, '\n'.join(lines), transform=ax.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)  # 释放内存
    return save_path


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

def main():
    watch_mode = False
    watch_interval = 60
    csv_path = None

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == '--watch':
            watch_mode = True
            if i + 1 < len(args) and args[i + 1].lstrip('-').isdigit():
                watch_interval = int(args[i + 1])
                i += 1
        elif args[i] == '--once':
            pass  # 兼容标志，无实际操作
        elif args[i].endswith('.csv'):
            csv_path = Path(args[i])
        i += 1

    if csv_path is None:
        csv_path = find_latest_csv()

    if csv_path is None or not csv_path.exists():
        print("❌ results.csv not found, please specify path")
        sys.exit(1)

    print(f"📂 Data source: {csv_path}")

    save_path = str(csv_path.parent / 'training_metrics.png')

    if watch_mode:
        print(f"👀 Watch mode: refresh every {watch_interval}s (Ctrl+C to exit)")
        try:
            while True:
                df = load_data(csv_path)
                plot_training_metrics(csv_path, save_path,
                                      title=f'Training Progress — Epoch {len(df)}')
                print(f"   ✅ Updated: {time.strftime('%H:%M:%S')}, Epochs: {len(df)}")
                time.sleep(watch_interval)
        except KeyboardInterrupt:
            print("\n👋 Watch mode stopped")
    else:
        df = load_data(csv_path)
        plot_training_metrics(csv_path, save_path,
                              title=f'Training Metrics (Epoch 1–{len(df)})')
        print(f"✅ Chart saved: {save_path}")


if __name__ == '__main__':
    main()
