"""
CRE 标准可视化模块。

所有图表文字 (标题/坐标轴/图例/注释) 使用英文。
"""

import matplotlib.pyplot as plt
import numpy as np

PLOT_STYLE = {
    "figure.figsize": (14, 6),
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "lines.linewidth": 1.2,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "sans-serif",
}
plt.rcParams.update(PLOT_STYLE)


def plot_regime_timeline(
    series: np.ndarray,
    regime_labels: np.ndarray,
    changepoints: list[int],
    title: str = "Regime Detection",
    save_path: str = None,
) -> plt.Figure:
    """
    绘制序列 + regime 着色 + 变点标记。

    参数:
        series: 时序数据
        regime_labels: 每步的 regime 标签
        changepoints: 变点位置列表
        title: 图表标题
        save_path: 保存路径 (None 则不保存)

    返回:
        Figure 对象
    """
    fig, ax = plt.subplots(figsize=(16, 5))

    n_regimes = len(set(regime_labels))
    colors = plt.cm.Set3(np.linspace(0, 1, max(n_regimes, 3)))

    # 按 regime 着色背景
    for regime_id in range(n_regimes):
        mask = regime_labels == regime_id
        indices = np.where(mask)[0]
        if len(indices) == 0:
            continue
        # 找连续区间
        breaks = np.where(np.diff(indices) > 1)[0]
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks, [len(indices) - 1]])
        for s_idx, e_idx in zip(starts, ends):
            ax.axvspan(indices[s_idx], indices[e_idx], alpha=0.15, color=colors[regime_id])

    # 绘制序列
    ax.plot(series, color="black", linewidth=0.8, alpha=0.8)

    # 标记变点
    for cp in changepoints:
        ax.axvline(x=cp, color="red", linestyle="--", linewidth=1.0, alpha=0.7)

    ax.set_title(title)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Value")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_tfi_comparison(
    tfi_per_model: dict[str, float],
    title: str = "Transition Fragility Index (TFI) by Model",
    save_path: str = None,
) -> plt.Figure:
    """
    绘制各模型的 TFI 对比柱状图。

    参数:
        tfi_per_model: {model_name: TFI}
        title: 标题
        save_path: 保存路径

    返回:
        Figure 对象
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    models = list(tfi_per_model.keys())
    tfi_values = [tfi_per_model[m] for m in models]

    # 按 TFI 排序
    sorted_indices = np.argsort(tfi_values)[::-1]
    sorted_models = [models[i] for i in sorted_indices]
    sorted_tfis = [tfi_values[i] for i in sorted_indices]

    bars = ax.barh(sorted_models, sorted_tfis, color="#d62728", alpha=0.75)

    # TFI=1 参考线 (无脆弱性基准)
    ax.axvline(x=1.0, color="gray", linestyle="--", linewidth=1.0, label="TFI=1 (no fragility)")

    ax.set_xlabel("TFI (higher = more fragile at transitions)")
    ax.set_title(title)
    ax.legend()

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_ranking_comparison(
    mae_ranking: dict[str, int],
    tfi_ranking: dict[str, int],
    title: str = "Global MAE Ranking vs TFI Ranking",
    save_path: str = None,
) -> plt.Figure:
    """
    绘制 MAE 排名 vs TFI 排名的 bump chart / 坡度图。

    参数:
        mae_ranking: {model: rank}
        tfi_ranking: {model: rank}

    返回:
        Figure 对象
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    models = list(mae_ranking.keys())
    colors_map = plt.cm.tab10(np.linspace(0, 1, len(models)))

    for i, model in enumerate(models):
        mae_rank = mae_ranking[model]
        tfi_rank = tfi_ranking[model]

        # 画连接线
        ax.plot([0, 1], [mae_rank, tfi_rank],
                color=colors_map[i], linewidth=2.5, alpha=0.8)
        # 标注模型名
        ax.text(-0.05, mae_rank, model, ha="right", va="center",
                fontsize=10, color=colors_map[i])
        ax.text(1.05, tfi_rank, model, ha="left", va="center",
                fontsize=10, color=colors_map[i])

    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(0.5, len(models) + 0.5)
    ax.invert_yaxis()
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Global MAE Rank", "TFI Rank"])
    ax.set_ylabel("Rank (1 = best)")
    ax.set_title(title)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
