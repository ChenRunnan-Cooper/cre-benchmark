#!/usr/bin/env python3
"""
从已有实验结果生成论文所有图表。

无需重新跑模型推理, 直接读取 results/ 下的 JSON 文件。
生成的图表保存到 paper/figures/ 目录。

运行: python experiments/generate_paper_figures.py
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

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

# 论文主分析使用的 4 个模型 (排除 PatchTST)
MAIN_MODELS = ["chronos-t5-tiny", "chronos-t5-base", "arima", "ets"]

DISPLAY_NAMES = {
    "chronos-t5-tiny": "Chronos-Tiny",
    "chronos-t5-base": "Chronos-Base",
    "arima": "ARIMA",
    "ets": "ETS",
    "patchtst": "PatchTST",
}

MODEL_COLORS = {
    "chronos-t5-tiny": "#1f77b4",
    "chronos-t5-base": "#2ca02c",
    "arima": "#ff7f0e",
    "ets": "#d62728",
    "patchtst": "#9467bd",
}


def load_json(filename):
    """读取 results 目录下的 JSON 文件。"""
    path = RESULTS_DIR / filename
    with open(path) as f:
        return json.load(f)


def fig1_same_vs_transition(data, models, save_path):
    """
    S&P 500: CR-Same vs CR-Transition MAE 柱状对比图。

    展示每个模型在 stable 和 transition 区间的误差差异。
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(models))
    width = 0.35

    same_maes = [data["models"][m]["cr_same_mae"] for m in models]
    trans_maes = [data["models"][m]["cr_transition_mae"] for m in models]
    labels = [DISPLAY_NAMES[m] for m in models]

    bars_same = ax.bar(x - width / 2, same_maes, width, label="CR-Same (stable)",
                       color="#4C72B0", alpha=0.85, edgecolor="white")
    bars_trans = ax.bar(x + width / 2, trans_maes, width, label="CR-Transition",
                        color="#DD8452", alpha=0.85, edgecolor="white")

    ax.set_xlabel("Model")
    ax.set_ylabel("MAE")
    ax.set_title("S&P 500: CR-Same vs CR-Transition MAE")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    # 标注 TFI 值
    for i, m in enumerate(models):
        tfi = data["models"][m]["tfi"]
        ax.annotate(f"TFI={tfi:.2f}",
                    xy=(x[i] + width / 2, trans_maes[i]),
                    xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9, color="#555555")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  fig1 saved: {save_path}")


def fig2_tfi_comparison(data, models, save_path):
    """
    S&P 500: TFI 横向柱状图, 按 TFI 降序排列。
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    tfi_values = {m: data["models"][m]["tfi"] for m in models}

    sorted_models = sorted(tfi_values, key=tfi_values.get, reverse=True)
    sorted_labels = [DISPLAY_NAMES[m] for m in sorted_models]
    sorted_tfis = [tfi_values[m] for m in sorted_models]
    sorted_colors = [MODEL_COLORS[m] for m in sorted_models]

    bars = ax.barh(sorted_labels, sorted_tfis, color=sorted_colors, alpha=0.8, edgecolor="white")

    ax.axvline(x=1.0, color="gray", linestyle="--", linewidth=1.2, label="TFI = 1 (no fragility)")

    ax.set_xlabel("TFI (higher = more fragile at transitions)")
    ax.set_title("S&P 500: Transition Fragility Index by Model")
    ax.legend(loc="lower right")

    for bar, val in zip(bars, sorted_tfis):
        ax.text(val + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=10)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  fig2 saved: {save_path}")


def fig3_ranking_bump(data, models, save_path):
    """
    Aggregate ranking bump chart: MAE rank vs TFI rank。

    用坡度图直观展示排名交叉 (ranking inversion)。
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    mae_ranking = data["ranking"]["mae_ranking"]
    tfi_ranking = data["ranking"]["tfi_ranking"]

    for m in models:
        mae_rank = mae_ranking[m]
        tfi_rank = tfi_ranking[m]
        color = MODEL_COLORS[m]
        label = DISPLAY_NAMES[m]

        ax.plot([0, 1], [mae_rank, tfi_rank], color=color, linewidth=2.5, alpha=0.85)
        ax.scatter([0], [mae_rank], color=color, s=80, zorder=5)
        ax.scatter([1], [tfi_rank], color=color, s=80, zorder=5)

        ax.text(-0.08, mae_rank, label, ha="right", va="center",
                fontsize=10, color=color, fontweight="bold")
        ax.text(1.08, tfi_rank, label, ha="left", va="center",
                fontsize=10, color=color, fontweight="bold")

    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0.3, len(models) + 0.7)
    ax.invert_yaxis()
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Global MAE Rank", "TFI Rank"], fontsize=12)
    ax.set_ylabel("Rank (1 = best)")
    ax.set_title(f"Aggregate Ranking Comparison (Kendall $\\tau$ = {data['ranking']['kendall_tau']:.2f})")
    ax.grid(axis="x", alpha=0)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  fig3 saved: {save_path}")


def fig4_vix_sensitivity(vix_data, save_path):
    """
    VIX threshold sensitivity: disagreement rate + direction consistency。

    左轴: disagreement rate (柱状图)
    图上标注: direction consistency
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    thresholds = sorted(vix_data.keys(), key=int)
    x = np.arange(len(thresholds))
    disagree_rates = [vix_data[t]["disagreement_rate"] * 100 for t in thresholds]
    direction_rates = [vix_data[t]["direction_consistency"] * 100 for t in thresholds]
    n_transitions = [vix_data[t]["n_transitions"] for t in thresholds]

    bars = ax.bar(x, disagree_rates, width=0.5, color="#4C72B0", alpha=0.85, edgecolor="white")

    # 在每个柱上标注 direction consistency 和 transition 数
    for i, (bar, dr, nt) in enumerate(zip(bars, direction_rates, n_transitions)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                f"Dir: {dr:.0f}%\n({nt} trans.)",
                ha="center", va="bottom", fontsize=10, color="#333333")

    ax.set_xlabel("VIX Threshold ($\\theta$)")
    ax.set_ylabel("Disagreement Rate (%)")
    ax.set_title("Model Selection Disagreement across VIX Thresholds")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\theta$ = {t}" for t in thresholds])
    ax.set_ylim(0, 110)

    # 100% direction 标注线
    ax.axhline(y=100, color="#2ca02c", linestyle=":", linewidth=1.0, alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  fig4 saved: {save_path}")


def fig7_energy_tfi(energy_data, save_path):
    """
    能源领域: 每个商品 x 每个模型的 TFI 对比。
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    commodities = list(energy_data.keys())
    models_in_energy = list(energy_data[commodities[0]]["per_model"].keys())

    x = np.arange(len(commodities))
    n_models = len(models_in_energy)
    width = 0.8 / n_models

    commodity_labels = {
        "NG=F": "Natural Gas",
        "CL=F": "WTI Crude",
        "BZ=F": "Brent Crude",
    }

    for i, m in enumerate(models_in_energy):
        tfi_vals = [energy_data[c]["per_model"][m]["tfi"] for c in commodities]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, tfi_vals, width, label=DISPLAY_NAMES.get(m, m),
                      color=MODEL_COLORS.get(m, f"C{i}"), alpha=0.8, edgecolor="white")

    ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=1.2, label="TFI = 1")

    # 标注 disagree/agree
    for j, c in enumerate(commodities):
        is_disagree = energy_data[c].get("disagree", False)
        marker = "Disagree" if is_disagree else "Agree"
        color = "#d62728" if is_disagree else "#2ca02c"
        ax.text(j, ax.get_ylim()[1] * 0.02, marker,
                ha="center", va="bottom", fontsize=9, color=color, fontweight="bold")

    ax.set_xlabel("Commodity")
    ax.set_ylabel("TFI")
    ax.set_title("Energy Domain: TFI by Model and Commodity")
    ax.set_xticks(x)
    ax.set_xticklabels([commodity_labels.get(c, c) for c in commodities])
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  fig7 saved: {save_path}")


def fig5_per_stock_tau(per_stock_data, save_path):
    """
    Per-stock Kendall tau 分布直方图。

    基于 per_stock_analysis.json 重新生成 (4 模型版本)。
    """
    tau_values = list(per_stock_data["per_stock_tau"].values())

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(tau_values, bins=[-1.1, -0.8, -0.5, -0.2, 0.2, 0.5, 0.8, 1.1],
            color="#4C72B0", alpha=0.8, edgecolor="white")
    ax.axvline(x=0, color="red", linestyle="--", linewidth=1.5, label="No correlation")

    mean_tau = np.mean(tau_values)
    ax.axvline(x=mean_tau, color="green", linestyle="-.",
               linewidth=1.5, label=f"Mean $\\tau$ = {mean_tau:.3f}")

    n_neg = sum(1 for t in tau_values if t < 0)
    n_zero = sum(1 for t in tau_values if t == 0)
    n_pos = sum(1 for t in tau_values if t > 0)
    n_total = len(tau_values)

    info_text = f"$\\tau < 0$: {n_neg}/{n_total} ({n_neg/n_total:.0%})\n" \
                f"$\\tau = 0$: {n_zero}/{n_total} ({n_zero/n_total:.0%})\n" \
                f"$\\tau > 0$: {n_pos}/{n_total} ({n_pos/n_total:.0%})"
    ax.text(0.98, 0.95, info_text, transform=ax.transAxes,
            ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))

    ax.set_xlabel("Kendall $\\tau$ (Standard MAE Rank vs TFI Rank)")
    ax.set_ylabel("Number of Assets")
    ax.set_title("Per-Asset Ranking Disagreement Distribution (4 Models, 21 Assets)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  fig5 saved: {save_path}")


def fig6_volatility_vs_tau(per_stock_data, save_path):
    """
    股票波动率 vs Kendall tau 散点图。

    需要从 per_stock_detail 中计算隐含波动率 (使用 std_mae 作为代理)。
    由于原始价格数据不在 JSON 中, 使用 mean std_mae 作为波动率代理。
    """
    from scipy.stats import spearmanr

    tau_dict = per_stock_data["per_stock_tau"]
    detail = per_stock_data["per_stock_detail"]

    # 用各模型 std_mae 的均值作为波动率代理
    vol_proxy = {}
    for stock in tau_dict:
        if stock in detail:
            models_data = detail[stock]
            mean_mae = np.mean([models_data[m]["std_mae"] for m in models_data])
            vol_proxy[stock] = mean_mae

    stocks_with_both = [s for s in tau_dict if s in vol_proxy]
    vols = [vol_proxy[s] for s in stocks_with_both]
    taus = [tau_dict[s] for s in stocks_with_both]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(vols, taus, s=60, alpha=0.7, color="#4C72B0")

    # 标注 stock name
    for stock, v, t in zip(stocks_with_both, vols, taus):
        label = stock.replace("SP500_Index", "S&P500")
        ax.annotate(label, (v, t), fontsize=7, alpha=0.6,
                    xytext=(4, 4), textcoords="offset points")

    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    corr, p = spearmanr(vols, taus)
    ax.set_xlabel("Mean Standard MAE (volatility proxy)")
    ax.set_ylabel("Kendall $\\tau$ (MAE Rank vs TFI Rank)")
    ax.set_title(f"Asset Volatility vs Ranking Disagreement (Spearman $\\rho$ = {corr:.2f}, p = {p:.2f})")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  fig6 saved: {save_path}")


def main():
    """生成论文所有图表。"""
    print("=" * 60)
    print("生成论文图表")
    print("=" * 60)

    # 加载所有数据
    print("\n加载数据...")
    finance_main = load_json("finance_main_experiment.json")
    multi_stock = load_json("multi_stock_experiment.json")
    per_stock = load_json("per_stock_analysis.json")
    vix_sensitivity = load_json("vix_sensitivity.json")
    energy = load_json("energy_experiment.json")
    bootstrap = load_json("bootstrap_ci.json")
    print("  所有数据加载完成")

    # Fig 1: S&P 500 CR-Same vs CR-Transition (4 模型)
    print("\n[Fig 1] S&P 500 CR-Same vs CR-Transition...")
    fig1_same_vs_transition(
        finance_main,
        MAIN_MODELS,
        FIGURES_DIR / "fig1_same_vs_transition.pdf"
    )

    # Fig 2: S&P 500 TFI comparison (4 模型)
    print("\n[Fig 2] S&P 500 TFI comparison...")
    fig2_tfi_comparison(
        finance_main,
        MAIN_MODELS,
        FIGURES_DIR / "fig2_tfi_comparison.pdf"
    )

    # Fig 3: Aggregate ranking bump chart (4 模型)
    print("\n[Fig 3] Aggregate ranking bump chart...")
    fig3_ranking_bump(
        multi_stock,
        MAIN_MODELS,
        FIGURES_DIR / "fig3_ranking_disagreement.pdf"
    )

    # Fig 4: VIX sensitivity (新)
    print("\n[Fig 4] VIX threshold sensitivity...")
    fig4_vix_sensitivity(
        vix_sensitivity,
        FIGURES_DIR / "fig4_vix_sensitivity.pdf"
    )

    # Fig 5: Per-stock tau distribution (4 模型)
    print("\n[Fig 5] Per-stock tau distribution...")
    fig5_per_stock_tau(
        per_stock,
        FIGURES_DIR / "fig5_per_stock_tau_distribution.pdf"
    )

    # Fig 6: Volatility vs tau
    print("\n[Fig 6] Volatility vs tau...")
    fig6_volatility_vs_tau(
        per_stock,
        FIGURES_DIR / "fig6_volatility_vs_tau.pdf"
    )

    # Fig 7: Energy domain TFI (新)
    print("\n[Fig 7] Energy domain TFI...")
    fig7_energy_tfi(
        energy,
        FIGURES_DIR / "fig7_energy_tfi.pdf"
    )

    print("\n" + "=" * 60)
    print(f"所有图表已保存到 {FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
