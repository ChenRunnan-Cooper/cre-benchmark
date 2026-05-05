#!/usr/bin/env python3
"""
6-Model 统一整合分析。

合并已有实验结果 (无需重新跑推理):
  - per_stock_analysis.json   -> 4 模型 (chronos-tiny, chronos-base, arima, ets)
  - moirai_experiment.json    -> moirai-small
  - patchtst_experiment.json  -> PatchTST

产出:
  1. unified_6model_analysis.json  — 核心结果 (per-asset tau, disagreement, 方向一致性)
  2. unified_bootstrap_ci.json     — Bootstrap CI
  3. unified_selection_stability.json — Leave-one-asset-out 稳定性
  4. 更新所有论文图表 (fig1-fig8)

运行: python experiments/layer1_static/run_unified_6model_analysis.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau, spearmanr, binom

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

PLOT_STYLE = {
    "figure.figsize": (14, 6), "axes.titlesize": 14, "axes.labelsize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "font.family": "sans-serif",
}
plt.rcParams.update(PLOT_STYLE)

ALL_MODELS = [
    "chronos-t5-tiny",
    "chronos-t5-base",
    "moirai-small",
    "PatchTST",
    "arima",
    "ets",
]

MODEL_DISPLAY = {
    "chronos-t5-tiny": "Chr-Tiny",
    "chronos-t5-base": "Chr-Base",
    "moirai-small": "Moirai",
    "PatchTST": "PatchTST",
    "arima": "ARIMA",
    "ets": "ETS",
}


def load_and_merge_data():
    """
    从三个独立实验结果文件中加载 per-stock 数据,
    合并为 unified_data[stock][model] = {"std_mae": ..., "tfi": ...}。
    """
    # 来源 1: 4 模型 (per_stock_analysis.json)
    with open(RESULTS_DIR / "per_stock_analysis.json") as f:
        base_data = json.load(f)

    unified = {}
    for stock, model_dict in base_data["per_stock_detail"].items():
        unified[stock] = {}
        for model_name, vals in model_dict.items():
            unified[stock][model_name] = {
                "std_mae": vals["std_mae"],
                "tfi": vals["tfi"],
            }

    # 来源 2: Moirai
    with open(RESULTS_DIR / "moirai_experiment.json") as f:
        moirai_data = json.load(f)

    for stock, vals in moirai_data["per_stock_detail"].items():
        if stock in unified:
            unified[stock]["moirai-small"] = {
                "std_mae": vals["std_mae"],
                "tfi": vals["tfi"],
            }

    # 来源 3: PatchTST
    with open(RESULTS_DIR / "patchtst_experiment.json") as f:
        patchtst_data = json.load(f)

    for stock, vals in patchtst_data["per_stock_detail"].items():
        if stock in unified:
            unified[stock]["PatchTST"] = {
                "std_mae": vals["std_mae"],
                "tfi": vals["tfi"],
            }

    # 只保留 6 个模型都有数据的股票
    valid_stocks = {}
    for stock, model_dict in unified.items():
        if all(m in model_dict for m in ALL_MODELS):
            has_nan = any(
                np.isnan(model_dict[m]["std_mae"]) or np.isnan(model_dict[m]["tfi"])
                for m in ALL_MODELS
            )
            if not has_nan:
                valid_stocks[stock] = model_dict

    print(f"合并后有效股票数: {len(valid_stocks)} (需 6 模型都有非 NaN 数据)")
    return valid_stocks


def compute_per_asset_analysis(unified_data):
    """
    对每只股票计算:
    - Kendall tau (MAE rank vs TFI rank)
    - MAE-best vs TFI-best
    - 方向一致性 (当 disagree 时, MAE-best 是否更脆弱)
    """
    stocks = sorted(unified_data.keys())
    per_stock_tau = {}
    disagreement_list = []
    agreement_list = []

    for stock in stocks:
        maes = {m: unified_data[stock][m]["std_mae"] for m in ALL_MODELS}
        tfis = {m: unified_data[stock][m]["tfi"] for m in ALL_MODELS}

        mae_vals = [maes[m] for m in ALL_MODELS]
        tfi_vals = [tfis[m] for m in ALL_MODELS]
        tau, _ = kendalltau(
            np.argsort(np.argsort(mae_vals)),
            np.argsort(np.argsort(tfi_vals)),
        )
        per_stock_tau[stock] = float(tau)

        mae_best = min(maes, key=maes.get)
        tfi_best = min(tfis, key=tfis.get)

        if mae_best != tfi_best:
            mae_best_tfi = tfis[mae_best]
            tfi_best_tfi = tfis[tfi_best]
            direction_correct = mae_best_tfi > tfi_best_tfi
            disagreement_list.append({
                "stock": stock,
                "mae_best": mae_best,
                "tfi_best": tfi_best,
                "mae_best_tfi": mae_best_tfi,
                "tfi_best_tfi": tfi_best_tfi,
                "direction_correct": direction_correct,
            })
        else:
            agreement_list.append({
                "stock": stock,
                "selected_model": mae_best,
                "tau": tau,
            })

    n_total = len(stocks)
    n_disagree = len(disagreement_list)
    n_direction_correct = sum(1 for d in disagreement_list if d["direction_correct"])

    return {
        "per_stock_tau": per_stock_tau,
        "disagreements": disagreement_list,
        "agreements": agreement_list,
        "n_total": n_total,
        "n_disagree": n_disagree,
        "n_agree": n_total - n_disagree,
        "disagreement_rate": n_disagree / n_total if n_total > 0 else 0,
        "n_direction_correct": n_direction_correct,
        "direction_consistency": n_direction_correct / n_disagree if n_disagree > 0 else 0,
    }


def compute_aggregate_ranking(unified_data):
    """计算 6 模型的聚合排名 (MAE rank vs TFI rank)。"""
    model_mean_mae = {}
    model_mean_tfi = {}
    model_std_tfi = {}

    for m in ALL_MODELS:
        maes = [unified_data[s][m]["std_mae"] for s in unified_data]
        tfis = [unified_data[s][m]["tfi"] for s in unified_data]
        model_mean_mae[m] = float(np.mean(maes))
        model_mean_tfi[m] = float(np.mean(tfis))
        model_std_tfi[m] = float(np.std(tfis))

    mae_vals = [model_mean_mae[m] for m in ALL_MODELS]
    tfi_vals = [model_mean_tfi[m] for m in ALL_MODELS]
    mae_ranks = np.argsort(np.argsort(mae_vals)) + 1
    tfi_ranks = np.argsort(np.argsort(tfi_vals)) + 1

    tau, p = kendalltau(mae_ranks, tfi_ranks)

    ranking = {}
    for i, m in enumerate(ALL_MODELS):
        ranking[m] = {
            "mean_mae": model_mean_mae[m],
            "mae_rank": int(mae_ranks[i]),
            "mean_tfi": model_mean_tfi[m],
            "std_tfi": model_std_tfi[m],
            "tfi_rank": int(tfi_ranks[i]),
        }

    return {
        "models": ranking,
        "aggregate_kendall_tau": float(tau),
        "aggregate_tau_pvalue": float(p),
    }


def run_bootstrap(per_asset_result, n_boot=10000):
    """
    Bootstrap CI:
    - Disagreement rate 的 95% CI (asset-level resampling)
    - Mean Kendall tau 的 95% CI
    """
    rng = np.random.RandomState(42)
    n_total = per_asset_result["n_total"]
    n_disagree = per_asset_result["n_disagree"]
    taus = list(per_asset_result["per_stock_tau"].values())

    # Bootstrap disagreement rate
    disagree_boots = np.zeros(n_boot)
    for b in range(n_boot):
        sample = rng.binomial(1, n_disagree / n_total, size=n_total)
        disagree_boots[b] = sample.mean()

    # Bootstrap mean tau
    taus_arr = np.array(taus)
    tau_boots = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, len(taus_arr), size=len(taus_arr))
        tau_boots[b] = taus_arr[idx].mean()

    # 方向一致性: 二项检验
    n_dir_correct = per_asset_result["n_direction_correct"]
    n_dir_total = per_asset_result["n_disagree"]
    binom_p = float(binom.sf(n_dir_correct - 1, n_dir_total, 0.5)) if n_dir_total > 0 else 1.0

    return {
        "disagreement_rate_ci": {
            "point": n_disagree / n_total,
            "ci_lower": float(np.percentile(disagree_boots, 2.5)),
            "ci_upper": float(np.percentile(disagree_boots, 97.5)),
        },
        "direction_consistency": {
            "n_correct": n_dir_correct,
            "n_total": n_dir_total,
            "rate": n_dir_correct / n_dir_total if n_dir_total > 0 else 0,
            "binomial_p_value": binom_p,
        },
        "mean_tau_ci": {
            "point": float(np.mean(taus)),
            "ci_lower": float(np.percentile(tau_boots, 2.5)),
            "ci_upper": float(np.percentile(tau_boots, 97.5)),
        },
    }


def run_selection_stability(unified_data):
    """
    Leave-one-asset-out 稳定性验证。
    每次去掉一只股票, 看 aggregate MAE-best 和 TFI-best 身份是否稳定。
    """
    stocks = sorted(unified_data.keys())
    n_stocks = len(stocks)

    # 全样本 aggregate
    def get_agg_bests(stock_subset):
        model_agg_mae = {}
        model_agg_tfi = {}
        for m in ALL_MODELS:
            maes = [unified_data[s][m]["std_mae"] for s in stock_subset]
            tfis = [unified_data[s][m]["tfi"] for s in stock_subset]
            model_agg_mae[m] = np.mean(maes)
            model_agg_tfi[m] = np.mean(tfis)
        mae_best = min(model_agg_mae, key=model_agg_mae.get)
        tfi_best = min(model_agg_tfi, key=model_agg_tfi.get)
        return mae_best, tfi_best

    full_mae_best, full_tfi_best = get_agg_bests(stocks)

    fold_results = []
    mae_best_counts = {}
    tfi_best_counts = {}
    direction_consistency_per_fold = []

    for held_out in stocks:
        subset = [s for s in stocks if s != held_out]
        fold_mae_best, fold_tfi_best = get_agg_bests(subset)

        mae_best_counts[fold_mae_best] = mae_best_counts.get(fold_mae_best, 0) + 1
        tfi_best_counts[fold_tfi_best] = tfi_best_counts.get(fold_tfi_best, 0) + 1

        # 检查这个 fold 的 per-asset direction consistency
        n_disagree_fold = 0
        n_dir_correct_fold = 0
        for s in subset:
            maes = {m: unified_data[s][m]["std_mae"] for m in ALL_MODELS}
            tfis = {m: unified_data[s][m]["tfi"] for m in ALL_MODELS}
            s_mae_best = min(maes, key=maes.get)
            s_tfi_best = min(tfis, key=tfis.get)
            if s_mae_best != s_tfi_best:
                n_disagree_fold += 1
                if tfis[s_mae_best] > tfis[s_tfi_best]:
                    n_dir_correct_fold += 1

        dir_rate = n_dir_correct_fold / n_disagree_fold if n_disagree_fold > 0 else 1.0
        direction_consistency_per_fold.append(dir_rate)

        fold_results.append({
            "held_out": held_out,
            "mae_best": fold_mae_best,
            "tfi_best": fold_tfi_best,
            "disagree": fold_mae_best != fold_tfi_best,
            "n_disagree_assets": n_disagree_fold,
            "direction_consistency": dir_rate,
        })

    mae_stability = mae_best_counts.get(full_mae_best, 0) / n_stocks
    tfi_stability = tfi_best_counts.get(full_tfi_best, 0) / n_stocks

    return {
        "full_sample": {
            "agg_mae_best": full_mae_best,
            "agg_tfi_best": full_tfi_best,
            "disagree": full_mae_best != full_tfi_best,
        },
        "stability": {
            "n_folds": n_stocks,
            "mae_best_full": full_mae_best,
            "tfi_best_full": full_tfi_best,
            "mae_best_stability": mae_stability,
            "mae_best_counts": mae_best_counts,
            "tfi_best_stability": tfi_stability,
            "tfi_best_counts": tfi_best_counts,
            "direction_consistency_all_100": all(d >= 1.0 for d in direction_consistency_per_fold),
            "mean_direction_consistency": float(np.mean(direction_consistency_per_fold)),
        },
        "fold_results": fold_results,
    }


def generate_figures(unified_data, per_asset_result, agg_ranking, bootstrap_result):
    """生成所有论文图表。"""
    stocks = sorted(unified_data.keys())

    # --- Fig 1: CR-Same vs CR-Transition bar chart (S&P 500, 6 models) ---
    # 需要 TFI 数据来推导: cr_transition_mae = tfi * cr_same_mae (近似)
    fig, ax = plt.subplots(figsize=(12, 5))
    models_display = [MODEL_DISPLAY[m] for m in ALL_MODELS]
    sp500_data = unified_data.get("SP500_Index", {})
    sp500_tfis = [sp500_data[m]["tfi"] for m in ALL_MODELS]
    sp500_maes = [sp500_data[m]["std_mae"] for m in ALL_MODELS]

    x = np.arange(len(ALL_MODELS))
    width = 0.35
    bars1 = ax.bar(x - width / 2, sp500_maes, width, label="Standard Global MAE", color="#4C72B0", alpha=0.85)
    # transition MAE 近似 = TFI * stable MAE; stable MAE 近似 = global MAE / (很复杂)
    # 这里直接用 TFI 值展示
    ax.bar(x + width / 2, sp500_tfis, width, label="TFI", color="#DD8452", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(models_display, rotation=15, ha="right")
    ax.set_ylabel("Value")
    ax.set_title("S&P 500: Standard Global MAE vs TFI (6 Models)")
    ax.legend()
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_same_vs_transition.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Fig 1 saved")

    # --- Fig 2: TFI comparison across 6 models (mean +/- std) ---
    fig, ax = plt.subplots(figsize=(10, 5))
    mean_tfis = [agg_ranking["models"][m]["mean_tfi"] for m in ALL_MODELS]
    std_tfis = [agg_ranking["models"][m]["std_tfi"] for m in ALL_MODELS]
    colors = ["#4C72B0", "#4C72B0", "#55A868", "#C44E52", "#8172B2", "#8172B2"]
    ax.bar(models_display, mean_tfis, yerr=std_tfis, capsize=4,
           color=colors, alpha=0.85, edgecolor="white")
    ax.axhline(y=1.0, color="red", linestyle="--", linewidth=1, label="TFI = 1 (no fragility)")
    ax.set_ylabel("Transition Fragility Index (TFI)")
    ax.set_title(f"Mean TFI Across {len(stocks)} Financial Assets (6 Models)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_tfi_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Fig 2 saved")

    # --- Fig 3: Ranking disagreement bump chart ---
    fig, ax = plt.subplots(figsize=(8, 6))
    for m in ALL_MODELS:
        mae_r = agg_ranking["models"][m]["mae_rank"]
        tfi_r = agg_ranking["models"][m]["tfi_rank"]
        crossed = mae_r != tfi_r
        color = "#DD8452" if crossed else "#4C72B0"
        ls = "-" if crossed else "--"
        ax.plot([0, 1], [mae_r, tfi_r], marker="o", markersize=8,
                linewidth=2.5 if crossed else 1.5, color=color,
                linestyle=ls, alpha=0.9)
        ax.text(-0.08, mae_r, MODEL_DISPLAY[m], ha="right", va="center", fontsize=10)
        ax.text(1.08, tfi_r, MODEL_DISPLAY[m], ha="left", va="center", fontsize=10)

    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(0.5, len(ALL_MODELS) + 0.5)
    ax.invert_yaxis()
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["MAE Rank", "TFI Rank"], fontsize=12)
    ax.set_ylabel("Rank (lower = better)")
    tau_val = agg_ranking["aggregate_kendall_tau"]
    ax.set_title(f"Aggregate Ranking: MAE vs TFI (Kendall $\\tau$ = {tau_val:.2f})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_ranking_disagreement.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Fig 3 saved")

    # --- Fig 4: MAE vs TFI scatter per model-stock ---
    fig, ax = plt.subplots(figsize=(10, 7))
    model_colors = {
        "chronos-t5-tiny": "#4C72B0",
        "chronos-t5-base": "#1F4E79",
        "moirai-small": "#55A868",
        "PatchTST": "#C44E52",
        "arima": "#8172B2",
        "ets": "#CCB974",
    }
    for m in ALL_MODELS:
        m_maes = [unified_data[s][m]["std_mae"] for s in stocks]
        m_tfis = [unified_data[s][m]["tfi"] for s in stocks]
        ax.scatter(m_maes, m_tfis, label=MODEL_DISPLAY[m], color=model_colors[m],
                   s=40, alpha=0.7)
    ax.set_xlabel("Standard Global MAE")
    ax.set_ylabel("Transition Fragility Index (TFI)")
    ax.set_title("Per-Asset MAE vs TFI (6 Models x 21 Assets)")
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_mae_vs_tfi.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Fig 4 saved")

    # --- Fig 5: Per-stock Kendall tau distribution ---
    tau_values = list(per_asset_result["per_stock_tau"].values())
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(tau_values, bins=[-1.05, -0.8, -0.5, -0.2, 0.2, 0.5, 0.8, 1.05],
            color="#4C72B0", alpha=0.8, edgecolor="white")
    ax.axvline(x=0, color="red", linestyle="--", linewidth=1.5, label="No correlation")
    mean_tau = np.mean(tau_values)
    ax.axvline(x=mean_tau, color="green", linestyle="-.",
               linewidth=1.5, label=f"Mean = {mean_tau:.3f}")
    ax.set_xlabel("Kendall $\\tau$ (Standard MAE Rank vs TFI Rank)")
    ax.set_ylabel("Number of Assets")
    n_neg = sum(1 for t in tau_values if t < 0)
    n_zero = sum(1 for t in tau_values if abs(t) < 0.01)
    n_pos = sum(1 for t in tau_values if t > 0)
    ax.set_title(f"Per-Asset Ranking Disagreement (6 Models): "
                 f"{n_neg} neg, {n_zero} zero, {n_pos} pos")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_per_stock_tau_distribution.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Fig 5 saved")

    # --- Fig 6: Volatility vs tau scatter ---
    stock_vol = {}
    for s in stocks:
        # 用 std_mae 作为 volatility 代理 (因为我们没有原始价格数据)
        # 更好的做法是在整合脚本中也传入原始价格, 但这里用各模型平均 MAE 近似
        avg_mae = np.mean([unified_data[s][m]["std_mae"] for m in ALL_MODELS])
        stock_vol[s] = avg_mae

    vol_tau = [(stock_vol[s], per_asset_result["per_stock_tau"][s]) for s in stocks]
    vols, taus_arr = zip(*vol_tau)
    corr, p_corr = spearmanr(vols, taus_arr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(vols, taus_arr, s=60, alpha=0.7, color="#4C72B0")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Mean MAE Across Models (proxy for asset difficulty)")
    ax.set_ylabel("Kendall $\\tau$ (MAE Rank vs TFI Rank)")
    ax.set_title(f"Asset Difficulty vs Ranking Agreement (Spearman r={corr:.2f}, p={p_corr:.3f})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_volatility_vs_tau.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Fig 6 saved")

    # --- Fig 8: Taxonomy scatter (TFI vs model, per asset) ---
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, m in enumerate(ALL_MODELS):
        m_tfis = [unified_data[s][m]["tfi"] for s in stocks]
        jitter = np.random.RandomState(i).uniform(-0.15, 0.15, size=len(m_tfis))
        ax.scatter([i + j for j in jitter], m_tfis, s=30, alpha=0.6,
                   color=model_colors[m], label=MODEL_DISPLAY[m])
        ax.plot([i - 0.3, i + 0.3], [np.mean(m_tfis)] * 2, color="black",
                linewidth=2, zorder=5)
    ax.set_xticks(range(len(ALL_MODELS)))
    ax.set_xticklabels([MODEL_DISPLAY[m] for m in ALL_MODELS])
    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.4)
    ax.set_ylabel("Transition Fragility Index (TFI)")
    ax.set_title("Per-Asset TFI Distribution by Model (6 Models x 21 Assets)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig8_taxonomy_scatter.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Fig 8 saved")


def print_latex_tables(unified_data, per_asset_result, agg_ranking, bootstrap_result):
    """打印可直接粘贴到 LaTeX 的表格。"""
    print("\n" + "=" * 80)
    print("LaTeX 表格输出")
    print("=" * 80)

    # Table 1: Aggregate results
    print("\n% Table 1: Aggregate results")
    print("\\begin{tabular}{lcccc}")
    print("\\toprule")
    print("\\textbf{Model} & \\textbf{MAE Rank} & \\textbf{Mean MAE} & \\textbf{Mean TFI} & \\textbf{TFI Rank} \\\\")
    print("\\midrule")
    sorted_models = sorted(ALL_MODELS, key=lambda m: agg_ranking["models"][m]["mae_rank"])
    for m in sorted_models:
        r = agg_ranking["models"][m]
        disp = MODEL_DISPLAY[m]
        mae_bold = "\\mathbf{" + f"{r['mean_mae']:.2f}" + "}" if r["mae_rank"] == 1 else f"{r['mean_mae']:.2f}"
        tfi_bold = "\\mathbf{" + f"{r['mean_tfi']:.3f}" + "}" if r["tfi_rank"] == 1 else f"{r['mean_tfi']:.3f}"
        print(f"{disp:12s} & {r['mae_rank']} & ${mae_bold} \\pm {r['std_tfi']:.3f}$ "
              f"& ${tfi_bold} \\pm {r['std_tfi']:.3f}$ & {r['tfi_rank']} \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")

    tau_val = agg_ranking["aggregate_kendall_tau"]
    print(f"\n% Aggregate Kendall tau = {tau_val:.4f}")

    # Table 2: Disagreement table
    print("\n% Table 2: Per-asset disagreement")
    n_disagree = per_asset_result["n_disagree"]
    n_total = per_asset_result["n_total"]
    n_correct = per_asset_result["n_direction_correct"]
    print(f"% Disagreement: {n_disagree}/{n_total} = {n_disagree/n_total:.0%}")
    print(f"% Direction consistency: {n_correct}/{n_disagree} = {n_correct/n_disagree:.0%}")
    print(f"% Bootstrap CI: [{bootstrap_result['disagreement_rate_ci']['ci_lower']:.0%}, "
          f"{bootstrap_result['disagreement_rate_ci']['ci_upper']:.0%}]")
    print(f"% Binomial p-value: {bootstrap_result['direction_consistency']['binomial_p_value']:.2e}")

    print("\n\\begin{tabular}{llllcc}")
    print("\\toprule")
    print("\\textbf{Asset} & \\textbf{MAE-best} & \\textbf{TFI-best} & "
          "\\textbf{TFI(MAE)} & \\textbf{TFI(TFI)} & \\textbf{Dir.} \\\\")
    print("\\midrule")
    for d in per_asset_result["disagreements"]:
        stock = d["stock"].replace("_", " ")
        mae_m = MODEL_DISPLAY[d["mae_best"]]
        tfi_m = MODEL_DISPLAY[d["tfi_best"]]
        arrow = "$\\uparrow$" if d["direction_correct"] else "$\\downarrow$"
        print(f"{stock:12s} & {mae_m:10s} & {tfi_m:10s} & "
              f"{d['mae_best_tfi']:.3f} & {d['tfi_best_tfi']:.3f} & {arrow} \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")


def main():
    print("=" * 70)
    print("CRE 6-Model 统一整合分析")
    print("=" * 70)
    t0 = time.time()

    # Step 1: 合并数据
    print("\n[1/6] 合并数据...")
    unified_data = load_and_merge_data()

    # Step 2: Per-asset 分析
    print("\n[2/6] Per-asset 分析...")
    per_asset_result = compute_per_asset_analysis(unified_data)
    tau_values = list(per_asset_result["per_stock_tau"].values())
    print(f"  N stocks: {per_asset_result['n_total']}")
    print(f"  Disagreement: {per_asset_result['n_disagree']}/{per_asset_result['n_total']} "
          f"= {per_asset_result['disagreement_rate']:.0%}")
    print(f"  Direction consistency: {per_asset_result['n_direction_correct']}/"
          f"{per_asset_result['n_disagree']} = {per_asset_result['direction_consistency']:.0%}")
    print(f"  Mean tau: {np.mean(tau_values):.4f}, Median tau: {np.median(tau_values):.4f}")
    print(f"  Tau < 0: {sum(1 for t in tau_values if t < 0)}, "
          f"Tau = 0: {sum(1 for t in tau_values if abs(t) < 0.01)}, "
          f"Tau > 0: {sum(1 for t in tau_values if t > 0)}")

    # Step 3: 聚合排名
    print("\n[3/6] 聚合排名...")
    agg_ranking = compute_aggregate_ranking(unified_data)
    print(f"  Aggregate Kendall tau: {agg_ranking['aggregate_kendall_tau']:.4f} "
          f"(p={agg_ranking['aggregate_tau_pvalue']:.4f})")
    print(f"\n  {'Model':>15} | {'MAE':>8} (rank) | {'TFI':>8} (rank)")
    print(f"  {'-'*15}-+-{'-'*14}-+-{'-'*14}")
    for m in sorted(ALL_MODELS, key=lambda x: agg_ranking["models"][x]["mae_rank"]):
        r = agg_ranking["models"][m]
        print(f"  {MODEL_DISPLAY[m]:>15} | {r['mean_mae']:>8.2f} ({r['mae_rank']})  "
              f"| {r['mean_tfi']:>8.4f} ({r['tfi_rank']})")

    # Step 4: Bootstrap CI
    print("\n[4/6] Bootstrap CI...")
    bootstrap_result = run_bootstrap(per_asset_result)
    dr = bootstrap_result["disagreement_rate_ci"]
    print(f"  Disagreement rate: {dr['point']:.0%} [{dr['ci_lower']:.0%}, {dr['ci_upper']:.0%}]")
    dc = bootstrap_result["direction_consistency"]
    print(f"  Direction: {dc['n_correct']}/{dc['n_total']} = {dc['rate']:.0%} "
          f"(p = {dc['binomial_p_value']:.2e})")
    tc = bootstrap_result["mean_tau_ci"]
    print(f"  Mean tau: {tc['point']:.4f} [{tc['ci_lower']:.4f}, {tc['ci_upper']:.4f}]")

    # Step 5: Selection stability
    print("\n[5/6] Selection stability (leave-one-asset-out)...")
    stability_result = run_selection_stability(unified_data)
    s = stability_result["stability"]
    print(f"  Full sample: MAE-best={stability_result['full_sample']['agg_mae_best']}, "
          f"TFI-best={stability_result['full_sample']['agg_tfi_best']}")
    print(f"  MAE-best stability: {s['mae_best_stability']:.0%}")
    print(f"  TFI-best stability: {s['tfi_best_stability']:.0%}")
    print(f"  Direction consistency all 100%: {s['direction_consistency_all_100']}")

    # Step 6: 生成图表
    print("\n[6/6] 生成论文图表...")
    generate_figures(unified_data, per_asset_result, agg_ranking, bootstrap_result)

    # LaTeX 表格
    print_latex_tables(unified_data, per_asset_result, agg_ranking, bootstrap_result)

    # 保存所有结果
    output_main = {
        "config": {
            "n_stocks": per_asset_result["n_total"],
            "models": ALL_MODELS,
            "model_display": MODEL_DISPLAY,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "aggregate_ranking": agg_ranking,
        "per_asset_analysis": {
            "per_stock_tau": per_asset_result["per_stock_tau"],
            "tau_summary": {
                "mean": float(np.mean(tau_values)),
                "median": float(np.median(tau_values)),
                "n_negative": sum(1 for t in tau_values if t < 0),
                "n_zero": sum(1 for t in tau_values if abs(t) < 0.01),
                "n_positive": sum(1 for t in tau_values if t > 0),
            },
            "disagreement_rate": per_asset_result["disagreement_rate"],
            "n_disagree": per_asset_result["n_disagree"],
            "n_total": per_asset_result["n_total"],
            "direction_consistency": per_asset_result["direction_consistency"],
            "disagreements": per_asset_result["disagreements"],
            "agreements": per_asset_result["agreements"],
        },
        "per_stock_detail": {
            s: unified_data[s] for s in sorted(unified_data.keys())
        },
    }

    with open(RESULTS_DIR / "unified_6model_analysis.json", "w") as f:
        json.dump(output_main, f, indent=2, default=str)

    with open(RESULTS_DIR / "unified_bootstrap_ci.json", "w") as f:
        json.dump(bootstrap_result, f, indent=2)

    with open(RESULTS_DIR / "unified_selection_stability.json", "w") as f:
        json.dump(stability_result, f, indent=2, default=str)

    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print(f"全部完成! 耗时 {elapsed:.1f}s")
    print(f"结果文件:")
    print(f"  {RESULTS_DIR / 'unified_6model_analysis.json'}")
    print(f"  {RESULTS_DIR / 'unified_bootstrap_ci.json'}")
    print(f"  {RESULTS_DIR / 'unified_selection_stability.json'}")
    print(f"图表文件:")
    for fig_name in ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig8"]:
        print(f"  {FIGURES_DIR / f'{fig_name}_*.pdf'}")


if __name__ == "__main__":
    main()
