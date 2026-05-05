#!/usr/bin/env python3
"""
Per-Stock 异质性分析。

基于已完成的多股票实验数据, 回答审稿人的 4 个关键问题:
  1. 每只股票各自的 ranking disagreement 分布
  2. 每只股票的 MAE-best vs TFI-best 一致率
  3. 每只股票的 deployment regret 分布
  4. 哪些股票特征与 disagreement 相关

运行: python experiments/layer1_static/analyze_per_stock.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cre.regime_detection import detect_regimes_vix_anchor, build_regime_result
from cre.splits import generate_all_windows
from cre.standard_eval import compute_standard_global_mae
from cre.metrics import compute_tfi

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"

PLOT_STYLE = {
    "figure.figsize": (14, 6), "axes.titlesize": 14, "axes.labelsize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "font.family": "sans-serif",
}
plt.rcParams.update(PLOT_STYLE)

SP500_STOCKS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "JPM", "V", "XOM", "PG", "MA", "HD", "CVX",
    "MRK", "LLY", "ABBV", "PEP", "KO", "COST", "WMT", "MCD",
    "CSCO", "TMO", "ACN", "ABT", "CRM", "LIN", "DHR", "ADBE",
    "CMCSA", "NKE", "TXN", "NEE", "PM", "BMY", "ORCL", "UNP",
    "RTX", "HON", "QCOM", "LOW", "UPS", "AMGN", "INTC", "BA",
    "NVDA", "AVGO",
]


def load_model(model_name, horizon, device="cpu"):
    """加载模型。"""
    if model_name.startswith("chronos"):
        from models.chronos_wrapper import ChronosForecaster
        model_map = {
            "chronos-t5-tiny": "amazon/chronos-t5-tiny",
            "chronos-t5-base": "amazon/chronos-t5-base",
        }
        return ChronosForecaster(
            model_id=model_map.get(model_name, f"amazon/{model_name}"),
            device=device, num_samples=10,
        )
    elif model_name == "arima":
        from models.arima_wrapper import ARIMAForecaster
        return ARIMAForecaster()
    elif model_name == "ets":
        from models.ets_wrapper import ETSForecaster
        return ETSForecaster()
    else:
        raise ValueError(f"Unknown: {model_name}")


def evaluate_on_windows(model, series, windows, horizon):
    """推理并返回 MAE 列表。"""
    errors = []
    for w in windows:
        ctx = series[w.context_start:w.context_end]
        tgt = series[w.target_start:w.target_end]
        if len(ctx) < 10 or len(tgt) < horizon:
            continue
        try:
            pred = model.predict(ctx, horizon)[:len(tgt)]
            errors.append(float(np.mean(np.abs(pred - tgt[:len(pred)]))))
        except Exception:
            continue
    return errors


def run_per_stock_analysis(
    model_names: list[str],
    n_stocks: int = 20,
    context_length: int = 128,
    horizon: int = 5,
    device: str = "cpu",
):
    """收集每只股票每个模型的 std_mae 和 tfi, 做异质性分析。"""

    # 下载数据
    print("下载数据...")
    tickers = ["^GSPC", "^VIX"] + SP500_STOCKS[:n_stocks]
    raw = yf.download(tickers, start="2015-01-01", end="2025-12-31", progress=False)
    prices_df = raw["Close"].dropna(axis=0, how="all")

    index_prices = prices_df["^GSPC"].dropna().values.astype(float)
    vix_values = prices_df["^VIX"].dropna().values.astype(float)
    common_len = min(len(index_prices), len(vix_values))
    index_prices = index_prices[:common_len]
    vix_values = vix_values[:common_len]

    # Regime detection
    changepoints = detect_regimes_vix_anchor(vix_values, threshold=25, min_regime_length=30)
    regime_result = build_regime_result(common_len, changepoints, window_half_width=10)
    print(f"Regimes: {regime_result.n_regimes}, Transitions: {len(changepoints)}")

    # 准备所有序列
    all_series = {"SP500_Index": index_prices}
    stock_tickers_valid = []
    for ticker in SP500_STOCKS[:n_stocks]:
        if ticker in prices_df.columns:
            s = prices_df[ticker].values.astype(float)
            filled = pd.Series(s[:common_len]).ffill().bfill().values
            valid_ratio = (~np.isnan(s[:common_len])).sum() / common_len
            if valid_ratio > 0.8:
                all_series[ticker] = filled
                stock_tickers_valid.append(ticker)
    print(f"可用序列: {len(all_series)}")

    # 逐模型逐股票收集 std_mae 和 tfi
    # per_stock_data[stock_name][model_name] = {"std_mae": ..., "tfi": ...}
    per_stock_data = {s: {} for s in all_series}

    for model_name in model_names:
        print(f"\n模型: {model_name}")
        t0 = time.time()
        model = load_model(model_name, horizon, device)

        for s_idx, (s_name, s_prices) in enumerate(all_series.items()):
            windows = generate_all_windows(
                regime_result, len(s_prices),
                context_length=context_length, horizon=horizon, stride=horizon,
            )

            # TFI
            same_errors = evaluate_on_windows(model, s_prices, windows["cr_same"], horizon)
            trans_errors = evaluate_on_windows(model, s_prices, windows["cr_transition"], horizon)
            tfi = compute_tfi(np.array(trans_errors), np.array(same_errors)) if same_errors and trans_errors else float("nan")

            # Standard global MAE
            std_result = compute_standard_global_mae(
                model, s_prices, context_length=context_length,
                horizon=horizon, test_ratio=0.2, stride=horizon,
            )

            per_stock_data[s_name][model_name] = {
                "std_mae": std_result["global_mae"],
                "tfi": tfi,
            }

            if (s_idx + 1) % 5 == 0:
                print(f"  {s_idx + 1}/{len(all_series)} stocks done")

        if hasattr(model, "release"):
            model.release()
        print(f"  完成, 耗时 {time.time() - t0:.0f}s")

    # ===== 分析 1: 每只股票的 Kendall tau =====
    print("\n" + "=" * 60)
    print("分析 1: Per-stock Kendall tau 分布")
    per_stock_tau = {}
    for s_name in all_series:
        maes = {m: per_stock_data[s_name][m]["std_mae"] for m in model_names}
        tfis = {m: per_stock_data[s_name][m]["tfi"] for m in model_names}
        if any(np.isnan(v) for v in maes.values()) or any(np.isnan(v) for v in tfis.values()):
            continue
        mae_vals = [maes[m] for m in model_names]
        tfi_vals = [tfis[m] for m in model_names]
        tau, _ = kendalltau(
            np.argsort(np.argsort(mae_vals)),
            np.argsort(np.argsort(tfi_vals))
        )
        per_stock_tau[s_name] = tau

    tau_values = list(per_stock_tau.values())
    print(f"  N stocks with valid tau: {len(tau_values)}")
    print(f"  Mean tau: {np.mean(tau_values):.4f}")
    print(f"  Median tau: {np.median(tau_values):.4f}")
    print(f"  Tau < 0 (disagreement): {sum(1 for t in tau_values if t < 0)} ({sum(1 for t in tau_values if t < 0)/len(tau_values):.0%})")
    print(f"  Tau = 0: {sum(1 for t in tau_values if t == 0)} ({sum(1 for t in tau_values if t == 0)/len(tau_values):.0%})")
    print(f"  Tau > 0 (agreement): {sum(1 for t in tau_values if t > 0)} ({sum(1 for t in tau_values if t > 0)/len(tau_values):.0%})")

    # ===== 分析 2: MAE-best vs TFI-best 一致率 =====
    print("\n" + "=" * 60)
    print("分析 2: Per-stock MAE-best vs TFI-best 一致率")
    n_consistent = 0
    n_total = 0
    disagreement_stocks = []
    for s_name in all_series:
        maes = {m: per_stock_data[s_name][m]["std_mae"] for m in model_names}
        tfis = {m: per_stock_data[s_name][m]["tfi"] for m in model_names}
        if any(np.isnan(v) for v in maes.values()) or any(np.isnan(v) for v in tfis.values()):
            continue
        mae_best = min(maes, key=maes.get)
        tfi_best = min(tfis, key=tfis.get)
        n_total += 1
        if mae_best == tfi_best:
            n_consistent += 1
        else:
            disagreement_stocks.append((s_name, mae_best, tfi_best))

    print(f"  一致: {n_consistent}/{n_total} ({n_consistent/n_total:.0%})")
    print(f"  不一致: {len(disagreement_stocks)}/{n_total} ({len(disagreement_stocks)/n_total:.0%})")
    for s, mb, tb in disagreement_stocks:
        print(f"    {s}: MAE-best={mb}, TFI-best={tb}")

    # ===== 分析 3: Per-stock deployment regret 方向 =====
    print("\n" + "=" * 60)
    print("分析 3: Per-stock 如果 MAE-best != TFI-best, 方向如何?")
    for s_name, mae_best_m, tfi_best_m in disagreement_stocks:
        mae_best_trans = per_stock_data[s_name][mae_best_m]["tfi"]
        tfi_best_trans = per_stock_data[s_name][tfi_best_m]["tfi"]
        # 方向: MAE-best 的 TFI 比 TFI-best 高吗?
        direction = "MAE-best更脆弱" if mae_best_trans > tfi_best_trans else "TFI-best更脆弱"
        print(f"    {s_name}: MAE-best({mae_best_m}) TFI={mae_best_trans:.3f}, "
              f"TFI-best({tfi_best_m}) TFI={tfi_best_trans:.3f} -> {direction}")

    # ===== 分析 4: 股票波动率 vs disagreement =====
    print("\n" + "=" * 60)
    print("分析 4: 股票波动率 vs ranking disagreement")
    stock_vol = {}
    for s_name, s_prices in all_series.items():
        returns = np.diff(np.log(s_prices))
        stock_vol[s_name] = float(np.std(returns))

    vol_and_tau = [(stock_vol[s], per_stock_tau[s]) for s in per_stock_tau if s in stock_vol]
    if len(vol_and_tau) > 5:
        vols, taus = zip(*vol_and_tau)
        corr, p = spearmanr(vols, taus)
        print(f"  Spearman(volatility, tau): {corr:.4f} (p={p:.4f})")

    # ===== 生成图表 =====

    # 图: Per-stock Kendall tau 分布
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(tau_values, bins=[-1.1, -0.8, -0.5, -0.2, 0.2, 0.5, 0.8, 1.1],
            color="#4C72B0", alpha=0.8, edgecolor="white")
    ax.axvline(x=0, color="red", linestyle="--", linewidth=1.5, label="No correlation")
    ax.axvline(x=np.mean(tau_values), color="green", linestyle="-.",
               linewidth=1.5, label=f"Mean = {np.mean(tau_values):.3f}")
    ax.set_xlabel("Kendall Tau (Standard MAE Rank vs TFI Rank)")
    ax.set_ylabel("Number of Stocks")
    ax.set_title("Per-Stock Ranking Disagreement Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_per_stock_tau_distribution.pdf", dpi=300, bbox_inches="tight")
    print(f"\n图 5 已保存")

    # 图: Volatility vs Tau 散点
    if len(vol_and_tau) > 5:
        fig, ax = plt.subplots(figsize=(8, 6))
        vols_arr = np.array(vols)
        taus_arr = np.array(taus)
        ax.scatter(vols_arr * 100, taus_arr, s=60, alpha=0.7, color="#4C72B0")
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_xlabel("Annualized Volatility Proxy (daily std, %)")
        ax.set_ylabel("Kendall Tau (MAE Rank vs TFI Rank)")
        ax.set_title("Stock Volatility vs Ranking Disagreement")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "fig6_volatility_vs_tau.pdf", dpi=300, bbox_inches="tight")
        print("图 6 已保存")

    # ===== 保存详细结果 =====
    output = {
        "config": {
            "n_stocks": len(all_series),
            "models": model_names,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "per_stock_tau": per_stock_tau,
        "tau_summary": {
            "mean": float(np.mean(tau_values)),
            "median": float(np.median(tau_values)),
            "n_negative": int(sum(1 for t in tau_values if t < 0)),
            "n_zero": int(sum(1 for t in tau_values if t == 0)),
            "n_positive": int(sum(1 for t in tau_values if t > 0)),
            "n_total": len(tau_values),
        },
        "model_selection_consistency": {
            "n_consistent": n_consistent,
            "n_inconsistent": len(disagreement_stocks),
            "n_total": n_total,
            "consistency_rate": n_consistent / n_total if n_total > 0 else 0,
            "disagreement_stocks": [
                {"stock": s, "mae_best": m, "tfi_best": t}
                for s, m, t in disagreement_stocks
            ],
        },
        "per_stock_detail": {
            s: {m: per_stock_data[s][m] for m in model_names}
            for s in all_series
        },
    }

    output_path = RESULTS_DIR / "per_stock_analysis.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n详细结果保存到 {output_path}")


if __name__ == "__main__":
    run_per_stock_analysis(
        model_names=["chronos-t5-tiny", "arima", "ets"],
        n_stocks=20,
        context_length=128,
        horizon=5,
        device="cpu",
    )
