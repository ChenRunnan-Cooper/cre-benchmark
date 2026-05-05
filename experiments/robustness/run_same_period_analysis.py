#!/usr/bin/env python3
"""
Same-Period 对照分析: 回应审稿人两个核心担忧。

担忧 1: standard MAE (last 20% holdout) 和 TFI 不在同一评估时段上,
        disagreement 可能只是时段差异而非指标差异。
担忧 2: TFI = transition_mae / stable_mae 是 ratio metric,
        TFI-best 可能只是 stable_mae 最差的模型 (分母效应)。

本脚本对每只股票每个模型, 在 CRE 的 SAME evaluation windows 上同时计算:
  - stable_mae (cr_same windows 的绝对 MAE)
  - transition_mae (cr_transition windows 的绝对 MAE)
  - same_period_mae (stable + transition 加权平均)
  - tfi (transition_mae / stable_mae)
  - excess_mae (transition_mae - stable_mae, 差值型指标)
  - standard_global_mae (传统 last 20% holdout, 作为对照)

然后检验: same_period_mae vs tfi 的排名是否仍然 disagree,
以及 tfi-best 是否在 absolute transition_mae 上也表现好。

运行: python experiments/robustness/run_same_period_analysis.py [--quick]

带 checkpoint: 每完成一个模型的全部资产即保存, 支持断点续跑。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import kendalltau

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cre.regime_detection import detect_regimes_vix_anchor, build_regime_result
from cre.splits import generate_all_windows
from cre.metrics import compute_tfi
from cre.standard_eval import compute_standard_global_mae

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = RESULTS_DIR / "same_period_checkpoint.json"
OUTPUT_PATH = RESULTS_DIR / "same_period_analysis.json"

SP500_STOCKS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "JPM", "V", "XOM", "PG", "MA", "HD", "CVX",
    "MRK", "LLY", "ABBV", "PEP",
]


def load_model(model_name, horizon, device="cpu"):
    """加载单个模型。"""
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
    elif model_name == "moirai-small":
        from models.moirai_wrapper import MoiraiForecaster
        return MoiraiForecaster(model_id="Salesforce/moirai-1.0-R-small")
    elif model_name == "PatchTST":
        from models.patchtst_wrapper import PatchTSTForecaster
        return PatchTSTForecaster(context_length=128, horizon=horizon)
    elif model_name == "timesfm":
        from models.timesfm_wrapper import TimesFMForecaster
        return TimesFMForecaster(device=device)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def evaluate_on_windows(model, series, windows, horizon):
    """在窗口列表上运行推理, 返回 MAE 列表。"""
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


def load_checkpoint():
    """加载断点, 返回 per_stock_data dict。"""
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH) as f:
            return json.load(f)
    return {}


def save_checkpoint(per_stock_data):
    """保存断点。"""
    with open(CHECKPOINT_PATH, "w") as f:
        json.dump(per_stock_data, f, indent=2)


def run_same_period_analysis(
    model_names: list[str],
    n_stocks: int = 20,
    context_length: int = 128,
    horizon: int = 5,
    device: str = "cpu",
):
    """
    收集每只股票每个模型的全部绝对指标。
    """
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
    for ticker in SP500_STOCKS[:n_stocks]:
        if ticker in prices_df.columns:
            s = prices_df[ticker].values.astype(float)
            filled = pd.Series(s[:common_len]).ffill().bfill().values
            valid_ratio = (~np.isnan(s[:common_len])).sum() / common_len
            if valid_ratio > 0.8:
                all_series[ticker] = filled
    print(f"可用序列: {len(all_series)}")

    # 加载断点
    per_stock_data = load_checkpoint()

    # PatchTST 需要先训练
    patchtst_model = None
    if "PatchTST" in model_names:
        from models.patchtst_wrapper import PatchTSTForecaster
        patchtst_model = PatchTSTForecaster(context_length=context_length, horizon=horizon)
        train_end = int(len(index_prices) * 0.6)
        train_data = index_prices[:train_end]
        print("训练 PatchTST...")
        patchtst_model.train_model(train_data)
        print("PatchTST 训练完成")

    # 逐模型逐股票收集
    for model_name in model_names:
        # 检查该模型是否已完成所有资产
        completed_stocks = set()
        for s_name in all_series:
            if s_name in per_stock_data and model_name in per_stock_data[s_name]:
                completed_stocks.add(s_name)

        remaining = [s for s in all_series if s not in completed_stocks]
        if not remaining:
            print(f"\n模型 {model_name}: 已全部完成 (from checkpoint)")
            continue

        print(f"\n{'='*60}")
        print(f"模型: {model_name} ({len(remaining)} stocks remaining)")
        t0 = time.time()

        if model_name == "PatchTST" and patchtst_model is not None:
            model = patchtst_model
        else:
            model = load_model(model_name, horizon, device)

        for s_idx, s_name in enumerate(remaining):
            s_prices = all_series[s_name]
            windows = generate_all_windows(
                regime_result, len(s_prices),
                context_length=context_length, horizon=horizon, stride=horizon,
            )

            # stable 和 transition 窗口上的误差
            same_errors = evaluate_on_windows(model, s_prices, windows["cr_same"], horizon)
            trans_errors = evaluate_on_windows(model, s_prices, windows["cr_transition"], horizon)

            # 绝对指标
            stable_mae = float(np.mean(same_errors)) if same_errors else float("nan")
            transition_mae = float(np.mean(trans_errors)) if trans_errors else float("nan")
            n_stable = len(same_errors)
            n_transition = len(trans_errors)

            # 加权 same-period MAE
            if same_errors and trans_errors:
                same_period_mae = (stable_mae * n_stable + transition_mae * n_transition) / (n_stable + n_transition)
                tfi = compute_tfi(np.array(trans_errors), np.array(same_errors))
                excess_mae = transition_mae - stable_mae
            else:
                same_period_mae = float("nan")
                tfi = float("nan")
                excess_mae = float("nan")

            # 传统 holdout MAE (作为对照)
            std_result = compute_standard_global_mae(
                model, s_prices, context_length=context_length,
                horizon=horizon, test_ratio=0.2, stride=horizon,
            )

            if s_name not in per_stock_data:
                per_stock_data[s_name] = {}

            per_stock_data[s_name][model_name] = {
                "stable_mae": stable_mae,
                "transition_mae": transition_mae,
                "same_period_mae": same_period_mae,
                "tfi": tfi,
                "excess_mae": excess_mae,
                "std_mae": std_result["global_mae"],
                "n_stable_windows": n_stable,
                "n_transition_windows": n_transition,
            }

            if (s_idx + 1) % 5 == 0:
                print(f"  {s_idx + 1}/{len(remaining)} stocks done")

        if hasattr(model, "release") and model_name != "PatchTST":
            model.release()

        elapsed = time.time() - t0
        print(f"  完成, 耗时 {elapsed:.0f}s")

        # 每个模型完成后保存 checkpoint
        save_checkpoint(per_stock_data)
        print(f"  Checkpoint saved")

    # ===== 分析 =====
    print("\n" + "="*60)
    print("开始分析...")

    stock_names = [s for s in all_series if all(
        m in per_stock_data.get(s, {}) for m in model_names
    )]
    print(f"有效资产: {len(stock_names)}")

    # 对每只股票, 检查各指标的排名和 disagreement
    analysis_results = []
    for s_name in stock_names:
        metrics_per_model = {}
        for m in model_names:
            d = per_stock_data[s_name][m]
            if any(np.isnan(d.get(k, float("nan"))) for k in ["stable_mae", "transition_mae", "tfi", "std_mae"]):
                break
            metrics_per_model[m] = d
        else:
            # 所有模型都有有效数据
            # 各指标 best
            std_best = min(metrics_per_model, key=lambda m: metrics_per_model[m]["std_mae"])
            sp_best = min(metrics_per_model, key=lambda m: metrics_per_model[m]["same_period_mae"])
            trans_best = min(metrics_per_model, key=lambda m: metrics_per_model[m]["transition_mae"])
            tfi_best = min(metrics_per_model, key=lambda m: metrics_per_model[m]["tfi"])
            excess_best = min(metrics_per_model, key=lambda m: metrics_per_model[m]["excess_mae"])

            # TFI-best 的 stable MAE 排名 (检查分母效应)
            stable_vals = {m: metrics_per_model[m]["stable_mae"] for m in model_names}
            stable_rank_of_tfi_best = sorted(stable_vals, key=stable_vals.get).index(tfi_best) + 1

            # TFI-best 的 transition MAE 排名
            trans_vals = {m: metrics_per_model[m]["transition_mae"] for m in model_names}
            trans_rank_of_tfi_best = sorted(trans_vals, key=trans_vals.get).index(tfi_best) + 1

            # direction: 当 std/sp MAE best != tfi best, MAE-best 是否更 fragile
            std_disagree = std_best != tfi_best
            sp_disagree = sp_best != tfi_best
            trans_disagree = trans_best != tfi_best

            std_direction = None
            if std_disagree:
                std_direction = metrics_per_model[std_best]["tfi"] > metrics_per_model[tfi_best]["tfi"]

            sp_direction = None
            if sp_disagree:
                sp_direction = metrics_per_model[sp_best]["tfi"] > metrics_per_model[tfi_best]["tfi"]

            # 绝对 transition MAE 方向: std_best 的 transition MAE 是否比 trans_best 差
            abs_direction = None
            if std_best != trans_best:
                abs_direction = metrics_per_model[std_best]["transition_mae"] > metrics_per_model[trans_best]["transition_mae"]

            result = {
                "stock": s_name,
                "std_best": std_best,
                "same_period_best": sp_best,
                "transition_best": trans_best,
                "tfi_best": tfi_best,
                "excess_best": excess_best,
                "std_vs_tfi_disagree": std_disagree,
                "std_vs_tfi_direction": std_direction,
                "sp_vs_tfi_disagree": sp_disagree,
                "sp_vs_tfi_direction": sp_direction,
                "std_vs_trans_disagree": std_best != trans_best,
                "std_vs_trans_direction": abs_direction,
                "tfi_best_stable_rank": stable_rank_of_tfi_best,
                "tfi_best_trans_rank": trans_rank_of_tfi_best,
                "n_models": len(model_names),
                "tfi_best_tfi": metrics_per_model[tfi_best]["tfi"],
                "std_best_tfi": metrics_per_model[std_best]["tfi"],
                "tfi_best_trans_mae": metrics_per_model[tfi_best]["transition_mae"],
                "std_best_trans_mae": metrics_per_model[std_best]["transition_mae"],
            }
            analysis_results.append(result)

    # 汇总
    n = len(analysis_results)
    print(f"\n{'='*60}")
    print(f"汇总 ({n} 资产, {len(model_names)} 模型)")
    print(f"{'='*60}")

    # 1. Standard MAE vs TFI disagreement (原始分析)
    std_disagree_count = sum(1 for r in analysis_results if r["std_vs_tfi_disagree"])
    std_direction_count = sum(1 for r in analysis_results if r["std_vs_tfi_direction"] is True)
    std_direction_total = sum(1 for r in analysis_results if r["std_vs_tfi_direction"] is not None)
    print(f"\n[A] Standard MAE (last 20%) vs TFI:")
    print(f"  Disagree: {std_disagree_count}/{n} ({std_disagree_count/n:.0%})")
    print(f"  Direction (MAE-best more fragile): {std_direction_count}/{std_direction_total}")

    # 2. Same-period MAE vs TFI disagreement (消除时段差异)
    sp_disagree_count = sum(1 for r in analysis_results if r["sp_vs_tfi_disagree"])
    sp_direction_count = sum(1 for r in analysis_results if r["sp_vs_tfi_direction"] is True)
    sp_direction_total = sum(1 for r in analysis_results if r["sp_vs_tfi_direction"] is not None)
    print(f"\n[B] Same-Period MAE (CRE windows) vs TFI:")
    print(f"  Disagree: {sp_disagree_count}/{n} ({sp_disagree_count/n:.0%})")
    print(f"  Direction (SP-best more fragile): {sp_direction_count}/{sp_direction_total}")

    # 3. Standard MAE vs Absolute Transition MAE
    abs_disagree_count = sum(1 for r in analysis_results if r["std_vs_trans_disagree"])
    abs_direction_count = sum(1 for r in analysis_results if r["std_vs_trans_direction"] is True)
    abs_direction_total = sum(1 for r in analysis_results if r["std_vs_trans_direction"] is not None)
    print(f"\n[C] Standard MAE vs Absolute Transition MAE:")
    print(f"  Disagree: {abs_disagree_count}/{n} ({abs_disagree_count/n:.0%})")
    print(f"  Direction (Std-best worse at transitions): {abs_direction_count}/{abs_direction_total}")

    # 4. TFI 分母效应检查
    tfi_best_stable_ranks = [r["tfi_best_stable_rank"] for r in analysis_results]
    tfi_best_trans_ranks = [r["tfi_best_trans_rank"] for r in analysis_results]
    n_models = len(model_names)
    high_stable_rank = sum(1 for r in tfi_best_stable_ranks if r > n_models * 0.6)
    low_trans_rank = sum(1 for r in tfi_best_trans_ranks if r <= n_models * 0.4)
    print(f"\n[D] TFI 分母效应检查:")
    print(f"  TFI-best 的 stable MAE 排名 > 60th percentile: {high_stable_rank}/{n}")
    print(f"  TFI-best 的 transition MAE 排名 <= 40th percentile: {low_trans_rank}/{n}")
    print(f"  Mean stable rank of TFI-best: {np.mean(tfi_best_stable_ranks):.1f} / {n_models}")
    print(f"  Mean transition rank of TFI-best: {np.mean(tfi_best_trans_ranks):.1f} / {n_models}")

    # 保存完整结果
    output = {
        "config": {
            "n_stocks": n,
            "models": model_names,
            "context_length": context_length,
            "horizon": horizon,
            "regime": "VIX > 25, min_regime=30",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "summary": {
            "std_vs_tfi": {
                "disagree_count": std_disagree_count,
                "disagree_rate": std_disagree_count / n,
                "direction_count": std_direction_count,
                "direction_total": std_direction_total,
            },
            "same_period_vs_tfi": {
                "disagree_count": sp_disagree_count,
                "disagree_rate": sp_disagree_count / n,
                "direction_count": sp_direction_count,
                "direction_total": sp_direction_total,
            },
            "std_vs_abs_transition": {
                "disagree_count": abs_disagree_count,
                "disagree_rate": abs_disagree_count / n,
                "direction_count": abs_direction_count,
                "direction_total": abs_direction_total,
            },
            "denominator_effect": {
                "mean_stable_rank_of_tfi_best": float(np.mean(tfi_best_stable_ranks)),
                "mean_trans_rank_of_tfi_best": float(np.mean(tfi_best_trans_ranks)),
                "high_stable_rank_count": high_stable_rank,
                "low_trans_rank_count": low_trans_rank,
            },
        },
        "per_asset": analysis_results,
        "per_stock_detail": per_stock_data,
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果保存到 {OUTPUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="快速模式: 4 模型, 10 只股票")
    args = parser.parse_args()

    if args.quick:
        models = ["chronos-t5-tiny", "chronos-t5-base", "arima", "ets"]
        n = 10
    else:
        models = [
            "chronos-t5-tiny", "chronos-t5-base",
            "moirai-small", "PatchTST",
            "arima", "ets", "timesfm",
        ]
        n = 20

    run_same_period_analysis(
        model_names=models, n_stocks=n,
        context_length=128, horizon=5, device="cpu",
    )
