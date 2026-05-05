#!/usr/bin/env python3
"""
Transition window 半宽 w sweep: 验证 TFI 结论对 w 选择的稳健性。

策略: 用快速模型 (ARIMA/ETS) + 1 个 Chronos 模型跑全部 w 值。
对于每个 w, 重新生成 transition/stable 分区并计算 TFI。

运行: python experiments/robustness/run_w_sweep.py
"""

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
from cre.standard_eval import compute_standard_global_mae
from cre.metrics import compute_tfi

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SP500_STOCKS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "JPM", "V", "XOM", "PG", "MA", "HD", "CVX",
    "MRK", "LLY", "ABBV", "PEP",
]


def load_model(model_name, device="cpu"):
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
    elif model_name == "moirai-small":
        from models.moirai_wrapper import MoiraiForecaster
        return MoiraiForecaster(
            model_id="Salesforce/moirai-1.0-R-small",
            device=device, context_length=128, num_samples=10,
        )
    elif model_name == "arima":
        from models.arima_wrapper import ARIMAForecaster
        return ARIMAForecaster()
    elif model_name == "ets":
        from models.ets_wrapper import ETSForecaster
        return ETSForecaster()
    else:
        raise ValueError(f"Unknown model: {model_name}")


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


def run_w_sweep(
    w_values: list[int] = None,
    model_names: list[str] = None,
    n_stocks: int = 10,
    context_length: int = 128,
    horizon: int = 5,
    device: str = "cpu",
):
    """
    对不同 transition window 半宽 w 做 TFI sensitivity 分析。
    """
    if w_values is None:
        w_values = [5, 10, 20]
    if model_names is None:
        model_names = ["chronos-t5-tiny", "arima", "ets"]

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

    # 准备所有序列
    all_series = {"SP500_Index": index_prices}
    for ticker in SP500_STOCKS[:n_stocks]:
        if ticker in prices_df.columns:
            s = prices_df[ticker].values.astype(float)
            filled = pd.Series(s[:common_len]).ffill().bfill().values
            if (~np.isnan(s[:common_len])).sum() > common_len * 0.8:
                all_series[ticker] = filled
    print(f"序列数: {len(all_series)}")

    # VIX regime 检测 (变点位置不随 w 变化)
    changepoints = detect_regimes_vix_anchor(vix_values, threshold=25, min_regime_length=30)
    print(f"变点: {changepoints} ({len(changepoints)} transitions)")

    results_by_w = {}

    for w in w_values:
        print(f"\n{'='*60}")
        print(f"Transition window 半宽 w = {w}")
        print("=" * 60)

        # 用不同的 w 重新生成 regime result
        regime_result = build_regime_result(common_len, changepoints, window_half_width=w)

        w_results = {}

        for model_name in model_names:
            print(f"\n  模型: {model_name}")
            t0 = time.time()
            model = load_model(model_name, device)

            per_stock_tfi = []
            per_stock_std_mae = []

            for s_name, s_prices in all_series.items():
                windows = generate_all_windows(
                    regime_result, len(s_prices),
                    context_length=context_length, horizon=horizon, stride=horizon,
                )

                same_errors = evaluate_on_windows(model, s_prices, windows["cr_same"], horizon)
                trans_errors = evaluate_on_windows(model, s_prices, windows["cr_transition"], horizon)

                if same_errors and trans_errors:
                    tfi = compute_tfi(np.array(trans_errors), np.array(same_errors))
                    per_stock_tfi.append(tfi)

                std_result = compute_standard_global_mae(
                    model, s_prices, context_length=context_length,
                    horizon=horizon, test_ratio=0.2, stride=horizon,
                )
                if not np.isnan(std_result["global_mae"]):
                    per_stock_std_mae.append(std_result["global_mae"])

            if hasattr(model, "release"):
                model.release()

            w_results[model_name] = {
                "mean_tfi": float(np.mean(per_stock_tfi)) if per_stock_tfi else float("nan"),
                "std_tfi": float(np.std(per_stock_tfi)) if per_stock_tfi else float("nan"),
                "mean_std_mae": float(np.mean(per_stock_std_mae)) if per_stock_std_mae else float("nan"),
                "n_stocks": len(per_stock_tfi),
                "time_s": time.time() - t0,
            }

            print(f"    Mean TFI: {w_results[model_name]['mean_tfi']:.4f} "
                  f"+/- {w_results[model_name]['std_tfi']:.4f}")
            print(f"    Time: {w_results[model_name]['time_s']:.1f}s")

        # Kendall tau for this w
        valid_models = [m for m in model_names if not np.isnan(w_results[m]["mean_std_mae"])]
        if len(valid_models) >= 2:
            mae_vals = [w_results[m]["mean_std_mae"] for m in valid_models]
            tfi_vals = [w_results[m]["mean_tfi"] for m in valid_models]
            mae_order = np.argsort(np.argsort(mae_vals))
            tfi_order = np.argsort(np.argsort(tfi_vals))
            tau, p = kendalltau(mae_order, tfi_order)

            mae_best = valid_models[np.argmin(mae_vals)]
            tfi_best = valid_models[np.argmin(tfi_vals)]

            w_results["ranking"] = {
                "kendall_tau": float(tau),
                "p_value": float(p),
                "mae_best": mae_best,
                "tfi_best": tfi_best,
                "disagree": mae_best != tfi_best,
            }

            print(f"\n  Kendall tau: {tau:.4f}")
            print(f"  MAE-best: {mae_best}, TFI-best: {tfi_best}")
            print(f"  Disagree: {mae_best != tfi_best}")

        results_by_w[str(w)] = w_results

    # 汇总
    print(f"\n{'='*60}")
    print("W Sweep 汇总")
    print("=" * 60)
    print(f"{'w':>4} | {'Kendall tau':>12} | {'MAE-best':>15} | {'TFI-best':>15} | {'Disagree':>10}")
    print("-" * 70)
    for w in w_values:
        r = results_by_w[str(w)]
        if "ranking" in r:
            rk = r["ranking"]
            print(f"{w:>4} | {rk['kendall_tau']:>12.4f} | {rk['mae_best']:>15} | {rk['tfi_best']:>15} | {rk['disagree']:>10}")

    output = {
        "config": {
            "w_values": w_values,
            "models": model_names,
            "n_stocks": len(all_series),
            "vix_threshold": 25,
            "changepoints": changepoints,
            "context_length": context_length,
            "horizon": horizon,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "results_by_w": results_by_w,
    }

    output_path = RESULTS_DIR / "w_sweep.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果保存到 {output_path}")


if __name__ == "__main__":
    run_w_sweep(
        w_values=[5, 10, 20],
        model_names=["chronos-t5-tiny", "chronos-t5-base", "moirai-small", "arima", "ets"],
        n_stocks=20,
        context_length=128,
        horizon=5,
        device="cpu",
    )
