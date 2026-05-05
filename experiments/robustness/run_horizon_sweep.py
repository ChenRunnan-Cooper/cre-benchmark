#!/usr/bin/env python3
"""
Horizon Sweep: 验证 TFI 结论对预测步长的稳健性。

金融领域: H = {1, 5, 20} (1天 / 1周 / 1月)
能源领域: H = {1, 7, 30} (1天 / 1周 / 1月)

使用所有已有模型 (不含 TimesFM)。
PatchTST 需要对每个 horizon 单独训练。

运行: python -u experiments/robustness/run_horizon_sweep.py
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

from cre.regime_detection import (
    detect_regimes_vix_anchor,
    detect_regimes_event_anchor,
    build_regime_result,
)
from cre.splits import generate_all_windows
from cre.standard_eval import compute_standard_global_mae
from cre.metrics import compute_tfi

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SP500_STOCKS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "JPM",
]

ENERGY_EVENTS = [
    "2020-03-15", "2021-10-01", "2022-02-24",
    "2022-09-26", "2023-06-01",
]
ENERGY_TICKERS = ["NG=F", "CL=F", "BZ=F"]


def load_model(name, horizon, context_length=128, device="cpu"):
    """按名称加载模型。PatchTST 需要在外部训练后传入。"""
    if name.startswith("chronos"):
        from models.chronos_wrapper import ChronosForecaster
        model_map = {
            "chronos-t5-tiny": "amazon/chronos-t5-tiny",
            "chronos-t5-base": "amazon/chronos-t5-base",
        }
        return ChronosForecaster(
            model_id=model_map.get(name, f"amazon/{name}"),
            device=device, num_samples=10,
        )
    elif name == "moirai-small":
        from models.moirai_wrapper import MoiraiForecaster
        return MoiraiForecaster(
            model_id="Salesforce/moirai-1.0-R-small",
            device=device, context_length=context_length, num_samples=20,
        )
    elif name == "arima":
        from models.arima_wrapper import ARIMAForecaster
        return ARIMAForecaster()
    elif name == "ets":
        from models.ets_wrapper import ETSForecaster
        return ETSForecaster()
    else:
        raise ValueError(f"Unknown: {name}")


def eval_windows(model, series, windows, horizon):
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


def run_finance_horizon_sweep(
    horizons: list[int],
    model_names: list[str],
    n_stocks: int = 10,
    context_length: int = 128,
    device: str = "cpu",
):
    """金融领域 horizon sweep。"""
    print("=" * 60)
    print("金融领域 Horizon Sweep")
    print("=" * 60)

    # 下载数据
    print("\n下载数据...")
    tickers = ["^GSPC", "^VIX"] + SP500_STOCKS[:n_stocks]
    raw = yf.download(tickers, start="2015-01-01", end="2025-12-31", progress=False)
    prices_df = raw["Close"].dropna(axis=0, how="all")

    index_prices = prices_df["^GSPC"].dropna().values.astype(float)
    vix_values = prices_df["^VIX"].dropna().values.astype(float)
    common_len = min(len(index_prices), len(vix_values))
    index_prices = index_prices[:common_len]
    vix_values = vix_values[:common_len]

    all_series = {"SP500_Index": index_prices}
    for ticker in SP500_STOCKS[:n_stocks]:
        if ticker in prices_df.columns:
            s = prices_df[ticker].values.astype(float)
            filled = pd.Series(s[:common_len]).ffill().bfill().values
            if (~np.isnan(s[:common_len])).sum() > common_len * 0.8:
                all_series[ticker] = filled
    print(f"序列数: {len(all_series)}")

    # Regime detection
    changepoints = detect_regimes_vix_anchor(vix_values, threshold=25, min_regime_length=30)
    print(f"变点: {changepoints}")

    results_by_h = {}

    for h in horizons:
        print(f"\n{'='*60}")
        print(f"Horizon = {h}")
        print("=" * 60)

        regime_result = build_regime_result(common_len, changepoints, window_half_width=10)
        h_results = {}

        for model_name in model_names:
            print(f"\n  模型: {model_name}", flush=True)
            t0 = time.time()

            # PatchTST 需要单独训练
            if model_name == "PatchTST":
                from models.patchtst_wrapper import PatchTSTForecaster
                model = PatchTSTForecaster(
                    context_length=context_length, horizon=h,
                    device=device, epochs=100, lr=1e-3,
                )
                train_end = int(common_len * 0.6)
                model.train_model(index_prices[:train_end], val_ratio=0.1)
            else:
                model = load_model(model_name, h, context_length, device)

            per_stock_tfi = []
            per_stock_std_mae = []

            for s_name, s_prices in all_series.items():
                windows = generate_all_windows(
                    regime_result, len(s_prices),
                    context_length=context_length, horizon=h, stride=max(h, 5),
                )

                same_errors = eval_windows(model, s_prices, windows["cr_same"], h)
                trans_errors = eval_windows(model, s_prices, windows["cr_transition"], h)

                if same_errors and trans_errors:
                    tfi = compute_tfi(np.array(trans_errors), np.array(same_errors))
                    per_stock_tfi.append(tfi)

                std_result = compute_standard_global_mae(
                    model, s_prices, context_length=context_length,
                    horizon=h, test_ratio=0.2, stride=max(h, 5),
                )
                if not np.isnan(std_result["global_mae"]):
                    per_stock_std_mae.append(std_result["global_mae"])

            if hasattr(model, "release"):
                model.release()

            elapsed = time.time() - t0
            mean_tfi = float(np.mean(per_stock_tfi)) if per_stock_tfi else float("nan")
            mean_mae = float(np.mean(per_stock_std_mae)) if per_stock_std_mae else float("nan")

            h_results[model_name] = {
                "mean_tfi": mean_tfi,
                "std_tfi": float(np.std(per_stock_tfi)) if per_stock_tfi else float("nan"),
                "mean_std_mae": mean_mae,
                "n_stocks": len(per_stock_tfi),
                "time_s": elapsed,
            }
            print(f"    TFI={mean_tfi:.4f}, MAE={mean_mae:.2f}, {elapsed:.0f}s", flush=True)

        # Ranking
        valid = [m for m in model_names if not np.isnan(h_results[m]["mean_std_mae"])]
        if len(valid) >= 2:
            mae_vals = [h_results[m]["mean_std_mae"] for m in valid]
            tfi_vals = [h_results[m]["mean_tfi"] for m in valid]
            mae_order = np.argsort(np.argsort(mae_vals))
            tfi_order = np.argsort(np.argsort(tfi_vals))
            tau, p = kendalltau(mae_order, tfi_order)
            mae_best = valid[np.argmin(mae_vals)]
            tfi_best = valid[np.argmin(tfi_vals)]

            h_results["ranking"] = {
                "kendall_tau": float(tau),
                "p_value": float(p),
                "mae_best": mae_best,
                "tfi_best": tfi_best,
                "disagree": mae_best != tfi_best,
            }
            print(f"\n  tau={tau:.4f}, MAE-best={mae_best}, TFI-best={tfi_best}, disagree={mae_best != tfi_best}",
                  flush=True)

        results_by_h[str(h)] = h_results

    return results_by_h


def run_energy_horizon_sweep(
    horizons: list[int],
    model_names: list[str],
    context_length: int = 128,
    device: str = "cpu",
):
    """能源领域 horizon sweep。"""
    print(f"\n{'='*60}")
    print("能源领域 Horizon Sweep")
    print("=" * 60)

    # 下载数据
    print("\n下载能源数据...")
    energy_series = {}
    energy_dates = {}
    for ticker in ENERGY_TICKERS:
        try:
            data = yf.download(ticker, start="2019-01-01", end="2025-12-31", progress=False)
            if len(data) > 500:
                prices = data["Close"].dropna().squeeze()
                energy_series[ticker] = prices.values.astype(float)
                energy_dates[ticker] = prices.index
                print(f"  {ticker}: {len(prices)} days")
        except Exception as e:
            print(f"  {ticker}: failed ({e})")

    results_by_h = {}

    for h in horizons:
        print(f"\n{'='*60}")
        print(f"Energy Horizon = {h}")
        print("=" * 60)

        h_results = {}

        for model_name in model_names:
            # 能源不跑 PatchTST 和 Moirai (节省时间)
            if model_name in ("PatchTST", "moirai-small"):
                continue

            print(f"\n  模型: {model_name}", flush=True)
            model = load_model(model_name, h, context_length, device)

            per_ticker_data = {}
            for ticker, prices in energy_series.items():
                dates = energy_dates[ticker]
                cps = detect_regimes_event_anchor(dates, ENERGY_EVENTS, offset_days=0)
                regime = build_regime_result(len(prices), cps, window_half_width=10)

                if len(cps) < 2:
                    continue

                windows = generate_all_windows(
                    regime, len(prices),
                    context_length=context_length, horizon=h, stride=max(h, 5),
                )
                same_e = eval_windows(model, prices, windows["cr_same"], h)
                trans_e = eval_windows(model, prices, windows["cr_transition"], h)
                tfi = compute_tfi(np.array(trans_e), np.array(same_e)) if same_e and trans_e else float("nan")
                std_r = compute_standard_global_mae(
                    model, prices, context_length=context_length,
                    horizon=h, test_ratio=0.2, stride=max(h, 5),
                )

                per_ticker_data[ticker] = {
                    "std_mae": float(std_r["global_mae"]),
                    "tfi": float(tfi),
                }

            if hasattr(model, "release"):
                model.release()

            # 聚合
            tfi_vals = [d["tfi"] for d in per_ticker_data.values() if not np.isnan(d["tfi"])]
            mae_vals = [d["std_mae"] for d in per_ticker_data.values() if not np.isnan(d["std_mae"])]
            mean_tfi = float(np.mean(tfi_vals)) if tfi_vals else float("nan")
            mean_mae = float(np.mean(mae_vals)) if mae_vals else float("nan")

            h_results[model_name] = {
                "mean_tfi": mean_tfi,
                "mean_std_mae": mean_mae,
                "per_ticker": per_ticker_data,
            }
            print(f"    TFI={mean_tfi:.4f}, MAE={mean_mae:.4f}", flush=True)

        # Ranking
        valid = [m for m in h_results if not np.isnan(h_results[m]["mean_std_mae"])]
        if len(valid) >= 2:
            mae_vals = [h_results[m]["mean_std_mae"] for m in valid]
            tfi_vals = [h_results[m]["mean_tfi"] for m in valid]
            mae_order = np.argsort(np.argsort(mae_vals))
            tfi_order = np.argsort(np.argsort(tfi_vals))
            tau, p = kendalltau(mae_order, tfi_order)
            mae_best = valid[np.argmin(mae_vals)]
            tfi_best = valid[np.argmin(tfi_vals)]

            h_results["ranking"] = {
                "kendall_tau": float(tau),
                "mae_best": mae_best,
                "tfi_best": tfi_best,
                "disagree": mae_best != tfi_best,
            }
            print(f"\n  tau={tau:.4f}, MAE-best={mae_best}, TFI-best={tfi_best}",
                  flush=True)

        results_by_h[str(h)] = h_results

    return results_by_h


def main():
    """运行 horizon sweep (金融 + 能源)。"""
    finance_models = [
        "chronos-t5-tiny", "chronos-t5-base",
        "moirai-small", "PatchTST",
        "arima", "ets",
    ]
    energy_models = ["chronos-t5-tiny", "arima", "ets"]

    # 金融: H = {1, 5, 20}
    finance_results = run_finance_horizon_sweep(
        horizons=[1, 5, 20],
        model_names=finance_models,
        n_stocks=10,
        context_length=128,
        device="cpu",
    )

    # 能源: H = {1, 7, 30}
    energy_results = run_energy_horizon_sweep(
        horizons=[1, 7, 30],
        model_names=energy_models,
        context_length=128,
        device="cpu",
    )

    # 汇总
    print(f"\n{'='*60}")
    print("Horizon Sweep 汇总")
    print("=" * 60)

    print("\n金融领域:")
    print(f"{'H':>4} | {'tau':>8} | {'MAE-best':>15} | {'TFI-best':>15} | {'Disagree':>10}")
    print("-" * 65)
    for h in ["1", "5", "20"]:
        if h in finance_results and "ranking" in finance_results[h]:
            r = finance_results[h]["ranking"]
            print(f"{h:>4} | {r['kendall_tau']:>8.4f} | {r['mae_best']:>15} | {r['tfi_best']:>15} | {r['disagree']:>10}")

    print("\n能源领域:")
    print(f"{'H':>4} | {'tau':>8} | {'MAE-best':>15} | {'TFI-best':>15} | {'Disagree':>10}")
    print("-" * 65)
    for h in ["1", "7", "30"]:
        if h in energy_results and "ranking" in energy_results[h]:
            r = energy_results[h]["ranking"]
            print(f"{h:>4} | {r['kendall_tau']:>8.4f} | {r['mae_best']:>15} | {r['tfi_best']:>15} | {r['disagree']:>10}")

    # 保存
    output = {
        "config": {
            "finance_horizons": [1, 5, 20],
            "energy_horizons": [1, 7, 30],
            "finance_models": ["chronos-t5-tiny", "chronos-t5-base", "moirai-small", "PatchTST", "arima", "ets"],
            "energy_models": ["chronos-t5-tiny", "arima", "ets"],
            "n_finance_stocks": 11,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "finance": finance_results,
        "energy": energy_results,
    }

    output_path = RESULTS_DIR / "horizon_sweep.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果保存到 {output_path}")


if __name__ == "__main__":
    main()
