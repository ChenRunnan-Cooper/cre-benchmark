#!/usr/bin/env python3
"""
Moirai 能源领域实验。

在已有的能源实验框架上运行 Moirai-small, 并与已有模型结果合并。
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

from cre.regime_detection import detect_regimes_event_anchor, build_regime_result
from cre.splits import generate_all_windows
from cre.standard_eval import compute_standard_global_mae
from cre.metrics import compute_tfi
from models.moirai_wrapper import MoiraiForecaster

RESULTS_DIR = PROJECT_ROOT / "results"

ENERGY_EVENTS = [
    "2020-03-15",
    "2021-10-01",
    "2022-02-24",
    "2022-09-26",
    "2023-06-01",
]

ENERGY_TICKERS = ["NG=F", "CL=F", "BZ=F"]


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


def main():
    """Moirai 能源实验。"""
    horizon = 7
    context_length = 128

    print("=" * 60)
    print("Moirai 能源领域实验")
    print("=" * 60)

    # 下载能源数据
    print("\n下载能源数据...")
    all_series = {}
    all_dates = {}
    for ticker in ENERGY_TICKERS:
        try:
            data = yf.download(ticker, start="2019-01-01", end="2025-12-31", progress=False)
            if len(data) > 500:
                prices = data["Close"].dropna().squeeze()
                all_series[ticker] = prices.values.astype(float)
                all_dates[ticker] = prices.index
                print(f"  {ticker}: {len(prices)} days")
        except Exception as e:
            print(f"  {ticker}: failed ({e})")

    # 加载 Moirai
    print("\n加载 Moirai-small...")
    model = MoiraiForecaster(
        model_id="Salesforce/moirai-1.0-R-small",
        device="cpu",
        context_length=context_length,
        num_samples=20,
    )

    # 加载已有的能源实验结果
    existing_path = RESULTS_DIR / "energy_experiment.json"
    existing_results = {}
    if existing_path.exists():
        with open(existing_path) as f:
            existing_results = json.load(f)
        print(f"已有能源结果: {list(existing_results.keys())}")

    moirai_results = {}

    for ticker, prices in all_series.items():
        print(f"\n{'='*60}")
        print(f"能源序列: {ticker} ({len(prices)} days)")

        dates = all_dates[ticker]
        cps = detect_regimes_event_anchor(dates, ENERGY_EVENTS, offset_days=0)
        regime = build_regime_result(len(prices), cps, window_half_width=10)
        print(f"  Regimes: {regime.n_regimes}, Transitions: {len(cps)}")

        if len(cps) < 2:
            print("  变点不足, 跳过")
            continue

        t0 = time.time()
        windows = generate_all_windows(
            regime, len(prices),
            context_length=context_length, horizon=horizon, stride=horizon,
        )
        same_e = eval_windows(model, prices, windows["cr_same"], horizon)
        trans_e = eval_windows(model, prices, windows["cr_transition"], horizon)
        tfi = compute_tfi(np.array(trans_e), np.array(same_e)) if same_e and trans_e else float("nan")
        std_r = compute_standard_global_mae(
            model, prices, context_length=context_length,
            horizon=horizon, test_ratio=0.2, stride=horizon,
        )
        elapsed = time.time() - t0

        print(f"  Moirai: MAE={std_r['global_mae']:.4f}, TFI={tfi:.4f} ({elapsed:.0f}s)")

        moirai_results[ticker] = {
            "std_mae": float(std_r["global_mae"]),
            "tfi": float(tfi),
            "time_s": elapsed,
        }

        # 与已有模型比较
        if ticker in existing_results and "per_model" in existing_results[ticker]:
            existing_models = existing_results[ticker]["per_model"]
            all_models_data = dict(existing_models)
            all_models_data["moirai-small"] = {"std_mae": std_r["global_mae"], "tfi": tfi}

            print(f"\n  {'Model':>20} | {'MAE':>10} | {'TFI':>10}")
            print(f"  {'-'*20}-+-{'-'*10}-+-{'-'*10}")
            for m in sorted(all_models_data.keys()):
                d = all_models_data[m]
                marker = " <--" if m == "moirai-small" else ""
                print(f"  {m:>20} | {d['std_mae']:>10.4f} | {d['tfi']:>10.4f}{marker}")

            # Kendall tau
            valid_models = sorted(all_models_data.keys())
            mae_vals = [all_models_data[m]["std_mae"] for m in valid_models]
            tfi_vals = [all_models_data[m]["tfi"] for m in valid_models]
            if not any(np.isnan(v) for v in mae_vals + tfi_vals):
                mae_order = np.argsort(np.argsort(mae_vals))
                tfi_order = np.argsort(np.argsort(tfi_vals))
                tau, p = kendalltau(mae_order, tfi_order)
                mae_best = valid_models[np.argmin(mae_vals)]
                tfi_best = valid_models[np.argmin(tfi_vals)]
                print(f"\n  Kendall tau (4 models): {tau:.4f}")
                print(f"  MAE-best: {mae_best}, TFI-best: {tfi_best}")
                print(f"  Disagree: {mae_best != tfi_best}")

    model.release()

    # 保存
    output = {
        "config": {
            "model": "Salesforce/moirai-1.0-R-small",
            "horizon": horizon,
            "context_length": context_length,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "moirai_per_ticker": moirai_results,
    }

    output_path = RESULTS_DIR / "moirai_energy.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果保存到 {output_path}")


if __name__ == "__main__":
    main()
