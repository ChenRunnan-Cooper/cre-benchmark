#!/usr/bin/env python3
"""
VIX 阈值 sensitivity sweep。

验证 per-asset disagreement rate 和方向一致性在不同 VIX 阈值下是否稳定。
Sweep: theta in {20, 25, 30}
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

SP500_STOCKS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "JPM", "V", "XOM", "PG", "MA", "HD", "CVX",
    "MRK", "LLY", "ABBV", "PEP",
]


def load_model(name, horizon):
    """加载轻量模型 (sensitivity 用轻量模型即可)。"""
    if name == "chronos-t5-tiny":
        from models.chronos_wrapper import ChronosForecaster
        return ChronosForecaster(model_id="amazon/chronos-t5-tiny", device="cpu", num_samples=10)
    elif name == "arima":
        from models.arima_wrapper import ARIMAForecaster
        return ARIMAForecaster()
    elif name == "ets":
        from models.ets_wrapper import ETSForecaster
        return ETSForecaster()
    raise ValueError(name)


def eval_windows(model, series, windows, horizon):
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


def run_sensitivity():
    model_names = ["chronos-t5-tiny", "arima", "ets"]
    thresholds = [20, 25, 30]
    horizon = 5
    context_length = 128

    # 下载数据
    print("下载数据...")
    tickers = ["^GSPC", "^VIX"] + SP500_STOCKS
    raw = yf.download(tickers, start="2015-01-01", end="2025-12-31", progress=False)
    prices_df = raw["Close"].dropna(axis=0, how="all")
    index_prices = prices_df["^GSPC"].dropna().values.astype(float)
    vix_values = prices_df["^VIX"].dropna().values.astype(float)
    common_len = min(len(index_prices), len(vix_values))
    vix_values = vix_values[:common_len]

    all_series = {"SP500_Index": index_prices[:common_len]}
    for t in SP500_STOCKS:
        if t in prices_df.columns:
            s = pd.Series(prices_df[t].values[:common_len]).ffill().bfill().values
            if (~np.isnan(s)).sum() > common_len * 0.8:
                all_series[t] = s.astype(float)

    print(f"序列数: {len(all_series)}")

    # 预加载模型
    models = {}
    for mn in model_names:
        models[mn] = load_model(mn, horizon)

    results = {}

    for theta in thresholds:
        print(f"\n{'='*60}")
        print(f"VIX threshold = {theta}")

        cps = detect_regimes_vix_anchor(vix_values, threshold=theta, min_regime_length=30)
        regime = build_regime_result(common_len, cps, window_half_width=10)
        print(f"  {regime.n_regimes} regimes, {len(cps)} transitions: {cps}")

        if len(cps) < 2:
            print("  变点不足, 跳过")
            results[theta] = {"n_transitions": len(cps), "skipped": True}
            continue

        # 逐股票逐模型计算
        per_stock = {s: {} for s in all_series}
        for mn, model in models.items():
            for s_name, s_prices in all_series.items():
                windows = generate_all_windows(regime, len(s_prices),
                    context_length=context_length, horizon=horizon, stride=horizon)
                same_e = eval_windows(model, s_prices, windows["cr_same"], horizon)
                trans_e = eval_windows(model, s_prices, windows["cr_transition"], horizon)
                tfi = compute_tfi(np.array(trans_e), np.array(same_e)) if same_e and trans_e else float("nan")
                std_r = compute_standard_global_mae(model, s_prices,
                    context_length=context_length, horizon=horizon, test_ratio=0.2, stride=horizon)
                per_stock[s_name][mn] = {"std_mae": std_r["global_mae"], "tfi": tfi}

        # 分析
        n_disagree = 0
        n_direction_correct = 0
        n_total = 0
        taus = []

        for s_name in all_series:
            maes = {m: per_stock[s_name][m]["std_mae"] for m in model_names}
            tfis = {m: per_stock[s_name][m]["tfi"] for m in model_names}
            if any(np.isnan(v) for v in list(maes.values()) + list(tfis.values())):
                continue
            n_total += 1
            mae_best = min(maes, key=maes.get)
            tfi_best = min(tfis, key=tfis.get)
            if mae_best != tfi_best:
                n_disagree += 1
                if tfis[mae_best] > tfis[tfi_best]:
                    n_direction_correct += 1
            tau, _ = kendalltau(
                np.argsort(np.argsort([maes[m] for m in model_names])),
                np.argsort(np.argsort([tfis[m] for m in model_names])),
            )
            taus.append(tau)

        disagreement_rate = n_disagree / n_total if n_total > 0 else 0
        direction_rate = n_direction_correct / n_disagree if n_disagree > 0 else 0

        print(f"  Disagreement rate: {n_disagree}/{n_total} = {disagreement_rate:.0%}")
        print(f"  Direction correct: {n_direction_correct}/{n_disagree} = {direction_rate:.0%}")
        print(f"  Mean tau: {np.mean(taus):.4f}, Median tau: {np.median(taus):.4f}")

        results[theta] = {
            "n_transitions": len(cps),
            "changepoints": cps,
            "n_assets": n_total,
            "n_disagree": n_disagree,
            "disagreement_rate": disagreement_rate,
            "n_direction_correct": n_direction_correct,
            "direction_consistency": direction_rate,
            "mean_tau": float(np.mean(taus)),
            "median_tau": float(np.median(taus)),
        }

    # 释放模型
    for m in models.values():
        if hasattr(m, "release"):
            m.release()

    # 保存
    output_path = RESULTS_DIR / "vix_sensitivity.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n结果保存到 {output_path}")


if __name__ == "__main__":
    run_sensitivity()
