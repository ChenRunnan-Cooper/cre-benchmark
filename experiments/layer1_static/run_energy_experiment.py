#!/usr/bin/env python3
"""
能源领域实验: 欧洲天然气/能源价格。

使用 Yahoo Finance 的天然气期货作为能源价格代理 (TTF 不可用时用 NG=F)。
Regime 用已知事件日期 anchor。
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

RESULTS_DIR = PROJECT_ROOT / "results"

ENERGY_EVENTS = [
    "2020-03-15",  # COVID
    "2021-10-01",  # 天然气涨价
    "2022-02-24",  # 俄乌冲突
    "2022-09-26",  # Nord Stream
    "2023-06-01",  # 价格回落
]

ENERGY_TICKERS = ["NG=F", "CL=F", "BZ=F"]


def load_model(name, horizon):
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


def run_energy_experiment():
    model_names = ["chronos-t5-tiny", "arima", "ets"]
    horizon = 7
    context_length = 128

    # 下载能源数据
    print("下载能源数据...")
    all_series = {}
    for ticker in ENERGY_TICKERS:
        try:
            data = yf.download(ticker, start="2019-01-01", end="2025-12-31", progress=False)
            if len(data) > 500:
                prices = data["Close"].dropna().squeeze()
                all_series[ticker] = prices.values.astype(float)
                print(f"  {ticker}: {len(prices)} 个交易日, 范围 [{prices.min():.2f}, {prices.max():.2f}]")
        except Exception as e:
            print(f"  {ticker}: 下载失败 ({e})")

    if not all_series:
        print("无可用能源数据!")
        return

    # 对每个能源序列做分析
    results_all = {}

    for ticker, prices in all_series.items():
        print(f"\n{'='*60}")
        print(f"能源序列: {ticker}, 长度: {len(prices)}")

        # 用事件日期做 regime detection
        # 构造日期索引
        data = yf.download(ticker, start="2019-01-01", end="2025-12-31", progress=False)
        dates = data["Close"].dropna().index

        cps = detect_regimes_event_anchor(dates, ENERGY_EVENTS, offset_days=0)
        regime = build_regime_result(len(prices), cps, window_half_width=10)
        print(f"  Regimes: {regime.n_regimes}, Transitions: {len(cps)}")

        if len(cps) < 2:
            print("  变点不足, 跳过")
            continue

        per_model = {}
        for mn in model_names:
            model = load_model(mn, horizon)
            windows = generate_all_windows(regime, len(prices),
                context_length=context_length, horizon=horizon, stride=horizon)
            same_e = eval_windows(model, prices, windows["cr_same"], horizon)
            trans_e = eval_windows(model, prices, windows["cr_transition"], horizon)
            tfi = compute_tfi(np.array(trans_e), np.array(same_e)) if same_e and trans_e else float("nan")
            std_r = compute_standard_global_mae(model, prices,
                context_length=context_length, horizon=horizon, test_ratio=0.2, stride=horizon)
            per_model[mn] = {"std_mae": std_r["global_mae"], "tfi": tfi}
            print(f"  {mn}: MAE={std_r['global_mae']:.4f}, TFI={tfi:.4f}")
            if hasattr(model, "release"):
                model.release()

        # 排名分析
        valid = {m: d for m, d in per_model.items() if not np.isnan(d["tfi"])}
        if len(valid) >= 2:
            mae_best = min(valid, key=lambda m: valid[m]["std_mae"])
            tfi_best = min(valid, key=lambda m: valid[m]["tfi"])
            maes = [valid[m]["std_mae"] for m in model_names if m in valid]
            tfis = [valid[m]["tfi"] for m in model_names if m in valid]
            tau, _ = kendalltau(
                np.argsort(np.argsort(maes)),
                np.argsort(np.argsort(tfis)),
            )
            disagree = mae_best != tfi_best
            direction = "MAE-best更脆弱" if disagree and valid[mae_best]["tfi"] > valid[tfi_best]["tfi"] else ""

            print(f"  MAE-best: {mae_best}, TFI-best: {tfi_best}")
            print(f"  Kendall tau: {tau:.4f}")
            print(f"  Disagree: {disagree} {direction}")

            results_all[ticker] = {
                "per_model": per_model,
                "mae_best": mae_best,
                "tfi_best": tfi_best,
                "kendall_tau": float(tau),
                "disagree": disagree,
                "direction": direction,
                "n_regimes": regime.n_regimes,
                "n_transitions": len(cps),
            }

    # 保存
    output_path = RESULTS_DIR / "energy_experiment.json"
    with open(output_path, "w") as f:
        json.dump(results_all, f, indent=2, default=str)
    print(f"\n结果保存到 {output_path}")


if __name__ == "__main__":
    run_energy_experiment()
