#!/usr/bin/env python3
"""
替代 regime 检测方法验证: 确认主要结论不依赖 VIX 外生 anchor。

策略: 用 PELT 在 S&P 500 滚动波动率上做纯数据驱动的变点检测,
替代 VIX 阈值方法, 验证 disagreement + direction consistency 是否保持。

这是附录级 robustness 验证, 不进入主表。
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

from cre.regime_detection import detect_regimes_pelt, build_regime_result
from cre.splits import generate_all_windows
from cre.standard_eval import compute_standard_global_mae
from cre.metrics import compute_tfi

RESULTS_DIR = PROJECT_ROOT / "results"

SP500_STOCKS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "JPM", "V", "XOM", "PG", "MA", "HD", "CVX",
    "MRK", "LLY", "ABBV", "PEP",
]


def load_model(name):
    """加载模型实例。"""
    if name == "chronos-t5-tiny":
        from models.chronos_wrapper import ChronosForecaster
        return ChronosForecaster(model_id="amazon/chronos-t5-tiny", device="cpu", num_samples=10)
    elif name == "moirai-small":
        from models.moirai_wrapper import MoiraiForecaster
        return MoiraiForecaster(
            model_id="Salesforce/moirai-1.0-R-small", device="cpu",
            context_length=128, num_samples=10,
        )
    elif name == "arima":
        from models.arima_wrapper import ARIMAForecaster
        return ARIMAForecaster()
    elif name == "ets":
        from models.ets_wrapper import ETSForecaster
        return ETSForecaster()
    raise ValueError(f"未知模型: {name}")


def eval_windows(model, series, windows, horizon):
    """在一组窗口上评估模型。"""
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


def run_alt_regime_validation():
    """
    使用 PELT 在滚动波动率上检测变点, 验证主分析结论。

    方法与 VIX anchor 的对比:
      - VIX anchor: 外生指标 + 阈值 -> regime 边界
      - PELT-on-vol: 内生数据驱动 + cost function -> regime 边界
    两种方法完全独立, 如果结论一致则有力支持 robustness。
    """
    model_names = ["chronos-t5-tiny", "moirai-small", "arima", "ets"]
    horizon = 5
    context_length = 128
    rolling_window = 30
    pelt_penalty = 50

    print("=" * 70)
    print("替代 Regime 检测 (PELT-on-Volatility) Robustness 验证")
    print("=" * 70)

    # 下载 S&P 500 数据
    print("\n下载数据...")
    tickers = ["^GSPC"] + SP500_STOCKS
    raw = yf.download(tickers, start="2015-01-01", end="2025-12-31", progress=False)
    prices_df = raw["Close"].dropna(axis=0, how="all")

    index_prices = prices_df["^GSPC"].dropna().values.astype(float)

    # S&P 500 对数收益率 -> 30 日滚动波动率 -> z-score -> PELT
    returns = np.diff(np.log(index_prices))
    rolling_vol = pd.Series(returns).rolling(rolling_window).std().dropna().values
    vol_z = (rolling_vol - rolling_vol.mean()) / rolling_vol.std()
    print(f"S&P 500: {len(index_prices)} 天价格, {len(returns)} 天收益率, {len(rolling_vol)} 天滚动波动率")

    # PELT 变点检测
    pelt_cps_on_vol = detect_regimes_pelt(vol_z, cost="rbf", penalty_value=pelt_penalty, min_size=60)
    print(f"\nPELT 在滚动波动率上检测到 {len(pelt_cps_on_vol)} 个变点")

    # 变点索引从 rolling_vol 坐标转换到 price 坐标
    vol_offset = rolling_window
    price_cps = [cp + vol_offset for cp in pelt_cps_on_vol if cp + vol_offset < len(index_prices)]
    print(f"变点位置 (价格索引): {price_cps}")

    if len(price_cps) < 2:
        print("  变点不足。尝试降低 PELT penalty...")
        pelt_cps_on_vol = detect_regimes_pelt(vol_z, cost="rbf", penalty_value=20, min_size=60)
        price_cps = [cp + vol_offset for cp in pelt_cps_on_vol if cp + vol_offset < len(index_prices)]
        print(f"  调整后: {len(price_cps)} 个变点: {price_cps}")

    if len(price_cps) < 2:
        print("  变点仍不足, 无法运行验证。")
        return

    # 构建 regime
    regime = build_regime_result(len(index_prices), price_cps, window_half_width=10)
    print(f"  Regimes: {regime.n_regimes}, Transitions: {len(price_cps)}")

    # 准备所有资产序列
    all_series = {"SP500_Index": index_prices}
    for ticker in SP500_STOCKS:
        if ticker in prices_df.columns:
            s = prices_df[ticker].dropna().values.astype(float)
            min_len = min(len(s), len(index_prices))
            if min_len > len(index_prices) * 0.8:
                padded = pd.Series(s[:len(index_prices)]).ffill().bfill().values
                all_series[ticker] = padded

    print(f"  资产数: {len(all_series)}")

    # 评估
    per_asset_results = {}
    n_disagree = 0
    n_direction_consistent = 0

    for asset_name, asset_prices in all_series.items():
        print(f"\n  {asset_name}:", end=" ", flush=True)
        per_model = {}
        for mn in model_names:
            model = load_model(mn)
            windows = generate_all_windows(
                regime, len(asset_prices),
                context_length=context_length, horizon=horizon, stride=horizon,
            )
            same_e = eval_windows(model, asset_prices, windows["cr_same"], horizon)
            trans_e = eval_windows(model, asset_prices, windows["cr_transition"], horizon)
            tfi_val = compute_tfi(np.array(trans_e), np.array(same_e)) if same_e and trans_e else float("nan")
            std_r = compute_standard_global_mae(
                model, asset_prices, context_length=context_length,
                horizon=horizon, test_ratio=0.2, stride=horizon,
            )
            per_model[mn] = {"std_mae": std_r["global_mae"], "tfi": tfi_val}
            if hasattr(model, "release"):
                model.release()

        valid = {m: d for m, d in per_model.items() if not np.isnan(d["tfi"])}
        if len(valid) >= 2:
            mae_best = min(valid, key=lambda m: valid[m]["std_mae"])
            tfi_best = min(valid, key=lambda m: valid[m]["tfi"])
            disagree = mae_best != tfi_best
            direction = ""
            if disagree and valid[mae_best]["tfi"] > valid[tfi_best]["tfi"]:
                direction = "MAE-best more fragile"
                n_direction_consistent += 1
            if disagree:
                n_disagree += 1

            per_asset_results[asset_name] = {
                "per_model": per_model,
                "mae_best": mae_best,
                "tfi_best": tfi_best,
                "disagree": disagree,
                "direction": direction,
            }
            status = "DISAGREE" if disagree else "AGREE"
            print(f"{status} | MAE-best={mae_best}, TFI-best={tfi_best} {direction}")

    n_total = len(per_asset_results)
    print(f"\n{'='*70}")
    print("PELT-on-Volatility 验证汇总:")
    print(f"  Regime 检测方法: PELT (cost=rbf, pen={pelt_penalty}) on 30-day rolling vol")
    print(f"  变点数: {len(price_cps)}")
    print(f"  资产数: {n_total}")
    print(f"  Disagree: {n_disagree}/{n_total} ({n_disagree/n_total*100:.1f}%)")
    print(f"  Direction consistent: {n_direction_consistent}/{max(n_disagree,1)} ({n_direction_consistent/max(n_disagree,1)*100:.1f}%)")
    print(f"{'='*70}")

    output = {
        "config": {
            "method": "PELT on 30-day rolling volatility (z-scored)",
            "pelt_cost": "rbf",
            "pelt_penalty": pelt_penalty,
            "rolling_window": rolling_window,
            "models": model_names,
            "n_assets": n_total,
            "horizon": horizon,
            "context_length": context_length,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "pelt_changepoints_vol_idx": pelt_cps_on_vol,
        "pelt_changepoints_price_idx": price_cps,
        "n_regimes": regime.n_regimes,
        "per_asset": per_asset_results,
        "summary": {
            "n_assets": n_total,
            "n_disagree": n_disagree,
            "disagree_rate": round(n_disagree / n_total, 4) if n_total > 0 else 0,
            "direction_consistent": n_direction_consistent,
            "direction_rate": round(n_direction_consistent / max(n_disagree, 1), 4),
        },
    }

    output_path = RESULTS_DIR / "alt_regime_validation.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果保存到: {output_path}")


if __name__ == "__main__":
    run_alt_regime_validation()
