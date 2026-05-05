#!/usr/bin/env python3
"""
欧洲电力日前价格实验: 真正不同 DGP 的 cross-domain 验证。

数据源: Fraunhofer ISE Energy Charts API (免费公开, 无需 API key)
标的: 德国 (DE-LU), 法国 (FR), 西班牙 (ES) day-ahead 电力价格
频率: 日频 (小时级均价聚合)
Regime: 事件锚定 (与能源商品相同的已知结构事件)

关键差异 vs 金融/商品:
  - 价格可为负 (德国 -50, 法国 -8.9 EUR/MWh)
  - 极端价格尖峰 (2022 能源危机 >700 EUR/MWh)
  - 由物理供需/天气/政策驱动, 非投资者情绪
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import kendalltau

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cre.regime_detection import detect_regimes_event_anchor, build_regime_result
from cre.splits import generate_all_windows
from cre.standard_eval import compute_standard_global_mae
from cre.metrics import compute_tfi

RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = PROJECT_ROOT / "data" / "electricity"

ELECTRICITY_EVENTS = [
    "2020-03-15",  # COVID 封锁, 用电需求骤降
    "2021-09-01",  # 天然气价格飙升, 电价跟涨
    "2022-02-24",  # 俄乌冲突
    "2022-09-26",  # Nord Stream 管道破坏
    "2023-01-01",  # 政策干预 + 价格回落
]

ELECTRICITY_MARKETS = [
    ("DE-LU", "Germany"),
    ("FR", "France"),
    ("ES", "Spain"),
]


def fetch_electricity_prices(country_bzn, start="2019-01-01", end="2025-06-30"):
    """
    从 Fraunhofer ISE Energy Charts API 获取日前电力价格。

    参数:
        country_bzn: 竞价区代码 (DE-LU, FR, ES 等)
        start: 起始日期
        end: 结束日期

    返回:
        (daily_prices: np.ndarray, dates: pd.DatetimeIndex) 或 (None, None)
    """
    cache_path = CACHE_DIR / f"dayahead_{country_bzn}_{start}_{end}.csv"

    # 优先使用缓存
    if cache_path.exists():
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        daily = cached.squeeze()
        print(f"  [{country_bzn}] 从缓存加载: {len(daily)} 天")
        return daily.values.astype(float), daily.index

    url = "https://api.energy-charts.info/price"
    params = {"bzn": country_bzn, "start": start, "end": end}

    print(f"  [{country_bzn}] 从 Energy Charts API 下载...")
    resp = requests.get(url, params=params, timeout=120)
    if resp.status_code != 200:
        print(f"  [{country_bzn}] HTTP {resp.status_code}, 跳过")
        return None, None

    data = resp.json()
    timestamps = pd.to_datetime(data["unix_seconds"], unit="s")
    hourly_prices = pd.Series(data["price"], index=timestamps, name="price")

    # 聚合到日频 (日均价)
    daily = hourly_prices.resample("D").mean().dropna()

    # 缓存到本地
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(cache_path)
    print(f"  [{country_bzn}] {len(daily)} 天, 范围 [{daily.min():.1f}, {daily.max():.1f}] EUR/MWh")

    return daily.values.astype(float), daily.index


def load_model(name):
    """加载模型实例。"""
    if name == "chronos-t5-tiny":
        from models.chronos_wrapper import ChronosForecaster
        return ChronosForecaster(
            model_id="amazon/chronos-t5-tiny", device="cpu", num_samples=10
        )
    elif name == "moirai-small":
        from models.moirai_wrapper import MoiraiForecaster
        return MoiraiForecaster(
            model_id="Salesforce/moirai-1.0-R-small",
            device="cpu",
            context_length=128,
            num_samples=10,
        )
    elif name == "arima":
        from models.arima_wrapper import ARIMAForecaster
        return ARIMAForecaster()
    elif name == "ets":
        from models.ets_wrapper import ETSForecaster
        return ETSForecaster()
    raise ValueError(f"未知模型: {name}")


def eval_windows(model, series, windows, horizon):
    """在一组窗口上评估模型, 返回每个窗口的 MAE。"""
    errors = []
    for w in windows:
        ctx = series[w.context_start : w.context_end]
        tgt = series[w.target_start : w.target_end]
        if len(ctx) < 10 or len(tgt) < horizon:
            continue
        try:
            pred = model.predict(ctx, horizon)[: len(tgt)]
            errors.append(float(np.mean(np.abs(pred - tgt[: len(pred)]))))
        except Exception:
            continue
    return errors


def run_electricity_experiment():
    """执行欧洲电力价格 CRE 实验。"""
    model_names = ["chronos-t5-tiny", "moirai-small", "arima", "ets"]
    horizon = 7
    context_length = 128

    print("=" * 70)
    print("欧洲电力日前价格 CRE 实验")
    print("=" * 70)

    results_all = {}

    for bzn, country_name in ELECTRICITY_MARKETS:
        print(f"\n{'='*60}")
        print(f"市场: {country_name} ({bzn})")
        print(f"{'='*60}")

        prices, dates = fetch_electricity_prices(bzn)
        if prices is None or len(prices) < 500:
            print(f"  数据不足, 跳过 {country_name}")
            continue

        # 事件锚定 regime detection
        cps = detect_regimes_event_anchor(dates, ELECTRICITY_EVENTS, offset_days=0)
        regime = build_regime_result(len(prices), cps, window_half_width=10)
        print(f"  Regimes: {regime.n_regimes}, Transitions: {len(cps)}")

        if len(cps) < 2:
            print(f"  变点不足, 跳过 {country_name}")
            continue

        per_model = {}
        for mn in model_names:
            t0 = time.time()
            print(f"  评估 {mn}...", end=" ", flush=True)

            model = load_model(mn)
            windows = generate_all_windows(
                regime,
                len(prices),
                context_length=context_length,
                horizon=horizon,
                stride=horizon,
            )

            same_errors = eval_windows(model, prices, windows["cr_same"], horizon)
            trans_errors = eval_windows(
                model, prices, windows["cr_transition"], horizon
            )

            tfi_val = float("nan")
            if same_errors and trans_errors:
                tfi_val = compute_tfi(np.array(trans_errors), np.array(same_errors))

            std_result = compute_standard_global_mae(
                model,
                prices,
                context_length=context_length,
                horizon=horizon,
                test_ratio=0.2,
                stride=horizon,
            )

            elapsed = time.time() - t0
            per_model[mn] = {
                "std_mae": std_result["global_mae"],
                "tfi": tfi_val,
                "time_s": round(elapsed, 1),
            }
            print(
                f"MAE={std_result['global_mae']:.4f}, TFI={tfi_val:.4f} ({elapsed:.1f}s)"
            )

            if hasattr(model, "release"):
                model.release()

        # 排名分析
        valid = {m: d for m, d in per_model.items() if not np.isnan(d["tfi"])}
        if len(valid) >= 2:
            mae_best = min(valid, key=lambda m: valid[m]["std_mae"])
            tfi_best = min(valid, key=lambda m: valid[m]["tfi"])

            ordered_models = [m for m in model_names if m in valid]
            maes = [valid[m]["std_mae"] for m in ordered_models]
            tfis = [valid[m]["tfi"] for m in ordered_models]
            tau, tau_p = kendalltau(
                np.argsort(np.argsort(maes)), np.argsort(np.argsort(tfis))
            )

            disagree = mae_best != tfi_best
            direction = ""
            if disagree and valid[mae_best]["tfi"] > valid[tfi_best]["tfi"]:
                direction = "MAE-best more fragile"

            print(f"\n  MAE-best: {mae_best}, TFI-best: {tfi_best}")
            print(f"  Kendall tau: {tau:.4f} (p={tau_p:.4f})")
            print(f"  Disagree: {disagree}  Direction: {direction}")

            results_all[country_name] = {
                "bzn": bzn,
                "n_days": len(prices),
                "price_range": [float(prices.min()), float(prices.max())],
                "negative_price_days": int((prices < 0).sum()),
                "per_model": per_model,
                "mae_best": mae_best,
                "tfi_best": tfi_best,
                "kendall_tau": float(tau),
                "kendall_p": float(tau_p),
                "disagree": disagree,
                "direction": direction,
                "n_regimes": regime.n_regimes,
                "n_transitions": len(cps),
                "n_models": len(valid),
            }

    # 汇总
    if results_all:
        n_disagree = sum(1 for r in results_all.values() if r["disagree"])
        n_total = len(results_all)
        direction_consistent = sum(
            1
            for r in results_all.values()
            if r["disagree"] and r["direction"] == "MAE-best more fragile"
        )
        n_disagree_cases = max(n_disagree, 1)

        summary = {
            "n_markets": n_total,
            "n_disagree": n_disagree,
            "disagree_rate": round(n_disagree / n_total, 4) if n_total > 0 else 0,
            "direction_consistent": direction_consistent,
            "direction_consistent_rate": round(
                direction_consistent / n_disagree_cases, 4
            ),
        }

        output = {
            "config": {
                "data_source": "Fraunhofer ISE Energy Charts API",
                "data_type": "European day-ahead electricity prices (EUR/MWh)",
                "dgp_note": "Physically-driven market; prices can go negative; extreme spikes in 2022 energy crisis",
                "models": model_names,
                "horizon": horizon,
                "context_length": context_length,
                "regime_method": "event_anchor",
                "events": ELECTRICITY_EVENTS,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "per_market": results_all,
            "summary": summary,
        }

        output_path = RESULTS_DIR / "electricity_experiment.json"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2, default=str)

        print(f"\n{'='*70}")
        print("汇总:")
        print(f"  市场数: {n_total}")
        print(f"  Disagree: {n_disagree}/{n_total}")
        print(f"  Direction consistent: {direction_consistent}/{n_disagree}")
        print(f"  结果保存到: {output_path}")
        print(f"{'='*70}")
    else:
        print("\n无有效结果!")


if __name__ == "__main__":
    run_electricity_experiment()
