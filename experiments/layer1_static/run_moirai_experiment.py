#!/usr/bin/env python3
"""
Moirai 模型评估: 在 S&P 500 + 个股上运行 CRE 评估。

与已有的 multi-stock 实验结果合并, 形成 5 模型比较。
Moirai-small (14M) 作为第三个 foundation model。

运行: python experiments/layer1_static/run_moirai_experiment.py [--n_stocks 10]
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
from cre.standard_eval import compute_standard_global_mae
from cre.metrics import compute_tfi
from models.moirai_wrapper import MoiraiForecaster

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SP500_STOCKS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "JPM", "V", "XOM", "PG", "MA", "HD", "CVX",
    "MRK", "LLY", "ABBV", "PEP",
]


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
        except Exception as e:
            continue
    return errors


def run_moirai_experiment(
    n_stocks: int = 20,
    context_length: int = 128,
    horizon: int = 5,
    device: str = "cpu",
):
    """在 multi-stock 数据集上运行 Moirai 评估。"""

    print("=" * 60)
    print("Moirai 模型评估")
    print("=" * 60)

    # 下载数据
    print("\n[1] 下载数据...")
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

    print(f"  序列长度: {common_len}, 序列数: {len(all_series)}")

    # Regime detection
    print("\n[2] Regime Detection (VIX > 25, min_regime=30)...")
    changepoints = detect_regimes_vix_anchor(vix_values, threshold=25, min_regime_length=30)
    regime_result = build_regime_result(common_len, changepoints, window_half_width=10)
    print(f"  {regime_result.n_regimes} regimes, {len(changepoints)} transitions")

    # 加载 Moirai
    print("\n[3] 加载 Moirai-small...")
    model = MoiraiForecaster(
        model_id="Salesforce/moirai-1.0-R-small",
        device=device,
        context_length=context_length,
        num_samples=20,
    )

    # 评估
    print("\n[4] 逐序列评估...")
    t0 = time.time()
    per_stock_tfi = []
    per_stock_std_mae = []
    per_stock_detail = {}

    for s_idx, (s_name, s_prices) in enumerate(all_series.items()):
        windows = generate_all_windows(
            regime_result, len(s_prices),
            context_length=context_length, horizon=horizon, stride=horizon,
        )

        same_errors = evaluate_on_windows(model, s_prices, windows["cr_same"], horizon)
        trans_errors = evaluate_on_windows(model, s_prices, windows["cr_transition"], horizon)

        tfi = float("nan")
        if same_errors and trans_errors:
            tfi = compute_tfi(np.array(trans_errors), np.array(same_errors))
            per_stock_tfi.append(tfi)

        std_result = compute_standard_global_mae(
            model, s_prices, context_length=context_length,
            horizon=horizon, test_ratio=0.2, stride=horizon,
        )
        std_mae = std_result["global_mae"]
        if not np.isnan(std_mae):
            per_stock_std_mae.append(std_mae)

        per_stock_detail[s_name] = {
            "std_mae": float(std_mae),
            "tfi": float(tfi),
            "n_same_windows": len(same_errors),
            "n_trans_windows": len(trans_errors),
        }

        if (s_idx + 1) % 5 == 0 or (s_idx + 1) == len(all_series):
            elapsed = time.time() - t0
            eta = elapsed / (s_idx + 1) * (len(all_series) - s_idx - 1)
            print(f"  {s_idx + 1}/{len(all_series)} stocks, "
                  f"last TFI={tfi:.3f}, elapsed={elapsed:.0f}s, ETA={eta:.0f}s")

    model.release()
    total_time = time.time() - t0

    # 汇总
    mean_tfi = float(np.mean(per_stock_tfi)) if per_stock_tfi else float("nan")
    std_tfi = float(np.std(per_stock_tfi)) if per_stock_tfi else float("nan")
    mean_mae = float(np.mean(per_stock_std_mae)) if per_stock_std_mae else float("nan")

    print(f"\n{'='*60}")
    print(f"Moirai-small 结果:")
    print(f"  Mean TFI: {mean_tfi:.4f} +/- {std_tfi:.4f}")
    print(f"  Mean MAE: {mean_mae:.2f}")
    print(f"  N stocks: {len(per_stock_tfi)}")
    print(f"  Total time: {total_time:.0f}s")

    # 与已有模型结果合并
    print(f"\n{'='*60}")
    print("与已有模型比较:")

    existing_path = RESULTS_DIR / "per_stock_analysis.json"
    if existing_path.exists():
        with open(existing_path) as f:
            existing = json.load(f)

        existing_models = existing["config"]["models"]
        print(f"  已有模型: {existing_models}")

        # 打印排名对比
        model_tfi = {"moirai-small": mean_tfi}
        model_mae = {"moirai-small": mean_mae}

        for m in existing_models:
            tfi_vals = [existing["per_stock_detail"][s][m]["tfi"]
                        for s in existing["per_stock_detail"]
                        if not np.isnan(existing["per_stock_detail"][s][m]["tfi"])]
            mae_vals = [existing["per_stock_detail"][s][m]["std_mae"]
                        for s in existing["per_stock_detail"]
                        if not np.isnan(existing["per_stock_detail"][s][m]["std_mae"])]
            model_tfi[m] = float(np.mean(tfi_vals))
            model_mae[m] = float(np.mean(mae_vals))

        print(f"\n  {'Model':>20} | {'MAE':>10} | {'TFI':>10}")
        print(f"  {'-'*20}-+-{'-'*10}-+-{'-'*10}")
        for m in sorted(model_mae.keys()):
            marker = " <-- NEW" if m == "moirai-small" else ""
            print(f"  {m:>20} | {model_mae[m]:>10.2f} | {model_tfi[m]:>10.4f}{marker}")

        # Kendall tau (包含 Moirai)
        all_models = sorted(model_mae.keys())
        mae_vals = [model_mae[m] for m in all_models]
        tfi_vals = [model_tfi[m] for m in all_models]
        mae_order = np.argsort(np.argsort(mae_vals))
        tfi_order = np.argsort(np.argsort(tfi_vals))
        tau, p = kendalltau(mae_order, tfi_order)
        print(f"\n  Kendall tau (5 models): {tau:.4f} (p={p:.4f})")

        # 每个 stock 的 Moirai vs 其他模型排名
        n_disagree = 0
        n_total = 0
        n_direction_correct = 0
        for s_name in per_stock_detail:
            if s_name not in existing["per_stock_detail"]:
                continue
            all_maes = {m: existing["per_stock_detail"][s_name][m]["std_mae"]
                        for m in existing_models}
            all_tfis = {m: existing["per_stock_detail"][s_name][m]["tfi"]
                        for m in existing_models}
            all_maes["moirai-small"] = per_stock_detail[s_name]["std_mae"]
            all_tfis["moirai-small"] = per_stock_detail[s_name]["tfi"]

            if any(np.isnan(v) for v in all_maes.values()) or any(np.isnan(v) for v in all_tfis.values()):
                continue

            mae_best = min(all_maes, key=all_maes.get)
            tfi_best = min(all_tfis, key=all_tfis.get)
            n_total += 1
            if mae_best != tfi_best:
                n_disagree += 1
                if all_tfis[mae_best] > all_tfis[tfi_best]:
                    n_direction_correct += 1

        if n_total > 0:
            print(f"\n  Per-stock disagreement (5 models): {n_disagree}/{n_total} ({n_disagree/n_total:.0%})")
            if n_disagree > 0:
                print(f"  Direction consistency: {n_direction_correct}/{n_disagree} "
                      f"({n_direction_correct/n_disagree:.0%})")

    # 保存
    output = {
        "config": {
            "model": "Salesforce/moirai-1.0-R-small",
            "n_stocks": len(all_series),
            "context_length": context_length,
            "horizon": horizon,
            "regime_method": "VIX > 25, min_regime=30",
            "changepoints": changepoints,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "summary": {
            "mean_tfi": mean_tfi,
            "std_tfi": std_tfi,
            "mean_std_mae": mean_mae,
            "n_stocks_with_tfi": len(per_stock_tfi),
            "total_time_s": total_time,
        },
        "per_stock_detail": per_stock_detail,
    }

    output_path = RESULTS_DIR / "moirai_experiment.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果保存到 {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_stocks", type=int, default=20)
    args = parser.parse_args()

    run_moirai_experiment(n_stocks=args.n_stocks)
