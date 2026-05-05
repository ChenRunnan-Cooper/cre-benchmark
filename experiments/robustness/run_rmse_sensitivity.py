#!/usr/bin/env python3
"""
RMSE Sensitivity Check:
验证 model selection disagreement 是否也在 RMSE (而非仅 MAE) 下出现。

对每个 (asset, model) 计算 global RMSE，然后比较 RMSE-best vs TFI-best。
TFI 值复用已有 unified_6model_analysis.json (不变)。

运行: python experiments/robustness/run_rmse_sensitivity.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SP500_TOP20 = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "JPM", "V", "XOM", "PG", "MA", "HD", "CVX",
    "MRK", "LLY", "ABBV", "PEP",
]

CONTEXT_LENGTH = 128
HORIZON = 5
TEST_RATIO = 0.2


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
            device=device,
            num_samples=10,
        )
    elif model_name == "PatchTST":
        from models.patchtst_wrapper import PatchTSTForecaster
        return PatchTSTForecaster(
            context_length=CONTEXT_LENGTH, horizon=HORIZON, device=device,
        )
    elif model_name == "arima":
        from models.arima_wrapper import ARIMAForecaster
        return ARIMAForecaster()
    elif model_name == "ets":
        from models.ets_wrapper import ETSForecaster
        return ETSForecaster()
    else:
        raise ValueError(f"Unknown model: {model_name}")


def compute_global_metrics(model, series, context_length, horizon, test_ratio, stride):
    """
    计算 global MAE 和 global RMSE。
    在同一次推理中同时计算两个 metric，避免重复跑模型。
    """
    n = len(series)
    test_start = int(n * (1 - test_ratio))

    abs_errors = []
    sq_errors = []

    for t in range(test_start, n - horizon, stride):
        ctx_start = t - context_length
        if ctx_start < 0:
            continue

        context = series[ctx_start:t]
        target = series[t:t + horizon]

        try:
            pred = model.predict(context, horizon)[:len(target)]
            diff = pred - target[:len(pred)]
            abs_errors.append(float(np.mean(np.abs(diff))))
            sq_errors.append(float(np.mean(diff ** 2)))
        except Exception:
            continue

    global_mae = float(np.mean(abs_errors)) if abs_errors else float("nan")
    global_rmse = float(np.sqrt(np.mean(sq_errors))) if sq_errors else float("nan")

    return {"global_mae": global_mae, "global_rmse": global_rmse, "n_windows": len(abs_errors)}


def main():
    print("=" * 60)
    print("RMSE Sensitivity Check")
    print("=" * 60)

    # 加载已有的 TFI 数据
    with open(RESULTS_DIR / "unified_6model_analysis.json") as f:
        unified = json.load(f)
    tfi_data = unified["per_stock_detail"]

    # 下载 S&P 500 + 个股数据
    print("\n下载数据...")
    tickers = ["^GSPC"] + SP500_TOP20
    raw = yf.download(tickers, start="2015-01-01", end="2025-12-31",
                      auto_adjust=True, progress=False)
    prices = raw["Close"].dropna(how="all")

    all_assets = ["SP500_Index"] + SP500_TOP20
    model_names = ["chronos-t5-tiny", "chronos-t5-base", "moirai-small", "PatchTST", "arima", "ets"]

    # 对 PatchTST: 需要先在 S&P 500 上训练
    sp500_prices = prices["^GSPC"].dropna().values.astype(float)

    # 断点续跑: 尝试加载已有的中间结果
    checkpoint_path = RESULTS_DIR / "rmse_sensitivity_checkpoint.json"
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            per_asset_results = json.load(f)
        completed_models = set()
        for asset_data in per_asset_results.values():
            completed_models.update(asset_data.keys())
        print(f"已加载 checkpoint, 已完成模型: {completed_models}")
    else:
        per_asset_results = {}
        completed_models = set()

    for model_name in model_names:
        if model_name in completed_models:
            print(f"\n跳过已完成模型: {model_name}")
            continue

        print(f"\n{'='*40}")
        print(f"模型: {model_name}")
        print(f"{'='*40}")

        if model_name == "PatchTST":
            model = load_model(model_name)
            print("  训练 PatchTST...")
            train_end = int(len(sp500_prices) * 0.8)
            model.train_model(sp500_prices[:train_end])
        else:
            model = load_model(model_name)

        for asset in all_assets:
            if asset == "SP500_Index":
                asset_prices = sp500_prices
            else:
                if asset not in prices.columns:
                    continue
                asset_prices = prices[asset].dropna().values.astype(float)

            metrics = compute_global_metrics(
                model, asset_prices,
                context_length=CONTEXT_LENGTH,
                horizon=HORIZON,
                test_ratio=TEST_RATIO,
                stride=HORIZON,
            )

            if asset not in per_asset_results:
                per_asset_results[asset] = {}
            per_asset_results[asset][model_name] = {
                "global_mae": metrics["global_mae"],
                "global_rmse": metrics["global_rmse"],
                "tfi": tfi_data.get(asset, {}).get(model_name, {}).get("tfi", float("nan")),
            }
            print(f"  {asset:12s} MAE={metrics['global_mae']:.4f} RMSE={metrics['global_rmse']:.4f}")

        # 释放模型内存并保存 checkpoint
        del model
        with open(checkpoint_path, "w") as f:
            json.dump(per_asset_results, f, indent=2)
        print(f"  checkpoint 已保存 (完成 {model_name})")

    # 合并 TFI 数据 (checkpoint 可能不含 tfi 字段)
    for asset in per_asset_results:
        for model_name in per_asset_results[asset]:
            if "tfi" not in per_asset_results[asset][model_name]:
                tfi_val = tfi_data.get(asset, {}).get(model_name, {}).get("tfi", float("nan"))
                per_asset_results[asset][model_name]["tfi"] = tfi_val

    # 分析: MAE-best vs TFI-best vs RMSE-best
    print("\n" + "=" * 60)
    print("模型选择对比分析")
    print("=" * 60)

    summary = []
    for asset in all_assets:
        if asset not in per_asset_results:
            continue
        models = per_asset_results[asset]

        mae_best = min(models, key=lambda m: models[m]["global_mae"])
        rmse_best = min(models, key=lambda m: models[m]["global_rmse"])
        tfi_best = min(models, key=lambda m: models[m]["tfi"])

        mae_disagree = mae_best != tfi_best
        rmse_disagree = rmse_best != tfi_best
        mae_rmse_same = mae_best == rmse_best

        # RMSE-best 方向检查: RMSE-best 的 TFI 是否 > TFI-best 的 TFI
        rmse_direction = (
            models[rmse_best]["tfi"] > models[tfi_best]["tfi"]
            if rmse_disagree else None
        )

        entry = {
            "asset": asset,
            "mae_best": mae_best,
            "rmse_best": rmse_best,
            "tfi_best": tfi_best,
            "mae_disagree_tfi": mae_disagree,
            "rmse_disagree_tfi": rmse_disagree,
            "mae_rmse_select_same": mae_rmse_same,
            "rmse_direction_correct": rmse_direction,
        }
        summary.append(entry)

        flag = "SAME" if mae_rmse_same else "DIFF"
        print(f"  {asset:12s} MAE-best={mae_best:15s} RMSE-best={rmse_best:15s} "
              f"TFI-best={tfi_best:15s} [{flag}]")

    # 汇总统计
    n_total = len(summary)
    n_mae_disagree = sum(1 for s in summary if s["mae_disagree_tfi"])
    n_rmse_disagree = sum(1 for s in summary if s["rmse_disagree_tfi"])
    n_mae_rmse_same = sum(1 for s in summary if s["mae_rmse_select_same"])
    n_rmse_direction = sum(
        1 for s in summary
        if s["rmse_disagree_tfi"] and s["rmse_direction_correct"]
    )
    n_rmse_disagree_cases = sum(1 for s in summary if s["rmse_disagree_tfi"])

    result = {
        "config": {
            "models": model_names,
            "n_assets": n_total,
            "context_length": CONTEXT_LENGTH,
            "horizon": HORIZON,
            "test_ratio": TEST_RATIO,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "per_asset": per_asset_results,
        "summary": summary,
        "aggregate": {
            "n_total": n_total,
            "mae_vs_tfi_disagree": n_mae_disagree,
            "rmse_vs_tfi_disagree": n_rmse_disagree,
            "mae_rmse_select_same_model": n_mae_rmse_same,
            "rmse_direction_consistent": n_rmse_direction,
            "rmse_direction_total": n_rmse_disagree_cases,
            "interpretation": (
                "MAE and RMSE select the same model on most assets, "
                "and RMSE-based selection shows similar disagreement with TFI."
                if n_mae_rmse_same > n_total * 0.7
                else "MAE and RMSE select different models on a substantial fraction of assets."
            ),
        },
    }

    print(f"\n汇总:")
    print(f"  MAE vs TFI disagree: {n_mae_disagree}/{n_total}")
    print(f"  RMSE vs TFI disagree: {n_rmse_disagree}/{n_total}")
    print(f"  MAE & RMSE select same model: {n_mae_rmse_same}/{n_total}")
    print(f"  RMSE direction consistent: {n_rmse_direction}/{n_rmse_disagree_cases}")

    out_path = RESULTS_DIR / "rmse_sensitivity.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
