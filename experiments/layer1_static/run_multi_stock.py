#!/usr/bin/env python3
"""
多股票实验: 在 S&P 500 个股上运行 CRE 评估。

所有个股共享 S&P 500 指数的 VIX regime 边界 (市场级 regime)。
每只股票提供独立的 transition 评估样本, 大幅增加统计 power。

运行: python experiments/layer1_static/run_multi_stock.py [--n_stocks 20] [--quick]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cre.regime_detection import detect_regimes_vix_anchor, build_regime_result
from cre.splits import generate_all_windows
from cre.metrics import compute_tfi, compute_ranking_disagreement, compute_deployment_regret
from cre.standard_eval import compute_standard_global_mae
from cre.bootstrap import transition_event_bootstrap

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SP500_STOCKS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "JPM", "V", "XOM", "PG", "MA", "HD", "CVX",
    "MRK", "LLY", "ABBV", "PEP", "KO", "COST", "WMT", "MCD",
    "CSCO", "TMO", "ACN", "ABT", "CRM", "LIN", "DHR", "ADBE",
    "CMCSA", "NKE", "TXN", "NEE", "PM", "BMY", "ORCL", "UNP",
    "RTX", "HON", "QCOM", "LOW", "UPS", "AMGN", "INTC", "BA",
    "NVDA", "AVGO",
]


def load_model(model_name, horizon, device="cpu"):
    """加载模型 (一次只加载一个)。"""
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


def run_multi_stock_experiment(
    model_names: list[str],
    n_stocks: int = 20,
    context_length: int = 128,
    horizon: int = 5,
    device: str = "cpu",
):
    """
    在 S&P 500 指数 + n_stocks 只个股上运行完整 CRE 评估。
    所有序列共享指数的 VIX regime 边界。
    """
    # ===== 下载数据 =====
    print("="*60)
    print(f"下载数据: S&P 500 指数 + VIX + {n_stocks} 只个股...")
    tickers = ["^GSPC", "^VIX"] + SP500_STOCKS[:n_stocks]
    raw = yf.download(tickers, start="2015-01-01", end="2025-12-31", progress=False)
    prices_df = raw["Close"].dropna(axis=0, how="all")

    index_prices = prices_df["^GSPC"].dropna().values.astype(float)
    vix_values = prices_df["^VIX"].dropna().values.astype(float)
    common_len = min(len(index_prices), len(vix_values))
    index_prices = index_prices[:common_len]
    vix_values = vix_values[:common_len]

    stock_tickers = [t for t in SP500_STOCKS[:n_stocks] if t in prices_df.columns]
    print(f"序列长度: {common_len}, 可用个股: {len(stock_tickers)}")

    # ===== Regime Detection (市场级, VIX anchor) =====
    print("\n[1] Regime Detection (VIX > 25, min_regime=30)...")
    changepoints = detect_regimes_vix_anchor(vix_values, threshold=25, min_regime_length=30)
    regime_result = build_regime_result(common_len, changepoints, window_half_width=10)
    print(f"  {regime_result.n_regimes} regimes, {len(changepoints)} transitions")

    # ===== Val/Test 分离 =====
    n_trans = len(changepoints)
    val_count = max(1, int(n_trans * 0.6))
    val_t_indices = list(range(val_count))
    test_t_indices = list(range(val_count, n_trans))
    print(f"  Val: {len(val_t_indices)} transitions, Test: {len(test_t_indices)} transitions")

    # ===== 准备所有序列 =====
    all_series = {"SP500_Index": index_prices}
    for ticker in stock_tickers:
        s = prices_df[ticker].values.astype(float)
        valid = ~np.isnan(s[:common_len])
        if valid.sum() > common_len * 0.8:
            filled = pd.Series(s[:common_len]).ffill().bfill().values
            all_series[ticker] = filled

    print(f"  总序列数: {len(all_series)} (指数 + {len(all_series)-1} 只个股)")

    # ===== 逐模型评估 =====
    model_aggregates = {}

    for model_name in model_names:
        print(f"\n{'='*60}")
        print(f"[2] 模型: {model_name}")
        t0 = time.time()
        model = load_model(model_name, horizon, device)

        # 每只股票的结果
        per_stock_tfi = []
        per_stock_std_mae = []
        per_stock_test_trans_errors = []

        for s_name, s_prices in all_series.items():
            # 生成评估窗口
            windows = generate_all_windows(
                regime_result, len(s_prices),
                context_length=context_length, horizon=horizon, stride=horizon,
            )

            # CR-Same 误差
            same_errors = evaluate_on_windows(model, s_prices, windows["cr_same"], horizon)

            # CR-Transition 误差
            trans_errors = evaluate_on_windows(model, s_prices, windows["cr_transition"], horizon)

            # TFI
            if same_errors and trans_errors:
                tfi = compute_tfi(np.array(trans_errors), np.array(same_errors))
                per_stock_tfi.append(tfi)

            # Standard Global MAE
            std_result = compute_standard_global_mae(
                model, s_prices, context_length=context_length,
                horizon=horizon, test_ratio=0.2, stride=horizon,
            )
            if not np.isnan(std_result["global_mae"]):
                per_stock_std_mae.append(std_result["global_mae"])

            # Test transition 误差 (按 transition index 分)
            for w in windows["cr_transition"]:
                if w.transition_idx in test_t_indices:
                    ctx = s_prices[w.context_start:w.context_end]
                    tgt = s_prices[w.target_start:w.target_end]
                    if len(ctx) >= 10 and len(tgt) >= horizon:
                        try:
                            pred = model.predict(ctx, horizon)[:len(tgt)]
                            mae = float(np.mean(np.abs(pred - tgt[:len(pred)])))
                            per_stock_test_trans_errors.append(mae)
                        except Exception:
                            pass

        # 汇总
        agg = {
            "mean_tfi": float(np.mean(per_stock_tfi)) if per_stock_tfi else float("nan"),
            "std_tfi": float(np.std(per_stock_tfi)) if per_stock_tfi else float("nan"),
            "n_stocks_with_tfi": len(per_stock_tfi),
            "mean_std_mae": float(np.mean(per_stock_std_mae)) if per_stock_std_mae else float("nan"),
            "std_std_mae": float(np.std(per_stock_std_mae)) if per_stock_std_mae else float("nan"),
            "mean_test_trans_mae": float(np.mean(per_stock_test_trans_errors)) if per_stock_test_trans_errors else float("nan"),
            "n_test_trans_windows": len(per_stock_test_trans_errors),
            "per_stock_tfi": per_stock_tfi,
            "test_trans_errors_flat": per_stock_test_trans_errors,
            "inference_time_s": time.time() - t0,
        }

        print(f"  Mean TFI: {agg['mean_tfi']:.4f} +/- {agg['std_tfi']:.4f} (n={agg['n_stocks_with_tfi']})")
        print(f"  Mean Std MAE: {agg['mean_std_mae']:.2f} +/- {agg['std_std_mae']:.2f}")
        print(f"  Test transition windows: {agg['n_test_trans_windows']}")
        print(f"  Time: {agg['inference_time_s']:.1f}s")

        if hasattr(model, "release"):
            model.release()

        model_aggregates[model_name] = agg

    # ===== Ranking Disagreement (跨股票聚合) =====
    print(f"\n{'='*60}")
    print("[3] Ranking Disagreement (multi-stock aggregate)...")

    valid = {m: a for m, a in model_aggregates.items()
             if not np.isnan(a["mean_std_mae"]) and not np.isnan(a["mean_tfi"])}

    if len(valid) >= 2:
        mae_dict = {m: a["mean_std_mae"] for m, a in valid.items()}
        tfi_dict = {m: a["mean_tfi"] for m, a in valid.items()}
        ranking = compute_ranking_disagreement(mae_dict, tfi_dict)

        print(f"  Kendall tau: {ranking['kendall_tau']:.4f} (p={ranking['p_value']:.4f})")
        print(f"  Rank Inversion Rate: {ranking['rank_inversion_rate']:.2%}")
        print(f"  MAE Ranking: {ranking['mae_ranking']}")
        print(f"  TFI Ranking: {ranking['tfi_ranking']}")

        # Bootstrap CI on TFI ranking (用 per-stock TFI 做 bootstrap)
        for m_name, agg in valid.items():
            tfi_list = agg["per_stock_tfi"]
            if len(tfi_list) >= 5:
                ci = transition_event_bootstrap(
                    tfi_list, statistic_fn=np.mean,
                    n_iterations=1000, ci_level=0.95,
                )
                print(f"  {m_name} TFI 95% CI: [{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}]")

    # ===== Deployment Regret =====
    print(f"\n{'='*60}")
    print("[4] Deployment Regret...")

    mae_best = min(valid, key=lambda m: valid[m]["mean_std_mae"])
    tfi_best = min(valid, key=lambda m: valid[m]["mean_tfi"])
    print(f"  MAE-best: {mae_best} (MAE={valid[mae_best]['mean_std_mae']:.2f})")
    print(f"  TFI-best: {tfi_best} (TFI={valid[tfi_best]['mean_tfi']:.4f})")

    if mae_best != tfi_best:
        mae_best_errors = valid[mae_best]["test_trans_errors_flat"]
        tfi_best_errors = valid[tfi_best]["test_trans_errors_flat"]
        n_common = min(len(mae_best_errors), len(tfi_best_errors))
        if n_common > 0:
            regret = compute_deployment_regret(
                {mae_best: mae_best_errors[:n_common],
                 tfi_best: tfi_best_errors[:n_common]},
                mae_best, tfi_best,
            )
            print(f"  MRDR: {regret['mrdr_percent']:.2f}%")
            print(f"  MADR: {regret['madr']:.4f}")
            print(f"  N test windows: {n_common}")
    else:
        print(f"  MAE-best == TFI-best, no regret")

    # ===== 保存 =====
    output = {
        "config": {
            "n_stocks": len(all_series) - 1,
            "stock_tickers": list(all_series.keys()),
            "regime_method": "VIX > 25, min_regime=30",
            "changepoints": changepoints,
            "n_regimes": regime_result.n_regimes,
            "context_length": context_length,
            "horizon": horizon,
            "models": model_names,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "models": {
            m: {k: v for k, v in a.items()
                if k not in ("per_stock_tfi", "test_trans_errors_flat")}
            for m, a in model_aggregates.items()
        },
        "ranking": ranking if len(valid) >= 2 else None,
    }

    output_path = RESULTS_DIR / "multi_stock_experiment.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果保存到 {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_stocks", type=int, default=20)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        models = ["chronos-t5-tiny", "arima", "ets"]
        n = min(args.n_stocks, 5)
    else:
        models = ["chronos-t5-tiny", "chronos-t5-base", "arima", "ets"]
        n = args.n_stocks

    run_multi_stock_experiment(
        model_names=models, n_stocks=n,
        context_length=128, horizon=5, device="cpu",
    )
