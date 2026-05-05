#!/usr/bin/env python3
"""
Adaptation Lag (AL) 分析。

对每个 (模型, 资产, transition event), 计算 transition 后模型误差的恢复速度。
AL = 首次 rolling MAE <= threshold * baseline_MAE 的步数。

输出:
  - results/al_analysis.json: 逐资产逐模型的 AL 值
  - results/al_analysis.json 内含 threshold sweep {1.2, 1.5, 2.0}

运行: python experiments/layer1_static/run_al_analysis.py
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

from cre.regime_detection import detect_regimes_vix_anchor, build_regime_result
from cre.metrics import compute_al

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 同 per_stock_analysis 的配置
SP500_STOCKS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "JPM", "V", "XOM", "PG", "MA", "HD", "CVX",
    "MRK", "LLY", "ABBV", "PEP",
]

AL_THRESHOLDS = [1.2, 1.5, 2.0]
ROLLING_WINDOW = 10


def load_model(model_name, horizon, device="cpu", train_series=None, context_length=128):
    """
    加载模型。

    参数:
        model_name: 模型名称
        horizon: 预测步数
        device: 推理设备
        train_series: 训练数据 (仅 PatchTST 需要)
        context_length: 上下文长度 (仅 PatchTST/Moirai 需要)
    """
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
            device=device, context_length=context_length, num_samples=20,
        )
    elif model_name == "PatchTST":
        from models.patchtst_wrapper import PatchTSTForecaster
        model = PatchTSTForecaster(
            context_length=context_length, horizon=horizon,
            device=device, epochs=100, lr=1e-3,
        )
        if train_series is not None:
            model.train_model(train_series, val_ratio=0.1)
        else:
            raise ValueError("PatchTST requires train_series")
        return model
    elif model_name == "arima":
        from models.arima_wrapper import ARIMAForecaster
        return ARIMAForecaster()
    elif model_name == "ets":
        from models.ets_wrapper import ETSForecaster
        return ETSForecaster()
    else:
        raise ValueError(f"Unknown: {model_name}")


def compute_post_transition_errors(model, series, cp, tw_end, next_cp_or_end,
                                   context_length, horizon, stride=1):
    """
    计算 transition 结束后, 新 regime 内每个预测点的 MAE。

    参数:
        model: 预测模型
        series: 完整时序数据
        cp: 变点位置
        tw_end: transition window 结束位置
        next_cp_or_end: 下一个变点位置 (或序列末尾)
        context_length: 模型 context 长度
        horizon: 预测步数
        stride: 预测点之间的步长 (AL 分析用 stride=1)

    返回:
        list[float]: 每个预测点的 MAE, 按时间顺序排列
    """
    errors = []
    for t in range(tw_end, next_cp_or_end - horizon, stride):
        ctx_start = t - context_length
        if ctx_start < 0:
            continue

        context = series[ctx_start:t]
        target = series[t:t + horizon]

        try:
            pred = model.predict(context, horizon)[:len(target)]
            mae = float(np.mean(np.abs(pred - target[:len(pred)])))
            errors.append(mae)
        except Exception:
            continue

    return errors


def compute_baseline_mae_for_regime(model, series, regime_stable_start,
                                    regime_stable_end, context_length,
                                    horizon, stride=5):
    """
    计算新 regime 的 stable 区间基线 MAE。

    在 stable 区间内做稀疏采样 (stride=5), 取平均。
    """
    errors = []
    for t in range(regime_stable_start, regime_stable_end - horizon, stride):
        ctx_start = t - context_length
        if ctx_start < 0:
            continue

        context = series[ctx_start:t]
        target = series[t:t + horizon]

        try:
            pred = model.predict(context, horizon)[:len(target)]
            mae = float(np.mean(np.abs(pred - target[:len(pred)])))
            errors.append(mae)
        except Exception:
            continue

    return float(np.mean(errors)) if errors else float("nan")


def run_al_analysis(
    model_names: list[str],
    n_stocks: int = 20,
    context_length: int = 128,
    horizon: int = 5,
    device: str = "cpu",
):
    """
    计算所有模型 x 所有资产 x 所有 transition 的 AL 值。
    """
    print("=" * 60)
    print("Adaptation Lag (AL) 分析")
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

    # Regime detection
    changepoints = detect_regimes_vix_anchor(vix_values, threshold=25, min_regime_length=30)
    regime_result = build_regime_result(common_len, changepoints, window_half_width=10)
    n_transitions = len(changepoints)
    print(f"Regimes: {regime_result.n_regimes}, Transitions: {n_transitions}")
    print(f"Changepoints: {changepoints}")

    # 准备序列 (先只做 S&P 500 + 少量个股)
    all_series = {"SP500_Index": index_prices}
    for ticker in SP500_STOCKS[:n_stocks]:
        if ticker in prices_df.columns:
            s = prices_df[ticker].values.astype(float)
            filled = pd.Series(s[:common_len]).ffill().bfill().values
            valid_ratio = (~np.isnan(s[:common_len])).sum() / common_len
            if valid_ratio > 0.8:
                all_series[ticker] = filled
    print(f"可用序列: {len(all_series)}")

    # 为每个 transition, 定义 post-transition 区间边界
    transition_boundaries = []
    for t_idx in range(n_transitions):
        cp = changepoints[t_idx]
        tw_start, tw_end = regime_result.transition_windows[t_idx]

        # 下一个变点 (或序列末尾)
        next_cp = changepoints[t_idx + 1] if t_idx + 1 < n_transitions else common_len

        # stable 区间: transition window 结束后到下一个 transition window 之前
        if t_idx + 1 < n_transitions:
            next_tw_start = regime_result.transition_windows[t_idx + 1][0]
        else:
            next_tw_start = common_len

        # 基线计算区间: 新 regime 的后半段 (避开刚进入新 regime 的适应期)
        regime_len = next_tw_start - tw_end
        baseline_start = tw_end + max(regime_len // 2, ROLLING_WINDOW * 2)
        baseline_end = next_tw_start

        transition_boundaries.append({
            "cp": cp,
            "tw_end": tw_end,
            "post_end": next_tw_start,
            "baseline_start": baseline_start,
            "baseline_end": baseline_end,
        })

    print(f"\nTransition boundaries:")
    for i, tb in enumerate(transition_boundaries):
        print(f"  T{i}: cp={tb['cp']}, post=[{tb['tw_end']}, {tb['post_end']}), "
              f"baseline=[{tb['baseline_start']}, {tb['baseline_end']})")

    # 逐模型逐序列计算 AL
    # al_data[model][stock][transition_idx][threshold] = AL value
    al_data = {}

    # PatchTST 训练数据: S&P 500 前 60%
    patchtst_train_end = int(common_len * 0.6)
    patchtst_train_data = index_prices[:patchtst_train_end]

    for model_name in model_names:
        print(f"\n{'=' * 60}")
        print(f"模型: {model_name}")
        t0 = time.time()
        train_series = patchtst_train_data if model_name == "PatchTST" else None
        model = load_model(
            model_name, horizon, device,
            train_series=train_series, context_length=context_length,
        )

        al_data[model_name] = {}

        for s_idx, (s_name, s_prices) in enumerate(all_series.items()):
            al_data[model_name][s_name] = {}

            for t_idx, tb in enumerate(transition_boundaries):
                # 跳过 baseline 区间太短的 transition
                if tb["baseline_end"] - tb["baseline_start"] < ROLLING_WINDOW * 2:
                    al_data[model_name][s_name][f"T{t_idx}"] = {
                        "note": "baseline too short",
                    }
                    continue

                # 计算基线 MAE
                baseline_mae = compute_baseline_mae_for_regime(
                    model, s_prices,
                    tb["baseline_start"], tb["baseline_end"],
                    context_length, horizon, stride=5,
                )

                if np.isnan(baseline_mae) or baseline_mae < 1e-10:
                    al_data[model_name][s_name][f"T{t_idx}"] = {
                        "note": "invalid baseline",
                        "baseline_mae": float(baseline_mae),
                    }
                    continue

                # 计算 post-transition 误差 (stride=5 加速, 对 AL 精度影响可忽略)
                post_errors = compute_post_transition_errors(
                    model, s_prices, tb["cp"], tb["tw_end"],
                    tb["post_end"], context_length, horizon,
                    stride=5,
                )

                if len(post_errors) < ROLLING_WINDOW:
                    al_data[model_name][s_name][f"T{t_idx}"] = {
                        "note": "too few post-transition steps",
                        "n_steps": len(post_errors),
                    }
                    continue

                # AL sweep across thresholds
                al_values = {}
                for threshold in AL_THRESHOLDS:
                    al_val = compute_al(
                        np.array(post_errors),
                        baseline_mae,
                        threshold=threshold,
                        rolling_window=ROLLING_WINDOW,
                    )
                    al_values[str(threshold)] = al_val

                al_data[model_name][s_name][f"T{t_idx}"] = {
                    "baseline_mae": baseline_mae,
                    "n_post_steps": len(post_errors),
                    "al_values": al_values,
                    "mean_post_error_first_20": float(np.mean(post_errors[:20])),
                    "mean_post_error_last_20": float(np.mean(post_errors[-20:])) if len(post_errors) >= 20 else float("nan"),
                }

            if (s_idx + 1) % 5 == 0:
                print(f"  {s_idx + 1}/{len(all_series)} stocks done")

        if hasattr(model, "release"):
            model.release()
        elapsed = time.time() - t0
        print(f"  完成, 耗时 {elapsed:.0f}s")

    # 汇总统计
    print(f"\n{'=' * 60}")
    print("AL 汇总统计")
    print("=" * 60)

    summary = {}
    for model_name in model_names:
        model_als = {str(t): [] for t in AL_THRESHOLDS}

        for s_name in all_series:
            for t_idx in range(n_transitions):
                entry = al_data[model_name].get(s_name, {}).get(f"T{t_idx}", {})
                if "al_values" in entry:
                    for t_str, al_val in entry["al_values"].items():
                        model_als[t_str].append(al_val)

        model_summary = {}
        for t_str, al_vals in model_als.items():
            if al_vals:
                model_summary[f"threshold_{t_str}"] = {
                    "mean_al": float(np.mean(al_vals)),
                    "median_al": float(np.median(al_vals)),
                    "std_al": float(np.std(al_vals)),
                    "min_al": int(np.min(al_vals)),
                    "max_al": int(np.max(al_vals)),
                    "n_samples": len(al_vals),
                }

        summary[model_name] = model_summary
        print(f"\n{model_name}:")
        for t_str, stats in model_summary.items():
            print(f"  {t_str}: median AL = {stats['median_al']:.0f} steps, "
                  f"mean = {stats['mean_al']:.1f}, "
                  f"range = [{stats['min_al']}, {stats['max_al']}], "
                  f"n = {stats['n_samples']}")

    # 保存
    output = {
        "config": {
            "models": model_names,
            "n_stocks": len(all_series),
            "stock_names": list(all_series.keys()),
            "regime_method": "VIX > 25, min_regime=30",
            "changepoints": changepoints,
            "n_transitions": n_transitions,
            "context_length": context_length,
            "horizon": horizon,
            "al_thresholds": AL_THRESHOLDS,
            "rolling_window": ROLLING_WINDOW,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "summary": summary,
        "per_stock_detail": al_data,
    }

    output_path = RESULTS_DIR / "al_analysis.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果保存到 {output_path}")

    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="+",
        default=["chronos-t5-tiny", "chronos-t5-base", "moirai-small", "PatchTST", "arima", "ets"],
        help="要评估的模型列表",
    )
    parser.add_argument("--n_stocks", type=int, default=20)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    run_al_analysis(
        model_names=args.models,
        n_stocks=args.n_stocks,
        context_length=128,
        horizon=5,
        device=args.device,
    )
