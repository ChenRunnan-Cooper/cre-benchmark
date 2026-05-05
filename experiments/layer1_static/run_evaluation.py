#!/usr/bin/env python3
"""
Layer 1 主实验: 所有 static models x 两个领域 x 三种 splits。

这是论文主表的数据来源。
运行方式: python experiments/layer1_static/run_evaluation.py
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# 项目根目录加入 path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cre.regime_detection import detect_regimes_pelt, build_regime_result
from cre.splits import generate_all_windows
from cre.metrics import compute_tfi, compute_al, compute_ranking_disagreement, compute_deployment_regret

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_model(model_name: str, horizon: int, device: str = "cpu"):
    """
    根据名字加载模型。一次只加载一个, 用完释放。

    参数:
        model_name: 模型标识
        horizon: 预测步数 (PatchTST 需要)
        device: 推理设备

    返回:
        BaseForecaster 实例
    """
    if model_name == "chronos-t5-base":
        from models.chronos_wrapper import ChronosForecaster
        return ChronosForecaster(model_id="amazon/chronos-t5-base", device=device)

    elif model_name == "chronos-bolt-base":
        from models.chronos_wrapper import ChronosForecaster
        return ChronosForecaster(model_id="amazon/chronos-bolt-base", device=device)

    elif model_name == "timesfm":
        from models.timesfm_wrapper import TimesFMForecaster
        return TimesFMForecaster(device=device)

    elif model_name == "arima":
        from models.arima_wrapper import ARIMAForecaster
        return ARIMAForecaster()

    elif model_name == "ets":
        from models.ets_wrapper import ETSForecaster
        return ETSForecaster()

    elif model_name == "patchtst":
        from models.patchtst_wrapper import PatchTSTForecaster
        return PatchTSTForecaster(horizon=horizon, device=device)

    else:
        raise ValueError(f"未知模型: {model_name}")


def evaluate_model_on_windows(
    model,
    series: np.ndarray,
    windows: list,
    horizon: int,
) -> list[float]:
    """
    在给定的评估窗口上运行模型推理, 返回每个窗口的 MAE。

    参数:
        model: BaseForecaster 实例
        series: 完整时序数据
        windows: EvalWindow 列表
        horizon: 预测步数

    返回:
        每个窗口的 MAE 列表
    """
    errors = []
    for win in windows:
        context = series[win.context_start:win.context_end]
        target = series[win.target_start:win.target_end]

        if len(context) < 10 or len(target) < horizon:
            continue

        try:
            pred = model.predict(context, horizon)
            pred = pred[:len(target)]
            mae = float(np.mean(np.abs(pred - target[:len(pred)])))
            errors.append(mae)
        except Exception as e:
            print(f"  推理失败 (window {win.context_start}-{win.target_end}): {e}")
            continue

    return errors


def run_single_domain(
    domain_name: str,
    series: np.ndarray,
    model_names: list[str],
    horizon: int,
    context_length: int = 512,
    transition_window_half_width: int = 10,
    device: str = "cpu",
    patchtst_train_series: np.ndarray = None,
) -> dict:
    """
    在单个领域上运行完整评估。

    参数:
        domain_name: 领域名 (如 "finance" / "energy")
        series: 时序数据 (一维)
        model_names: 要评估的模型列表
        horizon: 预测步数
        context_length: 模型 context 长度
        transition_window_half_width: transition 窗口半宽
        device: 推理设备
        patchtst_train_series: PatchTST 训练数据 (如需要)

    返回:
        评估结果 dict
    """
    print(f"\n{'='*60}")
    print(f"领域: {domain_name}, 序列长度: {len(series)}, horizon: {horizon}")
    print(f"{'='*60}")

    # 1. Regime Detection
    print("\n[Step 1] Regime Detection (PELT)...")
    changepoints = detect_regimes_pelt(series)
    regime_result = build_regime_result(
        len(series), changepoints, window_half_width=transition_window_half_width
    )
    print(f"  检测到 {regime_result.n_regimes} 个 regime, {len(changepoints)} 个变点")
    print(f"  Stable 步数: {regime_result.stable_mask.sum()}, "
          f"Transition 步数: {regime_result.transition_mask.sum()}")

    # 2. Generate Splits
    print("\n[Step 2] 生成评估窗口...")
    all_windows = generate_all_windows(
        regime_result, len(series),
        context_length=context_length,
        horizon=horizon,
        stride=horizon,
    )
    for split_type, wins in all_windows.items():
        print(f"  {split_type}: {len(wins)} 个窗口")

    # 3. 逐模型评估
    results = {}
    for model_name in model_names:
        print(f"\n[Step 3] 评估模型: {model_name}")
        t0 = time.time()

        model = load_model(model_name, horizon=horizon, device=device)

        # PatchTST 需要先训练
        if model_name == "patchtst" and patchtst_train_series is not None:
            print("  训练 PatchTST...")
            model.train_model(patchtst_train_series)

        model_results = {}
        for split_type, windows in all_windows.items():
            if len(windows) == 0:
                model_results[split_type] = {"errors": [], "mean_mae": float("nan")}
                continue

            errors = evaluate_model_on_windows(model, series, windows, horizon)
            mean_mae = float(np.mean(errors)) if errors else float("nan")
            model_results[split_type] = {
                "errors": errors,
                "mean_mae": mean_mae,
                "n_windows": len(errors),
            }
            print(f"  {split_type}: MAE = {mean_mae:.6f} ({len(errors)} windows)")

        # 计算 TFI
        transition_errors = model_results.get("cr_transition", {}).get("errors", [])
        stable_errors = model_results.get("cr_same", {}).get("errors", [])

        if transition_errors and stable_errors:
            tfi = compute_tfi(np.array(transition_errors), np.array(stable_errors))
        else:
            tfi = float("nan")
        model_results["tfi"] = tfi
        print(f"  TFI = {tfi:.4f}")

        # 计算全局 MAE (所有 splits 混合)
        all_errors = []
        for sr in model_results.values():
            if isinstance(sr, dict) and "errors" in sr:
                all_errors.extend(sr["errors"])
        global_mae = float(np.mean(all_errors)) if all_errors else float("nan")
        model_results["global_mae"] = global_mae

        elapsed = time.time() - t0
        print(f"  耗时: {elapsed:.1f}s")

        # 释放模型
        if hasattr(model, "release"):
            model.release()

        results[model_name] = model_results

    # 4. Ranking Disagreement
    global_mae_dict = {m: r["global_mae"] for m, r in results.items() if not np.isnan(r["global_mae"])}
    tfi_dict = {m: r["tfi"] for m, r in results.items() if not np.isnan(r["tfi"])}

    if len(global_mae_dict) >= 2 and len(tfi_dict) >= 2:
        ranking = compute_ranking_disagreement(global_mae_dict, tfi_dict)
        print(f"\n[Step 4] Ranking Disagreement:")
        print(f"  Kendall tau = {ranking['kendall_tau']:.4f} (p = {ranking['p_value']:.4f})")
        print(f"  Rank Inversion Rate = {ranking['rank_inversion_rate']:.2%}")
        print(f"  MAE Ranking: {ranking['mae_ranking']}")
        print(f"  TFI Ranking: {ranking['tfi_ranking']}")
        results["_ranking"] = ranking

    return results


if __name__ == "__main__":
    # 快速 sanity check: 用少量数据和轻量模型
    import yfinance as yf

    print("下载金融数据...")
    data = yf.download("^GSPC", start="2020-01-01", end="2025-01-01", progress=False)
    prices = data["Close"].dropna().squeeze().values.astype(float)
    returns = np.diff(np.log(prices))

    # 先只用轻量模型做 sanity check
    results = run_single_domain(
        domain_name="finance_sanity_check",
        series=returns,
        model_names=["arima", "ets"],
        horizon=5,
        context_length=100,
        device="cpu",
    )

    # 保存结果
    output_file = RESULTS_DIR / "sanity_check.json"
    serializable = {}
    for k, v in results.items():
        if isinstance(v, dict):
            serializable[k] = {kk: vv for kk, vv in v.items() if kk != "errors"}
    with open(output_file, "w") as f:
        json.dump(serializable, f, indent=2, default=str)
    print(f"\n结果已保存到 {output_file}")
