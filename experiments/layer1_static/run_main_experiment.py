#!/usr/bin/env python3
"""
Layer 1 正式实验: 金融领域 x 多模型 x val-select/test-regret。

这是论文主表的数据来源。
完整实现 CRE protocol: regime detection -> splits -> 推理 -> TFI/AL -> MRDR。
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

from cre.regime_detection import (
    detect_regimes_vix_anchor,
    build_regime_result,
)
from cre.splits import generate_all_windows, EvalWindow
from cre.metrics import (
    compute_tfi,
    compute_al,
    compute_ranking_disagreement,
    compute_deployment_regret,
)
from cre.standard_eval import compute_standard_global_mae

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model_on_windows(model, series, windows, horizon):
    """
    在给定窗口上运行推理, 返回每个窗口的 MAE。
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
            print(f"    推理失败: {e}")
            continue
    return errors


def split_transitions_val_test(regime_result, val_ratio=0.6):
    """
    按时间顺序把 transition events 分为 val 和 test。

    参数:
        regime_result: RegimeResult
        val_ratio: 前 val_ratio 的 transitions 做 val

    返回:
        (val_transition_indices, test_transition_indices)
    """
    n_transitions = len(regime_result.transition_windows)
    val_count = max(1, int(n_transitions * val_ratio))
    val_indices = list(range(val_count))
    test_indices = list(range(val_count, n_transitions))
    return val_indices, test_indices


def run_finance_experiment(
    model_names: list[str],
    context_length: int = 128,
    horizon: int = 5,
    device: str = "cpu",
):
    """
    金融领域完整实验。

    参数:
        model_names: 模型名列表
        context_length: context 长度
        horizon: 预测步数
        device: 推理设备
    """
    # ===== 数据下载 =====
    print("="*60)
    print("下载金融数据...")
    sp_data = yf.download("^GSPC", start="2015-01-01", end="2025-12-31", progress=False)
    vix_data = yf.download("^VIX", start="2015-01-01", end="2025-12-31", progress=False)

    common_dates = sp_data.index.intersection(vix_data.index)
    sp_prices = sp_data.loc[common_dates, "Close"].squeeze().values.astype(float)
    vix_values = vix_data.loc[common_dates, "Close"].squeeze().values.astype(float)
    print(f"序列长度: {len(sp_prices)} 个交易日")

    # ===== Regime Detection (VIX anchor, 主方案) =====
    print("\n[1] Regime Detection (VIX > 25, min_regime=30)...")
    changepoints = detect_regimes_vix_anchor(vix_values, threshold=25, min_regime_length=30)
    regime_result = build_regime_result(len(sp_prices), changepoints, window_half_width=10)
    print(f"  Regime 数: {regime_result.n_regimes}, 变点: {changepoints}")
    print(f"  Stable: {regime_result.stable_mask.sum()}, Transition: {regime_result.transition_mask.sum()}")

    # ===== Val/Test 分离 =====
    val_t_indices, test_t_indices = split_transitions_val_test(regime_result, val_ratio=0.6)
    print(f"\n[2] Val/Test 分离: {len(val_t_indices)} val transitions, {len(test_t_indices)} test transitions")

    # ===== 生成评估窗口 =====
    print("\n[3] 生成评估窗口...")
    all_windows = generate_all_windows(
        regime_result, len(sp_prices),
        context_length=context_length, horizon=horizon, stride=horizon,
    )
    for k, v in all_windows.items():
        print(f"  {k}: {len(v)} 个窗口")

    # 把 cr_transition 窗口按 val/test 分开
    val_transition_windows = [
        w for w in all_windows["cr_transition"]
        if w.transition_idx in val_t_indices
    ]
    test_transition_windows = [
        w for w in all_windows["cr_transition"]
        if w.transition_idx in test_t_indices
    ]
    print(f"  cr_transition (val): {len(val_transition_windows)}")
    print(f"  cr_transition (test): {len(test_transition_windows)}")

    # ===== 逐模型评估 =====
    all_results = {}

    for model_name in model_names:
        print(f"\n{'='*60}")
        print(f"[4] 评估模型: {model_name}")
        t0 = time.time()

        # 加载模型
        model = _load_model(model_name, horizon, device)

        # PatchTST 训练: 截止点必须在所有 val transition 之前, 防止 leakage
        if model_name == "patchtst":
            if regime_result.transition_windows:
                # 截止到第一个 val transition window 的起点之前
                first_val_tw_start = regime_result.transition_windows[0][0]
                patchtst_train_end = first_val_tw_start
            else:
                patchtst_train_end = int(len(sp_prices) * 0.6)

            train_data = sp_prices[:patchtst_train_end]
            print(f"    训练 PatchTST (instance norm, train_end={patchtst_train_end}, "
                  f"训练步数={len(train_data)}, 占比={len(train_data)/len(sp_prices):.1%})...")
            model.train_model(train_data)

        model_result = {}

        # CR-Same 误差
        same_errors = evaluate_model_on_windows(
            model, sp_prices, all_windows["cr_same"], horizon
        )
        model_result["cr_same_mae"] = float(np.mean(same_errors)) if same_errors else float("nan")
        model_result["cr_same_n"] = len(same_errors)

        # CR-Transition 误差 (全部)
        transition_errors_all = evaluate_model_on_windows(
            model, sp_prices, all_windows["cr_transition"], horizon
        )
        model_result["cr_transition_mae"] = float(np.mean(transition_errors_all)) if transition_errors_all else float("nan")
        model_result["cr_transition_n"] = len(transition_errors_all)

        # TFI
        if same_errors and transition_errors_all:
            model_result["tfi"] = compute_tfi(
                np.array(transition_errors_all), np.array(same_errors)
            )
        else:
            model_result["tfi"] = float("nan")

        # CR-Cross 误差
        cross_errors = evaluate_model_on_windows(
            model, sp_prices, all_windows["cr_cross"], horizon
        )
        model_result["cr_cross_mae"] = float(np.mean(cross_errors)) if cross_errors else float("nan")

        # 标准全局 MAE (独立于 CRE 的传统评估, 用 chronological holdout)
        # 这是论文中"传统评估指标"的代表, 与 CRE splits 完全独立
        print("    计算 standard global MAE (chronological holdout)...")
        std_eval = compute_standard_global_mae(
            model, sp_prices,
            context_length=context_length, horizon=horizon,
            test_ratio=0.2, stride=horizon,
        )
        model_result["standard_global_mae"] = std_eval["global_mae"]
        model_result["standard_global_mae_n"] = std_eval["n_windows"]

        # 旧的混合 MAE 保留但重命名, 不再作为 "global MAE"
        all_errors = same_errors + cross_errors + transition_errors_all
        model_result["cre_mixed_mae"] = float(np.mean(all_errors)) if all_errors else float("nan")

        # Val transition 误差 (用于选 TFI-best)
        val_t_errors = evaluate_model_on_windows(
            model, sp_prices, val_transition_windows, horizon
        )
        model_result["val_transition_mae"] = float(np.mean(val_t_errors)) if val_t_errors else float("nan")

        # Val TFI (用于在 val 上选 TFI-best 模型)
        if same_errors and val_t_errors:
            model_result["val_tfi"] = compute_tfi(np.array(val_t_errors), np.array(same_errors))
        else:
            model_result["val_tfi"] = float("nan")

        # Test transition 误差 (用于计算 deployment regret)
        test_t_errors = evaluate_model_on_windows(
            model, sp_prices, test_transition_windows, horizon
        )
        model_result["test_transition_mae"] = float(np.mean(test_t_errors)) if test_t_errors else float("nan")
        model_result["test_transition_errors"] = test_t_errors

        elapsed = time.time() - t0
        model_result["inference_time_s"] = elapsed

        print(f"  Standard Global MAE: {model_result['standard_global_mae']:.4f} ({model_result['standard_global_mae_n']} windows)")
        print(f"  CR-Same MAE:         {model_result['cr_same_mae']:.4f} ({model_result['cr_same_n']} windows)")
        print(f"  CR-Transition MAE:   {model_result['cr_transition_mae']:.4f} ({model_result['cr_transition_n']} windows)")
        print(f"  TFI:                 {model_result['tfi']:.4f}")
        print(f"  Val TFI:             {model_result['val_tfi']:.4f}")
        print(f"  Test Trans MAE:      {model_result['test_transition_mae']:.4f}")
        print(f"  Inference time:      {elapsed:.1f}s")

        if hasattr(model, "release"):
            model.release()

        all_results[model_name] = model_result

    # ===== Ranking Disagreement =====
    print(f"\n{'='*60}")
    print("[5] Ranking Disagreement Analysis...")

    valid_models = {
        m: r for m, r in all_results.items()
        if not np.isnan(r.get("standard_global_mae", float("nan"))) and not np.isnan(r["tfi"])
    }

    if len(valid_models) >= 2:
        # 用 standard_global_mae (独立 chronological holdout) 做排名
        # 不用 cre_mixed_mae (那是 CRE 自己的 splits 混合)
        global_mae_dict = {m: r["standard_global_mae"] for m, r in valid_models.items()}
        tfi_dict = {m: r["tfi"] for m, r in valid_models.items()}
        ranking = compute_ranking_disagreement(global_mae_dict, tfi_dict)

        print(f"  Kendall tau:           {ranking['kendall_tau']:.4f}")
        print(f"  p-value:               {ranking['p_value']:.4f}")
        print(f"  Rank Inversion Rate:   {ranking['rank_inversion_rate']:.2%}")
        print(f"  MAE Ranking:           {ranking['mae_ranking']}")
        print(f"  TFI Ranking:           {ranking['tfi_ranking']}")
        print(f"  Inversions:            {ranking['inversions']}")
        all_results["_ranking"] = ranking

    # ===== Deployment Regret (val-select / test-regret) =====
    print(f"\n{'='*60}")
    print("[6] Deployment Regret (val-select / test-regret)...")

    # 在 val 上选模型: MAE-best 用 standard_global_mae, TFI-best 用 val_tfi
    val_mae_best = min(valid_models, key=lambda m: valid_models[m]["standard_global_mae"])
    val_tfi_best = min(valid_models, key=lambda m: valid_models[m]["val_tfi"])
    print(f"  Val MAE-best:  {val_mae_best} (std MAE={valid_models[val_mae_best]['standard_global_mae']:.4f})")
    print(f"  Val TFI-best:  {val_tfi_best} (TFI={valid_models[val_tfi_best]['val_tfi']:.4f})")

    # 在 test transitions 上计算 regret
    if val_mae_best != val_tfi_best:
        test_errors_dict = {
            m: r["test_transition_errors"]
            for m, r in valid_models.items()
            if r["test_transition_errors"]
        }
        if val_mae_best in test_errors_dict and val_tfi_best in test_errors_dict:
            regret = compute_deployment_regret(
                test_errors_dict, val_mae_best, val_tfi_best
            )
            print(f"  MRDR:    {regret['mrdr_percent']:.2f}%")
            print(f"  MADR:    {regret['madr']:.4f}")
            all_results["_deployment_regret"] = regret
        else:
            print("  Test transition 数据不足, 无法计算 regret")
    else:
        print(f"  MAE-best == TFI-best ({val_mae_best}), 无 regret (排名一致)")
        all_results["_deployment_regret"] = {
            "mrdr_percent": 0.0,
            "madr": 0.0,
            "note": "MAE-best and TFI-best are the same model",
        }

    # ===== 保存结果 =====
    output = {
        "config": {
            "domain": "finance",
            "series": "S&P 500 (^GSPC)",
            "regime_method": "VIX > 25, min_regime=30",
            "changepoints": changepoints,
            "n_regimes": regime_result.n_regimes,
            "context_length": context_length,
            "horizon": horizon,
            "models": model_names,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "models": {},
        "ranking": all_results.get("_ranking"),
        "deployment_regret": all_results.get("_deployment_regret"),
    }

    for m_name in model_names:
        r = all_results[m_name]
        output["models"][m_name] = {
            k: v for k, v in r.items()
            if k != "test_transition_errors"
        }

    output_path = RESULTS_DIR / "finance_main_experiment.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果已保存到 {output_path}")

    return all_results


def _load_model(model_name, horizon, device):
    """
    加载模型 (同 run_evaluation.py)。
    """
    if model_name.startswith("chronos"):
        from models.chronos_wrapper import ChronosForecaster
        model_map = {
            "chronos-t5-tiny": "amazon/chronos-t5-tiny",
            "chronos-t5-small": "amazon/chronos-t5-small",
            "chronos-t5-base": "amazon/chronos-t5-base",
            "chronos-bolt-tiny": "amazon/chronos-bolt-tiny",
            "chronos-bolt-small": "amazon/chronos-bolt-small",
            "chronos-bolt-base": "amazon/chronos-bolt-base",
        }
        model_id = model_map.get(model_name, f"amazon/{model_name}")
        return ChronosForecaster(model_id=model_id, device=device, num_samples=10)
    elif model_name == "arima":
        from models.arima_wrapper import ARIMAForecaster
        return ARIMAForecaster()
    elif model_name == "ets":
        from models.ets_wrapper import ETSForecaster
        return ETSForecaster()
    elif model_name == "patchtst":
        from models.patchtst_wrapper import PatchTSTForecaster
        return PatchTSTForecaster(
            context_length=128, horizon=horizon, device=device, epochs=50,
        )
    else:
        raise ValueError(f"未知模型: {model_name}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="快速模式: 只用轻量模型 (Chronos-tiny + ARIMA + ETS)")
    args = parser.parse_args()

    if args.quick:
        model_list = ["chronos-t5-tiny", "arima", "ets"]
    else:
        # 正式实验: 5 个模型 (2 foundation + 1 判别式 + 2 传统)
        model_list = [
            "chronos-t5-tiny",    # foundation (small)
            "chronos-t5-base",    # foundation (200M)
            "patchtst",           # 判别式 (非 foundation)
            "arima",              # 传统统计
            "ets",                # 传统统计
        ]

    results = run_finance_experiment(
        model_names=model_list,
        context_length=128,
        horizon=5,
        device="cpu",
    )
