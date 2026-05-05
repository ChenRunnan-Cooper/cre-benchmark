#!/usr/bin/env python3
"""
Multi-stock 层面的 Deployment Regret (MRDR/MADR) 计算。

基于已有的 per_stock_analysis.json 数据, 不需要重新推理。
使用 val/test 按股票的 transition 分组做 MRDR。

运行: python experiments/layer1_static/run_mrdr_multi_stock.py
"""

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"


def compute_per_stock_mrdr(per_stock_detail: dict, models: list[str]) -> dict:
    """
    从 per_stock_detail 数据计算 multi-stock MRDR。

    对每只股票:
      1. 在 val 集 (前 60% 股票) 上选 MAE-best 和 TFI-best
      2. 在 test 集 (后 40% 股票) 上评估 regret

    参数:
        per_stock_detail: {stock: {model: {std_mae, tfi}}}
        models: 模型名列表

    返回:
        MRDR 结果 dict
    """
    stocks = sorted(per_stock_detail.keys())
    n_stocks = len(stocks)

    # 按字母排序后分 val/test (模拟时间切分: 论文中是按 transition 时间)
    val_count = max(1, int(n_stocks * 0.6))
    val_stocks = stocks[:val_count]
    test_stocks = stocks[val_count:]

    # 在 val 上选模型
    val_avg_mae = {}
    val_avg_tfi = {}
    for m in models:
        mae_vals = [per_stock_detail[s][m]["std_mae"]
                    for s in val_stocks
                    if not np.isnan(per_stock_detail[s][m]["std_mae"])]
        tfi_vals = [per_stock_detail[s][m]["tfi"]
                    for s in val_stocks
                    if not np.isnan(per_stock_detail[s][m]["tfi"])]
        val_avg_mae[m] = float(np.mean(mae_vals)) if mae_vals else float("inf")
        val_avg_tfi[m] = float(np.mean(tfi_vals)) if tfi_vals else float("inf")

    mae_best = min(val_avg_mae, key=val_avg_mae.get)
    tfi_best = min(val_avg_tfi, key=val_avg_tfi.get)

    # 在 test 上评估
    test_results = []
    for s in test_stocks:
        mae_model_tfi = per_stock_detail[s][mae_best]["tfi"]
        tfi_model_tfi = per_stock_detail[s][tfi_best]["tfi"]
        if np.isnan(mae_model_tfi) or np.isnan(tfi_model_tfi):
            continue

        absolute_regret = mae_model_tfi - tfi_model_tfi
        relative_regret = absolute_regret / max(tfi_model_tfi, 1e-8)
        test_results.append({
            "stock": s,
            "mae_best_tfi": float(mae_model_tfi),
            "tfi_best_tfi": float(tfi_model_tfi),
            "absolute_regret": float(absolute_regret),
            "relative_regret": float(relative_regret),
        })

    # MRDR: 用 TFI 差异作为 regret 的近似
    if not test_results:
        return {"error": "no valid test stocks"}

    abs_regrets = np.array([r["absolute_regret"] for r in test_results])
    rel_regrets = np.array([r["relative_regret"] for r in test_results])

    # winsorize 95th
    upper_bound = np.percentile(rel_regrets, 95)
    winsorized = np.clip(rel_regrets, None, upper_bound)

    return {
        "val_stocks": val_stocks,
        "test_stocks": test_stocks,
        "mae_best_model": mae_best,
        "tfi_best_model": tfi_best,
        "mae_best_val_mae": val_avg_mae[mae_best],
        "tfi_best_val_tfi": val_avg_tfi[tfi_best],
        "disagree": mae_best != tfi_best,
        "mrdr_percent": float(np.mean(winsorized) * 100),
        "madr": float(np.mean(abs_regrets)),
        "n_test_stocks": len(test_results),
        "per_stock_results": test_results,
        "direction_analysis": {
            "n_mae_best_more_fragile": int(sum(1 for r in test_results if r["absolute_regret"] > 0)),
            "n_tfi_best_more_fragile": int(sum(1 for r in test_results if r["absolute_regret"] < 0)),
            "n_equal": int(sum(1 for r in test_results if abs(r["absolute_regret"]) < 1e-6)),
        },
    }


def compute_leave_one_out_mrdr(per_stock_detail: dict, models: list[str]) -> dict:
    """
    Leave-One-Stock-Out MRDR: 逐一排除每只股票, 重新选模型, 看选择是否稳定。
    """
    stocks = sorted(per_stock_detail.keys())
    loo_results = []

    for hold_out in stocks:
        remaining = [s for s in stocks if s != hold_out]
        n_remaining = len(remaining)
        val_count = max(1, int(n_remaining * 0.6))
        val_stocks = remaining[:val_count]

        val_avg_mae = {}
        val_avg_tfi = {}
        for m in models:
            mae_vals = [per_stock_detail[s][m]["std_mae"]
                        for s in val_stocks
                        if not np.isnan(per_stock_detail[s][m]["std_mae"])]
            tfi_vals = [per_stock_detail[s][m]["tfi"]
                        for s in val_stocks
                        if not np.isnan(per_stock_detail[s][m]["tfi"])]
            val_avg_mae[m] = float(np.mean(mae_vals)) if mae_vals else float("inf")
            val_avg_tfi[m] = float(np.mean(tfi_vals)) if tfi_vals else float("inf")

        mae_best = min(val_avg_mae, key=val_avg_mae.get)
        tfi_best = min(val_avg_tfi, key=val_avg_tfi.get)

        loo_results.append({
            "held_out": hold_out,
            "mae_best": mae_best,
            "tfi_best": tfi_best,
            "disagree": mae_best != tfi_best,
        })

    # 稳定性: MAE-best 和 TFI-best 是否在多数 fold 中保持不变
    from collections import Counter
    mae_best_counts = Counter(r["mae_best"] for r in loo_results)
    tfi_best_counts = Counter(r["tfi_best"] for r in loo_results)
    disagree_count = sum(1 for r in loo_results if r["disagree"])

    return {
        "n_folds": len(loo_results),
        "mae_best_stability": dict(mae_best_counts),
        "tfi_best_stability": dict(tfi_best_counts),
        "n_disagree_folds": disagree_count,
        "disagree_rate": disagree_count / len(loo_results) if loo_results else 0,
        "per_fold": loo_results,
    }


def main():
    """从已有数据计算 MRDR。"""
    print("=" * 60)
    print("Multi-stock Deployment Regret 分析")
    print("=" * 60)

    # 加载数据
    per_stock_path = RESULTS_DIR / "per_stock_analysis.json"
    with open(per_stock_path) as f:
        data = json.load(f)

    per_stock_detail = data["per_stock_detail"]
    models = data["config"]["models"]
    print(f"加载 {len(per_stock_detail)} 只股票, {len(models)} 个模型")

    # 计算 MRDR
    print("\n[1] Val/Test Split MRDR")
    mrdr_result = compute_per_stock_mrdr(per_stock_detail, models)
    print(f"  Val stocks ({len(mrdr_result['val_stocks'])}): {mrdr_result['val_stocks'][:5]}...")
    print(f"  Test stocks ({len(mrdr_result['test_stocks'])}): {mrdr_result['test_stocks']}")
    print(f"  MAE-best (val): {mrdr_result['mae_best_model']} (MAE={mrdr_result['mae_best_val_mae']:.2f})")
    print(f"  TFI-best (val): {mrdr_result['tfi_best_model']} (TFI={mrdr_result['tfi_best_val_tfi']:.4f})")
    print(f"  Disagree: {mrdr_result['disagree']}")
    print(f"  MRDR: {mrdr_result['mrdr_percent']:.2f}%")
    print(f"  MADR: {mrdr_result['madr']:.4f}")
    print(f"  Direction: MAE-best更脆弱 {mrdr_result['direction_analysis']['n_mae_best_more_fragile']} / "
          f"TFI-best更脆弱 {mrdr_result['direction_analysis']['n_tfi_best_more_fragile']} / "
          f"相等 {mrdr_result['direction_analysis']['n_equal']}")

    # Leave-one-out 稳定性
    print("\n[2] Leave-One-Stock-Out 稳定性")
    loo_result = compute_leave_one_out_mrdr(per_stock_detail, models)
    print(f"  N folds: {loo_result['n_folds']}")
    print(f"  MAE-best 稳定性: {loo_result['mae_best_stability']}")
    print(f"  TFI-best 稳定性: {loo_result['tfi_best_stability']}")
    print(f"  Disagreement rate: {loo_result['disagree_rate']:.0%}")

    # 保存
    output = {
        "mrdr": mrdr_result,
        "leave_one_out": loo_result,
    }
    output_path = RESULTS_DIR / "mrdr_multi_stock.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果保存到 {output_path}")


if __name__ == "__main__":
    main()
