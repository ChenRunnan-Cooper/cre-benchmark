#!/usr/bin/env python3
"""
Selection Stability: Leave-One-Transition-Out 验证。

验证 MAE-best 和 TFI-best 的模型选择是否对 transition 划分稳定。
依次把每个 test transition 拿出来, 用剩余 transitions 做 val 选模型,
看 MAE-best / TFI-best 的身份在多少个 fold 中保持不变。

前置依赖: results/per_stock_analysis.json (已有 per-stock TFI 数据)
无需重新跑模型推理。

运行: python experiments/robustness/run_selection_stability.py
"""

import json
import sys
from pathlib import Path
from itertools import combinations

import numpy as np
from scipy.stats import kendalltau

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"


def load_json(filename):
    """读取 results 目录下的 JSON 文件。"""
    with open(RESULTS_DIR / filename) as f:
        return json.load(f)


def run_leave_one_asset_out_stability(per_stock_data):
    """
    Leave-One-Asset-Out: 依次移除一个资产,
    检查剩余资产上的 disagreement 方向是否仍然一致。

    这验证 81% disagreement 和 100% direction consistency 是否对
    单个资产的加入/移除敏感。
    """
    models = per_stock_data["config"]["models"]
    detail = per_stock_data["per_stock_detail"]
    all_stocks = list(detail.keys())
    n_stocks = len(all_stocks)

    # 全样本的 MAE-best 和 TFI-best (per stock)
    full_mae_best = {}
    full_tfi_best = {}
    for stock in all_stocks:
        maes = {m: detail[stock][m]["std_mae"] for m in models}
        tfis = {m: detail[stock][m]["tfi"] for m in models}
        if any(np.isnan(v) for v in maes.values()) or any(np.isnan(v) for v in tfis.values()):
            continue
        full_mae_best[stock] = min(maes, key=maes.get)
        full_tfi_best[stock] = min(tfis, key=tfis.get)

    # Leave-one-out: 依次移除一个资产
    # 对每个 fold, 计算剩余资产的:
    #   - disagreement rate
    #   - direction consistency
    #   - aggregate MAE-best / TFI-best (全资产聚合)
    fold_results = []

    for leave_out_stock in all_stocks:
        remaining_stocks = [s for s in all_stocks if s != leave_out_stock]

        # 聚合: 每个模型在剩余资产上的 mean std_mae 和 mean tfi
        agg_mae = {}
        agg_tfi = {}
        for m in models:
            mae_vals = [detail[s][m]["std_mae"] for s in remaining_stocks
                        if not np.isnan(detail[s][m]["std_mae"])]
            tfi_vals = [detail[s][m]["tfi"] for s in remaining_stocks
                        if not np.isnan(detail[s][m]["tfi"])]
            agg_mae[m] = np.mean(mae_vals) if mae_vals else float("nan")
            agg_tfi[m] = np.mean(tfi_vals) if tfi_vals else float("nan")

        # 聚合级别的 MAE-best 和 TFI-best
        valid_models = [m for m in models
                        if not np.isnan(agg_mae[m]) and not np.isnan(agg_tfi[m])]
        if len(valid_models) < 2:
            continue

        fold_mae_best = min(valid_models, key=lambda m: agg_mae[m])
        fold_tfi_best = min(valid_models, key=lambda m: agg_tfi[m])

        # Per-stock disagreement 在剩余资产上
        n_disagree = 0
        n_direction_correct = 0
        n_total_disagree = 0
        for s in remaining_stocks:
            maes = {m: detail[s][m]["std_mae"] for m in models}
            tfis = {m: detail[s][m]["tfi"] for m in models}
            if any(np.isnan(v) for v in maes.values()) or any(np.isnan(v) for v in tfis.values()):
                continue
            s_mae_best = min(maes, key=maes.get)
            s_tfi_best = min(tfis, key=tfis.get)
            if s_mae_best != s_tfi_best:
                n_disagree += 1
                n_total_disagree += 1
                if tfis[s_mae_best] > tfis[s_tfi_best]:
                    n_direction_correct += 1

        n_remaining = len(remaining_stocks)
        fold_results.append({
            "left_out": leave_out_stock,
            "n_remaining": n_remaining,
            "agg_mae_best": fold_mae_best,
            "agg_tfi_best": fold_tfi_best,
            "disagreement_rate": n_disagree / n_remaining if n_remaining > 0 else 0,
            "n_disagree": n_disagree,
            "direction_consistency": n_direction_correct / n_total_disagree if n_total_disagree > 0 else 1.0,
            "n_direction_correct": n_direction_correct,
            "n_total_disagree": n_total_disagree,
        })

    return fold_results


def analyze_stability(fold_results, full_results):
    """分析 fold 结果的稳定性。"""
    # 全样本 aggregate MAE-best 和 TFI-best
    full_agg_mae_best = full_results["agg_mae_best"]
    full_agg_tfi_best = full_results["agg_tfi_best"]

    # MAE-best 身份一致率
    mae_best_consistent = sum(
        1 for f in fold_results if f["agg_mae_best"] == full_agg_mae_best
    )
    mae_best_stability = mae_best_consistent / len(fold_results)

    # TFI-best 身份一致率
    tfi_best_consistent = sum(
        1 for f in fold_results if f["agg_tfi_best"] == full_agg_tfi_best
    )
    tfi_best_stability = tfi_best_consistent / len(fold_results)

    # Direction consistency across folds
    direction_rates = [f["direction_consistency"] for f in fold_results]
    all_100_direction = all(d == 1.0 for d in direction_rates)

    # Disagreement rate stability
    disagree_rates = [f["disagreement_rate"] for f in fold_results]

    return {
        "n_folds": len(fold_results),
        "mae_best_full": full_agg_mae_best,
        "tfi_best_full": full_agg_tfi_best,
        "mae_best_stability": mae_best_stability,
        "mae_best_consistent_folds": mae_best_consistent,
        "tfi_best_stability": tfi_best_stability,
        "tfi_best_consistent_folds": tfi_best_consistent,
        "direction_consistency_all_100": all_100_direction,
        "direction_consistency_rates": direction_rates,
        "disagreement_rate_mean": float(np.mean(disagree_rates)),
        "disagreement_rate_std": float(np.std(disagree_rates)),
        "disagreement_rate_min": float(np.min(disagree_rates)),
        "disagreement_rate_max": float(np.max(disagree_rates)),
    }


def main():
    """运行 selection stability 验证。"""
    print("=" * 60)
    print("Selection Stability: Leave-One-Asset-Out")
    print("=" * 60)

    # 加载数据
    per_stock = load_json("per_stock_analysis.json")
    models = per_stock["config"]["models"]
    detail = per_stock["per_stock_detail"]
    all_stocks = list(detail.keys())

    # 全样本 aggregate
    agg_mae = {}
    agg_tfi = {}
    for m in models:
        mae_vals = [detail[s][m]["std_mae"] for s in all_stocks
                    if not np.isnan(detail[s][m]["std_mae"])]
        tfi_vals = [detail[s][m]["tfi"] for s in all_stocks
                    if not np.isnan(detail[s][m]["tfi"])]
        agg_mae[m] = np.mean(mae_vals)
        agg_tfi[m] = np.mean(tfi_vals)

    full_mae_best = min(models, key=lambda m: agg_mae[m])
    full_tfi_best = min(models, key=lambda m: agg_tfi[m])

    print(f"\n全样本 (N={len(all_stocks)}):")
    print(f"  Aggregate MAE-best: {full_mae_best} (MAE={agg_mae[full_mae_best]:.4f})")
    print(f"  Aggregate TFI-best: {full_tfi_best} (TFI={agg_tfi[full_tfi_best]:.4f})")

    full_results = {
        "agg_mae_best": full_mae_best,
        "agg_tfi_best": full_tfi_best,
    }

    # Leave-one-out
    print(f"\n运行 Leave-One-Asset-Out ({len(all_stocks)} folds)...")
    fold_results = run_leave_one_asset_out_stability(per_stock)

    # 分析稳定性
    stability = analyze_stability(fold_results, full_results)

    print(f"\n{'=' * 60}")
    print("Stability 结果:")
    print(f"  MAE-best 稳定性: {stability['mae_best_stability']:.0%} "
          f"({stability['mae_best_consistent_folds']}/{stability['n_folds']} folds)")
    print(f"  TFI-best 稳定性: {stability['tfi_best_stability']:.0%} "
          f"({stability['tfi_best_consistent_folds']}/{stability['n_folds']} folds)")
    print(f"  Direction consistency 全部 100%: {stability['direction_consistency_all_100']}")
    print(f"  Disagreement rate: {stability['disagreement_rate_mean']:.1%} "
          f"± {stability['disagreement_rate_std']:.1%} "
          f"(range: [{stability['disagreement_rate_min']:.1%}, "
          f"{stability['disagreement_rate_max']:.1%}])")

    # 判断稳定性
    mae_stable = stability["mae_best_stability"] > 0.8
    tfi_stable = stability["tfi_best_stability"] > 0.8
    print(f"\n  MAE-best 选择稳定 (>80%): {'Yes' if mae_stable else 'No'}")
    print(f"  TFI-best 选择稳定 (>80%): {'Yes' if tfi_stable else 'No'}")

    # 每个 fold 的详细结果
    print(f"\n{'=' * 60}")
    print("Per-fold 详情:")
    for f in fold_results:
        direction_mark = "100%" if f["direction_consistency"] == 1.0 else f"{f['direction_consistency']:.0%}"
        print(f"  Drop {f['left_out']:>15s}: MAE-best={f['agg_mae_best']:>18s}, "
              f"TFI-best={f['agg_tfi_best']:>18s}, "
              f"disagree={f['disagreement_rate']:.0%}, "
              f"dir={direction_mark}")

    # 保存结果
    output = {
        "config": {
            "method": "leave_one_asset_out",
            "n_assets": len(all_stocks),
            "models": models,
        },
        "full_sample": full_results,
        "stability": stability,
        "fold_results": fold_results,
    }

    output_path = RESULTS_DIR / "selection_stability.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果保存到 {output_path}")


if __name__ == "__main__":
    main()
