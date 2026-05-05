#!/usr/bin/env python3
"""
统计独立性鲁棒性分析:
1. Sector-clustered bootstrap
2. Leave-one-sector-out analysis

基于已有的 unified_6model_analysis.json，无需重新跑模型推理。
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.stats import binom

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

# GICS sector 分类 (S&P 500 成分股)
SECTOR_MAP = {
    "AAPL": "Technology",
    "GOOGL": "Technology",
    "META": "Technology",
    "MSFT": "Technology",
    "AMZN": "Consumer Discretionary",
    "HD": "Consumer Discretionary",
    "TSLA": "Consumer Discretionary",
    "ABBV": "Healthcare",
    "JNJ": "Healthcare",
    "LLY": "Healthcare",
    "MRK": "Healthcare",
    "UNH": "Healthcare",
    "BRK-B": "Financials",
    "JPM": "Financials",
    "MA": "Financials",
    "V": "Financials",
    "CVX": "Energy",
    "XOM": "Energy",
    "PEP": "Consumer Staples",
    "PG": "Consumer Staples",
    "SP500_Index": "Index",
}

# 按 sector 分组 asset 列表
SECTORS = defaultdict(list)
for asset, sector in SECTOR_MAP.items():
    SECTORS[sector].append(asset)


def load_per_asset_data():
    """从 unified_6model_analysis.json 加载 per-asset disagreement 和方向数据。"""
    with open(RESULTS_DIR / "unified_6model_analysis.json") as f:
        data = json.load(f)

    per_asset = {}
    for item in data["per_asset_analysis"]["disagreements"]:
        per_asset[item["stock"]] = {
            "disagree": True,
            "direction_correct": item["direction_correct"],
            "mae_best_tfi": item["mae_best_tfi"],
            "tfi_best_tfi": item["tfi_best_tfi"],
        }
    for item in data["per_asset_analysis"]["agreements"]:
        per_asset[item["stock"]] = {
            "disagree": False,
            "direction_correct": None,
        }
    return per_asset


def sector_clustered_bootstrap(per_asset, n_bootstrap=10000, seed=42):
    """
    Sector-level clustered bootstrap:
    对 sector 进行有放回重采样 (而非 asset)，
    每次采样后计算 disagreement rate 和 direction consistency。
    """
    rng = np.random.default_rng(seed)
    sector_names = list(SECTORS.keys())
    n_sectors = len(sector_names)

    # 每个 sector 的聚合结果
    sector_data = {}
    for sname in sector_names:
        assets_in_sector = SECTORS[sname]
        n_disagree = sum(1 for a in assets_in_sector if per_asset[a]["disagree"])
        n_direction_correct = sum(
            1 for a in assets_in_sector
            if per_asset[a]["disagree"] and per_asset[a]["direction_correct"]
        )
        n_total = len(assets_in_sector)
        sector_data[sname] = {
            "n_total": n_total,
            "n_disagree": n_disagree,
            "n_direction_correct": n_direction_correct,
        }

    boot_disagree_rates = []
    boot_direction_rates = []

    for _ in range(n_bootstrap):
        # 有放回重采样 sector
        sampled_sectors = rng.choice(sector_names, size=n_sectors, replace=True)
        total_assets = 0
        total_disagree = 0
        total_direction = 0
        for s in sampled_sectors:
            total_assets += sector_data[s]["n_total"]
            total_disagree += sector_data[s]["n_disagree"]
            total_direction += sector_data[s]["n_direction_correct"]

        boot_disagree_rates.append(total_disagree / total_assets if total_assets > 0 else 0)
        if total_disagree > 0:
            boot_direction_rates.append(total_direction / total_disagree)
        else:
            boot_direction_rates.append(np.nan)

    boot_disagree_rates = np.array(boot_disagree_rates)
    boot_direction_rates = np.array(boot_direction_rates)
    valid_direction = boot_direction_rates[~np.isnan(boot_direction_rates)]

    return {
        "n_sectors": n_sectors,
        "sector_composition": {s: SECTORS[s] for s in sector_names},
        "disagree_rate_ci": {
            "point": float(np.mean(boot_disagree_rates)),
            "ci_lower": float(np.percentile(boot_disagree_rates, 2.5)),
            "ci_upper": float(np.percentile(boot_disagree_rates, 97.5)),
        },
        "direction_consistency_ci": {
            "point": float(np.mean(valid_direction)),
            "ci_lower": float(np.percentile(valid_direction, 2.5)),
            "ci_upper": float(np.percentile(valid_direction, 97.5)),
            "n_valid_resamples": int(len(valid_direction)),
        },
        "n_bootstrap": n_bootstrap,
    }


def leave_one_sector_out(per_asset):
    """
    Leave-one-sector-out: 逐个移除一个 sector，
    检查剩余 asset 上 disagreement 和 direction consistency 是否仍成立。
    """
    sector_names = list(SECTORS.keys())
    all_assets = list(per_asset.keys())
    results = []

    for removed_sector in sector_names:
        remaining_assets = [a for a in all_assets if SECTOR_MAP.get(a) != removed_sector]
        n_total = len(remaining_assets)
        n_disagree = sum(1 for a in remaining_assets if per_asset[a]["disagree"])
        n_direction = sum(
            1 for a in remaining_assets
            if per_asset[a]["disagree"] and per_asset[a]["direction_correct"]
        )
        direction_rate = n_direction / n_disagree if n_disagree > 0 else float("nan")

        results.append({
            "removed_sector": removed_sector,
            "removed_assets": SECTORS[removed_sector],
            "n_remaining": n_total,
            "n_disagree": n_disagree,
            "disagree_rate": round(n_disagree / n_total, 4) if n_total > 0 else 0,
            "direction_consistency": round(direction_rate, 4) if n_disagree > 0 else None,
            "direction_fraction": f"{n_direction}/{n_disagree}",
        })

    # 汇总: 所有 fold 的 direction consistency 是否都 100%
    all_100 = all(
        r["direction_consistency"] == 1.0
        for r in results
        if r["direction_consistency"] is not None
    )

    return {
        "folds": results,
        "all_folds_direction_100": all_100,
        "min_disagree_rate": min(r["disagree_rate"] for r in results),
        "max_disagree_rate": max(r["disagree_rate"] for r in results),
    }


def main():
    print("=" * 60)
    print("统计独立性鲁棒性分析")
    print("=" * 60)

    per_asset = load_per_asset_data()
    print(f"加载 {len(per_asset)} 个资产的数据")
    print(f"Sector 分组: {len(SECTORS)} 个 sector")
    for s, assets in SECTORS.items():
        print(f"  {s}: {assets}")

    print("\n--- Sector-Clustered Bootstrap ---")
    cluster_result = sector_clustered_bootstrap(per_asset)
    print(f"  Disagreement rate CI: [{cluster_result['disagree_rate_ci']['ci_lower']:.3f}, "
          f"{cluster_result['disagree_rate_ci']['ci_upper']:.3f}]")
    print(f"  Direction consistency CI: [{cluster_result['direction_consistency_ci']['ci_lower']:.3f}, "
          f"{cluster_result['direction_consistency_ci']['ci_upper']:.3f}]")

    print("\n--- Leave-One-Sector-Out ---")
    loso_result = leave_one_sector_out(per_asset)
    for fold in loso_result["folds"]:
        print(f"  Remove {fold['removed_sector']:25s} -> "
              f"disagree={fold['n_disagree']}/{fold['n_remaining']} "
              f"({fold['disagree_rate']:.2%}), "
              f"direction={fold['direction_fraction']}")
    print(f"  All folds 100% direction: {loso_result['all_folds_direction_100']}")

    # 保存
    output = {
        "sector_clustered_bootstrap": cluster_result,
        "leave_one_sector_out": loso_result,
    }
    out_path = RESULTS_DIR / "independence_robustness.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
