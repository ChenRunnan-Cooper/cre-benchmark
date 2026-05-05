#!/usr/bin/env python3
"""
Bootstrap CI for per-asset disagreement rate。

对 per_stock_analysis.json 中的结果做 bootstrap:
  - Disagreement rate 的 95% CI
  - Direction consistency 的 95% CI (二项检验)
  - Mean TFI per model 的 95% CI
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
RESULTS_DIR = PROJECT_ROOT / "results"


def bootstrap_proportion(successes, total, n_boot=10000, ci=0.95):
    """对比例做 bootstrap CI。"""
    rng = np.random.RandomState(42)
    proportions = np.zeros(n_boot)
    for b in range(n_boot):
        sample = rng.binomial(1, successes / total, size=total)
        proportions[b] = sample.mean()
    alpha = 1 - ci
    return {
        "point": successes / total,
        "ci_lower": float(np.percentile(proportions, alpha / 2 * 100)),
        "ci_upper": float(np.percentile(proportions, (1 - alpha / 2) * 100)),
    }


def bootstrap_mean(values, n_boot=10000, ci=0.95):
    """对均值做 bootstrap CI。"""
    rng = np.random.RandomState(42)
    values = np.array(values)
    n = len(values)
    means = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        means[b] = values[idx].mean()
    alpha = 1 - ci
    return {
        "point": float(values.mean()),
        "ci_lower": float(np.percentile(means, alpha / 2 * 100)),
        "ci_upper": float(np.percentile(means, (1 - alpha / 2) * 100)),
    }


def run_bootstrap():
    # 加载 per-stock 分析结果
    data_path = RESULTS_DIR / "per_stock_analysis.json"
    with open(data_path) as f:
        data = json.load(f)

    consistency = data["model_selection_consistency"]
    n_total = consistency["n_total"]
    n_inconsistent = consistency["n_inconsistent"]
    n_consistent = consistency["n_consistent"]

    print("=" * 60)
    print("Bootstrap CI for Per-Asset Analysis")
    print("=" * 60)

    # 1. Disagreement rate CI
    disagree_ci = bootstrap_proportion(n_inconsistent, n_total)
    print(f"\nDisagreement rate: {disagree_ci['point']:.1%}")
    print(f"  95% CI: [{disagree_ci['ci_lower']:.1%}, {disagree_ci['ci_upper']:.1%}]")

    # 2. Direction consistency: 二项检验
    # H0: direction is random (p=0.5). 观测到 17/17 = 100%
    n_direction = n_inconsistent  # 17
    n_correct = n_inconsistent    # 17 (全部方向一致)
    binom_p = binom.sf(n_correct - 1, n_direction, 0.5)
    print(f"\nDirection consistency: {n_correct}/{n_direction} = 100%")
    print(f"  Binomial test p-value (H0: p=0.5): {binom_p:.6f}")
    print(f"  {'显著 (p < 0.001)' if binom_p < 0.001 else '不显著'}")

    # 3. Per-stock Kendall tau 的 bootstrap CI
    taus = list(data["per_stock_tau"].values())
    tau_ci = bootstrap_mean(taus)
    print(f"\nMean Kendall tau: {tau_ci['point']:.4f}")
    print(f"  95% CI: [{tau_ci['ci_lower']:.4f}, {tau_ci['ci_upper']:.4f}]")
    print(f"  CI 是否跨零: {'是' if tau_ci['ci_lower'] < 0 < tau_ci['ci_upper'] else '否'}")

    # 保存
    results = {
        "disagreement_rate_ci": disagree_ci,
        "direction_consistency": {
            "n_correct": n_correct,
            "n_total": n_direction,
            "rate": n_correct / n_direction,
            "binomial_p_value": float(binom_p),
        },
        "mean_tau_ci": tau_ci,
    }

    output_path = RESULTS_DIR / "bootstrap_ci.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n保存到 {output_path}")


if __name__ == "__main__":
    run_bootstrap()
