#!/usr/bin/env python3
"""
Evaluation-design analysis on top of existing CRE real-world results.

This revision treats per-asset normalized regret as the primary summary to
avoid raw-MAE averaging across differently scaled assets.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cre.metrics import evaluate_metric_selector

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PATH = RESULTS_DIR / "same_period_analysis.json"
OUTPUT_PATH = RESULTS_DIR / "selection_regret_analysis.json"

SELECTORS = {
    "standard_holdout_mae": "std_mae",
    "same_period_mae": "same_period_mae",
    "transition_mae": "transition_mae",
    "excess_transition_error": "excess_mae",
    "tfi_diagnostic": "tfi",
}

PRIMARY_SELECTOR_KEYS = [
    "standard_holdout_mae",
    "same_period_mae",
    "transition_mae",
]

MODEL_GROUPS = {
    "zero_shot_only": ["chronos-t5-tiny", "chronos-t5-base", "moirai-small"],
    "refit_only": ["arima", "ets"],
    "zero_shot_plus_refit": [
        "chronos-t5-tiny",
        "chronos-t5-base",
        "moirai-small",
        "arima",
        "ets",
    ],
    "full_mixed": [
        "chronos-t5-tiny",
        "chronos-t5-base",
        "moirai-small",
        "PatchTST",
        "arima",
        "ets",
    ],
}

TRANSITION_SHARE_GRID = [round(x, 2) for x in np.linspace(0.01, 0.30, 30)]
TRANSITION_COST_GRID = [1, 2, 4, 6, 8, 10, 12, 16, 20]
NORMALIZATION_EPS = 1e-8


def normalized_regret(result: dict) -> float:
    return float(result["regret"] / max(result["oracle_utility"], NORMALIZATION_EPS))


def summarize_metric_results(results: list[dict]) -> dict:
    raw_regrets = np.asarray([result["regret"] for result in results], dtype=float)
    rel_regrets = np.asarray([normalized_regret(result) for result in results], dtype=float)
    oracle_utilities = np.asarray([result["oracle_utility"] for result in results], dtype=float)

    return {
        "mean_regret": float(np.mean(raw_regrets)),
        "median_regret": float(np.median(raw_regrets)),
        "mean_relative_regret": float(np.mean(rel_regrets)),
        "median_relative_regret": float(np.median(rel_regrets)),
        "positive_regret_rate": float(np.mean(raw_regrets > 1e-12)),
        "positive_relative_regret_rate": float(np.mean(rel_regrets > 1e-12)),
        "max_relative_regret": float(np.max(rel_regrets)),
        "mean_oracle_objective": float(np.mean(oracle_utilities)),
    }


def selector_result_with_normalization(
    per_model_metrics: dict[str, dict[str, float]],
    selector_metric: str,
    transition_share: float,
    transition_cost: float,
) -> dict:
    result = evaluate_metric_selector(
        per_model_metrics=per_model_metrics,
        selector_metric=selector_metric,
        transition_share=transition_share,
        transition_cost=transition_cost,
    )
    result["relative_regret"] = normalized_regret(result)
    return result


def compute_empirical_transition_share(per_stock_detail: dict) -> float:
    shares = []
    for per_model in per_stock_detail.values():
        first_model = next(iter(per_model.values()))
        n_stable = first_model["n_stable_windows"]
        n_transition = first_model["n_transition_windows"]
        shares.append(n_transition / (n_stable + n_transition))
    return float(np.mean(shares))


def summarize_oracle_choices(results_by_asset: list[dict]) -> dict:
    counter = Counter(result["oracle_model"] for result in results_by_asset)
    return dict(counter)


def selector_surface(per_stock_detail: dict) -> dict:
    surface = {}
    for transition_share in TRANSITION_SHARE_GRID:
        p_key = f"{transition_share:.2f}"
        surface[p_key] = {}
        for transition_cost in TRANSITION_COST_GRID:
            selector_results = {selector_name: [] for selector_name in SELECTORS}
            selector_winners = {selector_name: Counter() for selector_name in SELECTORS}

            for per_model_metrics in per_stock_detail.values():
                for selector_name, metric_name in SELECTORS.items():
                    result = selector_result_with_normalization(
                        per_model_metrics=per_model_metrics,
                        selector_metric=metric_name,
                        transition_share=transition_share,
                        transition_cost=transition_cost,
                    )
                    selector_results[selector_name].append(result)
                    selector_winners[selector_name][result["selected_model"]] += 1

            selector_summary = {
                selector_name: {
                    **summarize_metric_results(results),
                    "winner_counts": dict(selector_winners[selector_name]),
                }
                for selector_name, results in selector_results.items()
            }
            best_selector = min(
                selector_summary,
                key=lambda selector_name: selector_summary[selector_name]["mean_relative_regret"],
            )
            surface[p_key][str(transition_cost)] = {
                "selector_summary": selector_summary,
                "best_selector": best_selector,
                "oracle_model_counts": summarize_oracle_choices(
                    selector_results["same_period_mae"]
                ),
            }
    return surface


def focus_point_summary(per_stock_detail: dict, points: dict[str, dict[str, float]]) -> dict:
    summary = {}
    for point_name, point in points.items():
        selector_results = {selector_name: [] for selector_name in SELECTORS}
        selector_choices = {selector_name: Counter() for selector_name in SELECTORS}
        asset_details = []

        for stock_name, per_model_metrics in per_stock_detail.items():
            per_asset_selector_results = {}
            for selector_name, metric_name in SELECTORS.items():
                result = selector_result_with_normalization(
                    per_model_metrics=per_model_metrics,
                    selector_metric=metric_name,
                    transition_share=point["transition_share"],
                    transition_cost=point["transition_cost"],
                )
                selector_results[selector_name].append(result)
                selector_choices[selector_name][result["selected_model"]] += 1
                per_asset_selector_results[selector_name] = {
                    "selected_model": result["selected_model"],
                    "oracle_model": result["oracle_model"],
                    "regret": result["regret"],
                    "relative_regret": result["relative_regret"],
                }
            asset_details.append({"asset": stock_name, **per_asset_selector_results})

        selector_summary = {
            selector_name: {
                **summarize_metric_results(results),
                "winner_counts": dict(selector_choices[selector_name]),
                "lower_regret_asset_count_vs_same_period": int(
                    np.sum(
                        np.asarray(
                            [
                                result["relative_regret"]
                                < same_result["relative_regret"] - 1e-12
                                for result, same_result in zip(
                                    selector_results[selector_name],
                                    selector_results["same_period_mae"],
                                )
                            ]
                        )
                    )
                ),
            }
            for selector_name, results in selector_results.items()
        }

        same_gap = (
            selector_summary["same_period_mae"]["mean_relative_regret"]
            - selector_summary["transition_mae"]["mean_relative_regret"]
        )
        transition_better_assets = [
            asset["asset"]
            for asset in asset_details
            if asset["transition_mae"]["relative_regret"]
            < asset["same_period_mae"]["relative_regret"] - 1e-12
        ]

        summary[point_name] = {
            "transition_share": point["transition_share"],
            "transition_cost": point["transition_cost"],
            "selector_summary": selector_summary,
            "oracle_selector": {
                "mean_regret": 0.0,
                "median_regret": 0.0,
                "mean_relative_regret": 0.0,
                "median_relative_regret": 0.0,
                "oracle_model_counts": summarize_oracle_choices(
                    selector_results["same_period_mae"]
                ),
            },
            "mean_relative_regret_gap_same_minus_transition": float(same_gap),
            "best_selector": min(
                selector_summary,
                key=lambda selector_name: selector_summary[selector_name]["mean_relative_regret"],
            ),
            "transition_better_asset_count_vs_same_period": len(transition_better_assets),
            "transition_better_assets_vs_same_period": transition_better_assets,
            "per_asset": asset_details,
        }

    return summary


def subset_robustness(per_stock_detail: dict, points: dict[str, dict[str, float]]) -> dict:
    all_models = list(next(iter(per_stock_detail.values())).keys())
    subsets = [
        list(subset)
        for subset_size in range(2, len(all_models) + 1)
        for subset in combinations(all_models, subset_size)
    ]

    robustness = {
        "n_subsets": len(subsets),
        "subset_sizes": sorted({len(subset) for subset in subsets}),
        "by_point": {},
    }

    for point_name, point in points.items():
        best_selector_counts = Counter()
        same_vs_transition_gaps = []
        subset_details = []
        transition_exception_subsets = []

        for subset in subsets:
            selector_results = {selector_name: [] for selector_name in SELECTORS}
            for per_model_metrics in per_stock_detail.values():
                subset_metrics = {model_name: per_model_metrics[model_name] for model_name in subset}
                for selector_name, metric_name in SELECTORS.items():
                    selector_results[selector_name].append(
                        selector_result_with_normalization(
                            per_model_metrics=subset_metrics,
                            selector_metric=metric_name,
                            transition_share=point["transition_share"],
                            transition_cost=point["transition_cost"],
                        )
                    )

            selector_mean_relative_regrets = {
                selector_name: float(
                    np.mean([result["relative_regret"] for result in results])
                )
                for selector_name, results in selector_results.items()
            }
            best_selector = min(
                selector_mean_relative_regrets,
                key=selector_mean_relative_regrets.get,
            )
            best_selector_counts[best_selector] += 1

            regret_gap = (
                selector_mean_relative_regrets["same_period_mae"]
                - selector_mean_relative_regrets["transition_mae"]
            )
            same_vs_transition_gaps.append(regret_gap)
            detail = {
                "models": subset,
                "selector_mean_relative_regrets": selector_mean_relative_regrets,
                "best_selector": best_selector,
                "same_minus_transition_gap": float(regret_gap),
            }
            subset_details.append(detail)
            if regret_gap <= 1e-12:
                transition_exception_subsets.append(detail)

        robustness["by_point"][point_name] = {
            "transition_share": point["transition_share"],
            "transition_cost": point["transition_cost"],
            "best_selector_counts": dict(best_selector_counts),
            "transition_better_than_same_period_subsets": int(
                np.sum(np.asarray(same_vs_transition_gaps) > 1e-12)
            ),
            "same_period_better_than_transition_subsets": int(
                np.sum(np.asarray(same_vs_transition_gaps) < -1e-12)
            ),
            "mean_same_minus_transition_gap": float(np.mean(same_vs_transition_gaps)),
            "transition_exception_subsets": transition_exception_subsets,
            "subset_details": subset_details,
        }

    return robustness


def budget_stratification(per_stock_detail: dict, points: dict[str, dict[str, float]]) -> dict:
    stratified = {}
    for point_name, point in points.items():
        group_summary = {}
        for group_name, model_names in MODEL_GROUPS.items():
            selector_results = {selector_name: [] for selector_name in SELECTORS}
            for per_model_metrics in per_stock_detail.values():
                subset_metrics = {model_name: per_model_metrics[model_name] for model_name in model_names}
                for selector_name, metric_name in SELECTORS.items():
                    selector_results[selector_name].append(
                        selector_result_with_normalization(
                            per_model_metrics=subset_metrics,
                            selector_metric=metric_name,
                            transition_share=point["transition_share"],
                            transition_cost=point["transition_cost"],
                        )
                    )

            group_summary[group_name] = {
                selector_name: summarize_metric_results(results)
                for selector_name, results in selector_results.items()
            }
        stratified[point_name] = {
            "transition_share": point["transition_share"],
            "transition_cost": point["transition_cost"],
            "groups": group_summary,
        }
    return stratified


def pairwise_switch_thresholds(per_stock_detail: dict) -> dict:
    thresholds = {}
    for stock_name, per_model_metrics in per_stock_detail.items():
        asset_thresholds = []
        model_names = list(per_model_metrics.keys())
        for model_a, model_b in combinations(model_names, 2):
            stable_a = per_model_metrics[model_a]["stable_mae"]
            stable_b = per_model_metrics[model_b]["stable_mae"]
            transition_a = per_model_metrics[model_a]["transition_mae"]
            transition_b = per_model_metrics[model_b]["transition_mae"]

            if stable_a == stable_b or transition_a == transition_b:
                continue

            if stable_a < stable_b and transition_a > transition_b:
                switch_to = model_b
                favored_stable = model_a
                delta_stable = stable_b - stable_a
                delta_transition = transition_a - transition_b
            elif stable_b < stable_a and transition_b > transition_a:
                switch_to = model_a
                favored_stable = model_b
                delta_stable = stable_a - stable_b
                delta_transition = transition_b - transition_a
            else:
                continue

            asset_thresholds.append(
                {
                    "stable_favored_model": favored_stable,
                    "transition_favored_model": switch_to,
                    "switch_multiplier_factor": float(delta_stable / delta_transition),
                    "stable_delta": float(delta_stable),
                    "transition_delta": float(delta_transition),
                }
            )
        thresholds[stock_name] = asset_thresholds
    return thresholds


def case_studies(per_stock_detail: dict, points: dict[str, dict[str, float]]) -> dict:
    aggregate_frontier = {}
    for model_name in next(iter(per_stock_detail.values())).keys():
        aggregate_frontier[model_name] = {
            "mean_stable_mae": float(
                np.mean([asset_metrics[model_name]["stable_mae"] for asset_metrics in per_stock_detail.values()])
            ),
            "mean_transition_mae": float(
                np.mean([asset_metrics[model_name]["transition_mae"] for asset_metrics in per_stock_detail.values()])
            ),
            "mean_excess_mae": float(
                np.mean([asset_metrics[model_name]["excess_mae"] for asset_metrics in per_stock_detail.values()])
            ),
            "mean_tfi": float(
                np.mean([asset_metrics[model_name]["tfi"] for asset_metrics in per_stock_detail.values()])
            ),
        }

    transition_sensitive_point = points["transition_sensitive"]
    largest_gap_asset = None
    largest_gap_value = -np.inf
    for stock_name, per_model_metrics in per_stock_detail.items():
        same_result = selector_result_with_normalization(
            per_model_metrics=per_model_metrics,
            selector_metric=SELECTORS["same_period_mae"],
            transition_share=transition_sensitive_point["transition_share"],
            transition_cost=transition_sensitive_point["transition_cost"],
        )
        transition_result = selector_result_with_normalization(
            per_model_metrics=per_model_metrics,
            selector_metric=SELECTORS["transition_mae"],
            transition_share=transition_sensitive_point["transition_share"],
            transition_cost=transition_sensitive_point["transition_cost"],
        )
        regret_gap = same_result["relative_regret"] - transition_result["relative_regret"]
        if regret_gap > largest_gap_value:
            largest_gap_asset = stock_name
            largest_gap_value = regret_gap

    return {
        "aggregate_frontier": aggregate_frontier,
        "largest_gap_asset": largest_gap_asset,
        "largest_gap_operating_point": transition_sensitive_point,
        "largest_gap_value": float(largest_gap_value),
        "largest_gap_asset_metrics": per_stock_detail[largest_gap_asset],
    }


def main() -> None:
    raw = json.loads(INPUT_PATH.read_text())
    per_stock_detail = raw["per_stock_detail"]

    empirical_transition_share = compute_empirical_transition_share(per_stock_detail)
    focus_points = {
        "aggregate_like": {
            "transition_share": round(empirical_transition_share, 4),
            "transition_cost": 1.0,
        },
        "transition_sensitive": {
            "transition_share": 0.20,
            "transition_cost": 8.0,
        },
        "rare_high_cost": {
            "transition_share": 0.10,
            "transition_cost": 16.0,
        },
        "broad_high_cost": {
            "transition_share": 0.30,
            "transition_cost": 4.0,
        },
    }

    output = {
        "config": {
            "input_file": str(INPUT_PATH.name),
            "n_assets": len(per_stock_detail),
            "selectors": SELECTORS,
            "primary_selector_keys": PRIMARY_SELECTOR_KEYS,
            "transition_share_grid": TRANSITION_SHARE_GRID,
            "transition_cost_grid": TRANSITION_COST_GRID,
            "empirical_transition_share": empirical_transition_share,
            "normalization": "per_asset_regret / oracle_objective",
        },
        "focus_points": focus_point_summary(per_stock_detail, focus_points),
        "subset_robustness": subset_robustness(per_stock_detail, focus_points),
        "budget_stratification": budget_stratification(per_stock_detail, focus_points),
        "case_studies": case_studies(per_stock_detail, focus_points),
        "selector_surface": selector_surface(per_stock_detail),
        "pairwise_switch_thresholds": pairwise_switch_thresholds(per_stock_detail),
    }

    OUTPUT_PATH.write_text(json.dumps(output, indent=2))
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
