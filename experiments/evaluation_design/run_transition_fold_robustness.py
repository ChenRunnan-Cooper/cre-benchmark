#!/usr/bin/env python3
"""
Leave-one-transition-out robustness for the real equity benchmark.

This script re-computes transition MAE at the level of individual shared
macro transitions, then re-runs the operating-point selector analysis after
dropping one transition at a time.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cre.metrics import evaluate_metric_selector
from cre.regime_detection import detect_regimes_vix_anchor, build_regime_result
from cre.splits import generate_all_windows
from experiments.robustness.run_same_period_analysis import (
    SP500_STOCKS,
    evaluate_on_windows,
    load_model,
)

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BASE_INPUT_PATH = RESULTS_DIR / "same_period_analysis.json"
OUTPUT_PATH = RESULTS_DIR / "transition_fold_robustness.json"

MODEL_NAMES = [
    "chronos-t5-tiny",
    "chronos-t5-base",
    "moirai-small",
    "PatchTST",
    "arima",
    "ets",
]

PRIMARY_SELECTORS = {
    "standard_holdout_mae": "std_mae",
    "same_period_mae": "same_period_mae",
    "transition_mae": "transition_mae",
}

TRANSITION_SHARE_GRID = [round(x, 2) for x in np.linspace(0.01, 0.30, 30)]
TRANSITION_COST_GRID = [1, 2, 4, 6, 8, 10, 12, 16, 20]
KEY_POINTS = {
    "aggregate_like": {"transition_share": 0.071, "transition_cost": 1.0},
    "transition_sensitive": {"transition_share": 0.20, "transition_cost": 8.0},
    "rare_high_cost": {"transition_share": 0.10, "transition_cost": 16.0},
    "broad_high_cost": {"transition_share": 0.30, "transition_cost": 4.0},
}
NORMALIZATION_EPS = 1e-8


def normalized_regret(result: dict) -> float:
    return float(result["regret"] / max(result["oracle_utility"], NORMALIZATION_EPS))


def summarize_results(results: list[dict]) -> dict:
    rel = np.asarray([normalized_regret(result) for result in results], dtype=float)
    raw = np.asarray([result["regret"] for result in results], dtype=float)
    return {
        "mean_relative_regret": float(np.mean(rel)),
        "median_relative_regret": float(np.median(rel)),
        "mean_regret": float(np.mean(raw)),
    }


def load_series(n_stocks: int = 20) -> tuple[dict[str, np.ndarray], object]:
    tickers = ["^GSPC", "^VIX"] + SP500_STOCKS[:n_stocks]
    raw = yf.download(tickers, start="2015-01-01", end="2025-12-31", progress=False)
    prices_df = raw["Close"].dropna(axis=0, how="all")

    index_prices = prices_df["^GSPC"].dropna().values.astype(float)
    vix_values = prices_df["^VIX"].dropna().values.astype(float)
    common_len = min(len(index_prices), len(vix_values))
    index_prices = index_prices[:common_len]
    vix_values = vix_values[:common_len]

    changepoints = detect_regimes_vix_anchor(vix_values, threshold=25, min_regime_length=30)
    regime_result = build_regime_result(common_len, changepoints, window_half_width=10)

    all_series = {"SP500_Index": index_prices}
    for ticker in SP500_STOCKS[:n_stocks]:
        if ticker in prices_df.columns:
            s = prices_df[ticker].values.astype(float)
            filled = pd.Series(s[:common_len]).ffill().bfill().values
            valid_ratio = (~np.isnan(s[:common_len])).sum() / common_len
            if valid_ratio > 0.8:
                all_series[ticker] = filled

    return all_series, regime_result


def compute_transition_groups(
    all_series: dict[str, np.ndarray],
    regime_result,
    context_length: int = 128,
    horizon: int = 5,
    device: str = "cpu",
) -> dict:
    grouped = {}

    patchtst_model = None
    if "PatchTST" in MODEL_NAMES:
        from models.patchtst_wrapper import PatchTSTForecaster

        patchtst_model = PatchTSTForecaster(context_length=context_length, horizon=horizon)
        train_data = all_series["SP500_Index"][: int(len(all_series["SP500_Index"]) * 0.6)]
        patchtst_model.train_model(train_data)

    for model_name in MODEL_NAMES:
        if model_name == "PatchTST" and patchtst_model is not None:
            model = patchtst_model
        else:
            model = load_model(model_name, horizon, device)

        grouped[model_name] = {}
        for stock_name, series in all_series.items():
            windows = generate_all_windows(
                regime_result,
                len(series),
                context_length=context_length,
                horizon=horizon,
                stride=horizon,
            )
            per_transition = {}
            for transition_idx in range(len(regime_result.changepoints)):
                transition_windows = [
                    window
                    for window in windows["cr_transition"]
                    if window.transition_idx == transition_idx
                ]
                errors = evaluate_on_windows(model, series, transition_windows, horizon)
                per_transition[str(transition_idx)] = {
                    "mae": float(np.mean(errors)) if errors else float("nan"),
                    "n_windows": len(errors),
                }
            grouped[model_name][stock_name] = per_transition

        if hasattr(model, "release") and model_name != "PatchTST":
            model.release()

    return grouped


def build_fold_metrics(
    base_metrics: dict,
    transition_groups: dict,
    excluded_transition: str,
) -> dict:
    per_stock_fold = {}
    for stock_name, per_model in base_metrics.items():
        per_stock_fold[stock_name] = {}
        for model_name, metrics in per_model.items():
            kept = [
                transition_groups[model_name][stock_name][t]
                for t in transition_groups[model_name][stock_name]
                if t != excluded_transition
            ]
            kept_mae_weighted = sum(item["mae"] * item["n_windows"] for item in kept)
            kept_n = sum(item["n_windows"] for item in kept)
            transition_mae = kept_mae_weighted / kept_n

            stable_mae = metrics["stable_mae"]
            n_stable = metrics["n_stable_windows"]
            same_period_mae = (
                stable_mae * n_stable + transition_mae * kept_n
            ) / (n_stable + kept_n)

            per_stock_fold[stock_name][model_name] = {
                **metrics,
                "transition_mae": float(transition_mae),
                "same_period_mae": float(same_period_mae),
                "n_transition_windows": int(kept_n),
            }
        # remove excluded transition count from stock metrics if desired
    return per_stock_fold


def evaluate_surface(per_stock_detail: dict) -> dict:
    cell_best_counts = Counter()
    key_point_results = {}

    for transition_share in TRANSITION_SHARE_GRID:
        for transition_cost in TRANSITION_COST_GRID:
            selector_results = {selector_name: [] for selector_name in PRIMARY_SELECTORS}
            for per_model_metrics in per_stock_detail.values():
                for selector_name, metric_name in PRIMARY_SELECTORS.items():
                    result = evaluate_metric_selector(
                        per_model_metrics=per_model_metrics,
                        selector_metric=metric_name,
                        transition_share=transition_share,
                        transition_cost=transition_cost,
                    )
                    selector_results[selector_name].append(result)
            selector_summary = {
                selector_name: summarize_results(results)
                for selector_name, results in selector_results.items()
            }
            best_selector = min(
                selector_summary,
                key=lambda selector_name: selector_summary[selector_name]["mean_relative_regret"],
            )
            cell_best_counts[best_selector] += 1

            for point_name, point in KEY_POINTS.items():
                if (
                    abs(point["transition_share"] - transition_share) < 1e-12
                    and abs(point["transition_cost"] - transition_cost) < 1e-12
                ):
                    key_point_results[point_name] = {
                        "best_selector": best_selector,
                        "selector_summary": selector_summary,
                    }

    return {
        "cell_best_counts": dict(cell_best_counts),
        "key_points": key_point_results,
    }


def main() -> None:
    base = json.loads(BASE_INPUT_PATH.read_text())["per_stock_detail"]
    all_series, regime_result = load_series()
    transition_groups = compute_transition_groups(all_series, regime_result)

    output = {
        "config": {
            "model_names": MODEL_NAMES,
            "n_assets": len(base),
            "changepoints": regime_result.changepoints,
            "n_transitions": len(regime_result.changepoints),
            "key_points": KEY_POINTS,
            "transition_share_grid": TRANSITION_SHARE_GRID,
            "transition_cost_grid": TRANSITION_COST_GRID,
        },
        "full_sample": evaluate_surface(base),
        "folds": {},
    }

    for transition_idx in range(len(regime_result.changepoints)):
        excluded = str(transition_idx)
        fold_metrics = build_fold_metrics(base, transition_groups, excluded_transition=excluded)
        output["folds"][f"exclude_T{transition_idx}"] = evaluate_surface(fold_metrics)

    OUTPUT_PATH.write_text(json.dumps(output, indent=2))
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
