#!/usr/bin/env python3
"""
Controlled synthetic regime-shift suite for evaluation-design analysis.

The goal is not to benchmark SOTA forecasters, but to study when different
evaluation criteria recover the deployment objective under known shifts.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cre.metrics import (
    compute_excess_transition_error,
    compute_peak_shock,
    compute_recovery_area,
    compute_tfi,
    evaluate_metric_selector,
)

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RESULTS_DIR / "synthetic_regime_suite.json"

SHIFT_TYPES = ["level_shift", "variance_shift", "trend_shift", "seasonality_shift"]
SHIFT_MAGNITUDES = [0.75, 1.5]
TRANSITION_DURATIONS = [4, 12]
SNR_LEVELS = [2.0, 4.0]
CONTEXT_HORIZON_PAIRS = [(48, 6), (48, 12), (24, 12)]
N_TRIALS = 24

TRANSITION_SHARE_GRID = [0.01, 0.05, 0.10, 0.20, 0.30]
TRANSITION_COST_GRID = [1, 2, 4, 8, 16]

SELECTORS = {
    "same_period_mae": "same_period_mae",
    "transition_mae": "transition_mae",
    "excess_transition_error": "excess_mae",
    "tfi_diagnostic": "tfi",
}

SEASONAL_PERIOD = 12
TOTAL_LENGTH = 240
SHIFT_START = 120


@dataclass
class EpisodeConfig:
    shift_type: str
    magnitude: float
    transition_duration: int
    snr: float
    context_length: int
    horizon: int
    seed: int


def predict_mean(context: np.ndarray, horizon: int) -> np.ndarray:
    return np.full(horizon, float(np.mean(context)))


def predict_last_value(context: np.ndarray, horizon: int) -> np.ndarray:
    return np.full(horizon, float(context[-1]))


def predict_ewma(context: np.ndarray, horizon: int, alpha: float = 0.35) -> np.ndarray:
    level = float(context[0])
    for value in context[1:]:
        level = alpha * float(value) + (1.0 - alpha) * level
    return np.full(horizon, level)


def predict_drift(context: np.ndarray, horizon: int) -> np.ndarray:
    recent = context[-min(len(context), 24):]
    x = np.arange(len(recent), dtype=float)
    slope, intercept = np.polyfit(x, recent, deg=1)
    future_x = np.arange(len(recent), len(recent) + horizon, dtype=float)
    return slope * future_x + intercept


def predict_seasonal_naive(context: np.ndarray, horizon: int, period: int = SEASONAL_PERIOD) -> np.ndarray:
    if len(context) < period:
        return predict_last_value(context, horizon)
    last_cycle = context[-period:]
    repeats = int(np.ceil(horizon / period))
    return np.tile(last_cycle, repeats)[:horizon]


FORECASTERS = {
    "mean": predict_mean,
    "last_value": predict_last_value,
    "ewma": predict_ewma,
    "drift": predict_drift,
    "seasonal_naive": predict_seasonal_naive,
}


def build_signal(config: EpisodeConfig) -> np.ndarray:
    rng = np.random.default_rng(config.seed)
    t = np.arange(TOTAL_LENGTH, dtype=float)

    base_level = 0.0
    base_trend = 0.01
    base_amp = 1.0
    base_period = float(SEASONAL_PERIOD)
    noise_std = max(0.05, base_amp / config.snr)

    level = np.full(TOTAL_LENGTH, base_level, dtype=float)
    trend = np.full(TOTAL_LENGTH, base_trend, dtype=float)
    amplitude = np.full(TOTAL_LENGTH, base_amp, dtype=float)
    period = np.full(TOTAL_LENGTH, base_period, dtype=float)
    local_noise_std = np.full(TOTAL_LENGTH, noise_std, dtype=float)

    shift_end = SHIFT_START + config.transition_duration
    blend = np.ones(TOTAL_LENGTH, dtype=float)
    transition_idx = np.arange(SHIFT_START, min(shift_end, TOTAL_LENGTH))
    if transition_idx.size > 0:
        blend[transition_idx] = np.linspace(0.0, 1.0, transition_idx.size)
    blend[:SHIFT_START] = 0.0

    post_level = base_level
    post_trend = base_trend
    post_amp = base_amp
    post_period = base_period
    post_noise_std = noise_std

    if config.shift_type == "level_shift":
        post_level = base_level + config.magnitude
    elif config.shift_type == "variance_shift":
        post_noise_std = noise_std * (1.0 + config.magnitude)
    elif config.shift_type == "trend_shift":
        post_trend = base_trend + 0.03 * config.magnitude
    elif config.shift_type == "seasonality_shift":
        post_period = max(6.0, base_period / (1.0 + 0.4 * config.magnitude))
        post_amp = base_amp * (1.0 + 0.25 * config.magnitude)
    else:
        raise ValueError(f"unknown shift_type: {config.shift_type}")

    level = (1.0 - blend) * level + blend * post_level
    trend = (1.0 - blend) * trend + blend * post_trend
    amplitude = (1.0 - blend) * amplitude + blend * post_amp
    period = (1.0 - blend) * period + blend * post_period
    local_noise_std = (1.0 - blend) * local_noise_std + blend * post_noise_std

    phase = 2.0 * np.pi * t / period
    clean_signal = level + trend * t + amplitude * np.sin(phase)
    noise = rng.normal(loc=0.0, scale=local_noise_std, size=TOTAL_LENGTH)
    return clean_signal + noise


def evaluate_episode(config: EpisodeConfig) -> dict:
    series = build_signal(config)
    shift_end = SHIFT_START + config.transition_duration
    transition_margin = max(config.horizon, config.transition_duration)

    stable_errors = defaultdict(list)
    transition_errors = defaultdict(list)
    all_eval_errors = defaultdict(list)

    for target_start in range(config.context_length, TOTAL_LENGTH - config.horizon):
        target_end = target_start + config.horizon
        context = series[target_start - config.context_length:target_start]
        target = series[target_start:target_end]

        is_transition = (
            target_start < shift_end + transition_margin
            and target_end > SHIFT_START - transition_margin
        )
        is_stable = (
            target_end <= SHIFT_START - transition_margin
            or target_start >= shift_end + transition_margin
        )

        if not is_transition and not is_stable:
            continue

        for model_name, forecaster in FORECASTERS.items():
            pred = forecaster(context, config.horizon)
            error = float(np.mean(np.abs(pred - target)))
            all_eval_errors[model_name].append(error)
            if is_transition:
                transition_errors[model_name].append(error)
            if is_stable:
                stable_errors[model_name].append(error)

    one_step_pre = defaultdict(list)
    one_step_post = defaultdict(list)
    for target_start in range(config.context_length, TOTAL_LENGTH - 1):
        context = series[target_start - config.context_length:target_start]
        target = float(series[target_start])
        for model_name, forecaster in FORECASTERS.items():
            pred = float(forecaster(context, 1)[0])
            abs_error = abs(pred - target)
            if target_start < SHIFT_START:
                one_step_pre[model_name].append(abs_error)
            elif target_start < min(SHIFT_START + 24, TOTAL_LENGTH):
                one_step_post[model_name].append(abs_error)

    per_model = {}
    for model_name in FORECASTERS:
        stable_arr = np.asarray(stable_errors[model_name], dtype=float)
        transition_arr = np.asarray(transition_errors[model_name], dtype=float)
        all_arr = np.asarray(all_eval_errors[model_name], dtype=float)
        baseline = float(np.mean(one_step_pre[model_name][-24:]))
        post_arr = np.asarray(one_step_post[model_name], dtype=float)

        per_model[model_name] = {
            "stable_mae": float(np.mean(stable_arr)),
            "transition_mae": float(np.mean(transition_arr)),
            "same_period_mae": float(np.mean(all_arr)),
            "excess_mae": compute_excess_transition_error(transition_arr, stable_arr),
            "tfi": compute_tfi(transition_arr, stable_arr),
            "peak_shock": compute_peak_shock(post_arr, baseline_mae=baseline, rolling_window=3),
            "recovery_area": compute_recovery_area(post_arr, baseline_mae=baseline),
            "n_stable_windows": int(stable_arr.size),
            "n_transition_windows": int(transition_arr.size),
        }

    return {
        "config": {
            "shift_type": config.shift_type,
            "magnitude": config.magnitude,
            "transition_duration": config.transition_duration,
            "snr": config.snr,
            "context_length": config.context_length,
            "horizon": config.horizon,
            "horizon_context_ratio": round(config.horizon / config.context_length, 4),
            "seed": config.seed,
        },
        "per_model": per_model,
    }


def selector_regret_surface(episodes: list[dict]) -> dict:
    surface = {}
    for shift_type in SHIFT_TYPES:
        shift_episodes = [
            episode for episode in episodes
            if episode["config"]["shift_type"] == shift_type
        ]
        surface[shift_type] = {}
        for transition_share in TRANSITION_SHARE_GRID:
            p_key = f"{transition_share:.2f}"
            surface[shift_type][p_key] = {}
            for transition_cost in TRANSITION_COST_GRID:
                selector_regrets = {selector_name: [] for selector_name in SELECTORS}
                selector_choices = {selector_name: Counter() for selector_name in SELECTORS}
                oracle_choices = Counter()

                for episode in shift_episodes:
                    per_selector_results = {}
                    for selector_name, metric_name in SELECTORS.items():
                        result = evaluate_metric_selector(
                            per_model_metrics=episode["per_model"],
                            selector_metric=metric_name,
                            transition_share=transition_share,
                            transition_cost=transition_cost,
                        )
                        selector_regrets[selector_name].append(result["regret"])
                        selector_choices[selector_name][result["selected_model"]] += 1
                        per_selector_results[selector_name] = result
                    oracle_choices[next(iter(per_selector_results.values()))["oracle_model"]] += 1

                selector_summary = {
                    selector_name: {
                        "mean_regret": float(np.mean(regrets)),
                        "median_regret": float(np.median(regrets)),
                        "winner_counts": dict(selector_choices[selector_name]),
                    }
                    for selector_name, regrets in selector_regrets.items()
                }
                best_selector = min(
                    selector_summary,
                    key=lambda selector_name: selector_summary[selector_name]["mean_regret"],
                )
                surface[shift_type][p_key][str(transition_cost)] = {
                    "selector_summary": selector_summary,
                    "best_selector": best_selector,
                    "oracle_model_counts": dict(oracle_choices),
                }
    return surface


def response_summary(episodes: list[dict]) -> dict:
    summary = {}
    for shift_type in SHIFT_TYPES:
        summary[shift_type] = {}
        for model_name in FORECASTERS:
            peak_shocks = []
            recovery_areas = []
            for episode in episodes:
                if episode["config"]["shift_type"] != shift_type:
                    continue
                peak_shocks.append(episode["per_model"][model_name]["peak_shock"])
                recovery_areas.append(episode["per_model"][model_name]["recovery_area"])
            summary[shift_type][model_name] = {
                "mean_peak_shock": float(np.mean(peak_shocks)),
                "mean_recovery_area": float(np.mean(recovery_areas)),
            }
    return summary


def configuration_slices(episodes: list[dict], transition_share: float, transition_cost: float) -> dict:
    slices = {}
    for shift_type in SHIFT_TYPES:
        by_config = defaultdict(list)
        for episode in episodes:
            if episode["config"]["shift_type"] != shift_type:
                continue
            key = (
                f"mag={episode['config']['magnitude']}"
                f"|dur={episode['config']['transition_duration']}"
                f"|snr={episode['config']['snr']}"
                f"|ratio={episode['config']['horizon_context_ratio']}"
            )
            by_config[key].append(episode)

        slices[shift_type] = {}
        for config_key, bucket in by_config.items():
            selector_regrets = {selector_name: [] for selector_name in SELECTORS}
            for episode in bucket:
                for selector_name, metric_name in SELECTORS.items():
                    result = evaluate_metric_selector(
                        per_model_metrics=episode["per_model"],
                        selector_metric=metric_name,
                        transition_share=transition_share,
                        transition_cost=transition_cost,
                    )
                    selector_regrets[selector_name].append(result["regret"])
            slices[shift_type][config_key] = {
                selector_name: float(np.mean(regrets))
                for selector_name, regrets in selector_regrets.items()
            }
    return slices


def main() -> None:
    episodes = []
    seed = 0
    for shift_type in SHIFT_TYPES:
        for magnitude in SHIFT_MAGNITUDES:
            for transition_duration in TRANSITION_DURATIONS:
                for snr in SNR_LEVELS:
                    for context_length, horizon in CONTEXT_HORIZON_PAIRS:
                        for _ in range(N_TRIALS):
                            config = EpisodeConfig(
                                shift_type=shift_type,
                                magnitude=magnitude,
                                transition_duration=transition_duration,
                                snr=snr,
                                context_length=context_length,
                                horizon=horizon,
                                seed=seed,
                            )
                            episodes.append(evaluate_episode(config))
                            seed += 1

    output = {
        "config": {
            "shift_types": SHIFT_TYPES,
            "shift_magnitudes": SHIFT_MAGNITUDES,
            "transition_durations": TRANSITION_DURATIONS,
            "snr_levels": SNR_LEVELS,
            "context_horizon_pairs": CONTEXT_HORIZON_PAIRS,
            "n_trials_per_config": N_TRIALS,
            "transition_share_grid": TRANSITION_SHARE_GRID,
            "transition_cost_grid": TRANSITION_COST_GRID,
            "selectors": SELECTORS,
            "n_episodes": len(episodes),
        },
        "selector_regret_surface": selector_regret_surface(episodes),
        "response_summary": response_summary(episodes),
        "configuration_slices_transition_sensitive": configuration_slices(
            episodes,
            transition_share=0.20,
            transition_cost=8.0,
        ),
    }

    OUTPUT_PATH.write_text(json.dumps(output, indent=2))
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
