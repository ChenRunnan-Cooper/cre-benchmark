#!/usr/bin/env python3
"""
Generate E&D-style figures centered on selection regret and evaluation design.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cre")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DISPLAY_NAMES = {
    "chronos-t5-tiny": "Chronos-Tiny",
    "chronos-t5-base": "Chronos-Base",
    "moirai-small": "Moirai",
    "PatchTST": "PatchTST",
    "arima": "ARIMA",
    "ets": "ETS",
    "mean": "Mean",
    "last_value": "Last Value",
    "ewma": "EWMA",
    "drift": "Drift",
    "seasonal_naive": "Seasonal Naive",
}

MODEL_COLORS = {
    "chronos-t5-tiny": "#4C78A8",
    "chronos-t5-base": "#72B7B2",
    "moirai-small": "#54A24B",
    "PatchTST": "#F58518",
    "arima": "#E45756",
    "ets": "#B279A2",
    "mean": "#9C755F",
    "last_value": "#4C78A8",
    "ewma": "#72B7B2",
    "drift": "#F58518",
    "seasonal_naive": "#54A24B",
}

SELECTOR_ORDER = [
    "same_period_mae",
    "transition_mae",
    "standard_holdout_mae",
    "excess_transition_error",
    "tfi_diagnostic",
]

SELECTOR_DISPLAY = {
    "same_period_mae": "Aggregate MAE",
    "transition_mae": "Transition MAE",
    "standard_holdout_mae": "Holdout MAE",
    "excess_transition_error": "Excess Transition",
    "tfi_diagnostic": "TFI",
}

SELECTOR_COLORS = {
    "same_period_mae": "#4C78A8",
    "transition_mae": "#54A24B",
    "standard_holdout_mae": "#9D9D9D",
    "excess_transition_error": "#F58518",
    "tfi_diagnostic": "#E45756",
}

HEATMAP_SELECTORS = ["same_period_mae", "transition_mae", "standard_holdout_mae"]

FIG1_LABEL_OFFSETS = {
    "chronos-t5-tiny": (10, 6),
    "chronos-t5-base": (8, -10),
    "moirai-small": (10, 4),
    "PatchTST": (10, 6),
    "arima": (10, 8),
    "ets": (-28, 8),
}

FIG5_LABEL_OFFSETS = {
    "mean": (8, 2),
    "last_value": (4, 6),
    "ewma": (4, 6),
    "drift": (4, 6),
    "seasonal_naive": (4, 6),
}

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
    }
)


def load_json(filename: str) -> dict:
    return json.loads((RESULTS_DIR / filename).read_text())


def selector_to_index(selector_name: str) -> int:
    if selector_name not in HEATMAP_SELECTORS:
        return len(HEATMAP_SELECTORS) - 1
    return HEATMAP_SELECTORS.index(selector_name)


def annotate_scatter_points(
    ax,
    points: dict[str, dict[str, float]],
    x_key: str,
    y_key: str,
    offsets: dict[str, tuple[int, int]],
) -> None:
    for model_name, metrics in points.items():
        dx, dy = offsets.get(model_name, (5, 5))
        ax.annotate(
            DISPLAY_NAMES.get(model_name, model_name),
            (metrics[x_key], metrics[y_key]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=10,
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.75,
            },
        )


def plot_case_study_pareto(selection_data: dict) -> None:
    case = selection_data["case_studies"]
    focus = selection_data["focus_points"]
    asset_name = case["largest_gap_asset"]
    asset_metrics = case["largest_gap_asset_metrics"]

    fig, ax = plt.subplots(figsize=(9, 6.2))

    for model_name, metrics in asset_metrics.items():
        ax.scatter(
            metrics["stable_mae"],
            metrics["transition_mae"],
            s=90,
            color=MODEL_COLORS.get(model_name, "#333333"),
            zorder=3,
        )
    annotate_scatter_points(
        ax=ax,
        points=asset_metrics,
        x_key="stable_mae",
        y_key="transition_mae",
        offsets=FIG1_LABEL_OFFSETS,
    )

    operating_points = {
        "Aggregate-like": focus["aggregate_like"],
        "Transition-sensitive": focus["transition_sensitive"],
    }
    line_styles = {
        "Aggregate-like": {"color": "#4C78A8", "linestyle": "--"},
        "Transition-sensitive": {"color": "#54A24B", "linestyle": "-."},
    }

    x_values = np.linspace(
        min(metrics["stable_mae"] for metrics in asset_metrics.values()) - 0.5,
        max(metrics["stable_mae"] for metrics in asset_metrics.values()) + 0.5,
        200,
    )

    legend_handles = []
    for label, point in operating_points.items():
        selector_key = "same_period_mae" if label == "Aggregate-like" else "transition_mae"
        chosen_model = min(asset_metrics, key=lambda model_name: asset_metrics[model_name][selector_key])
        chosen_stable = asset_metrics[chosen_model]["stable_mae"]
        chosen_transition = asset_metrics[chosen_model]["transition_mae"]
        utility = (
            (1.0 - point["transition_share"]) * chosen_stable
            + point["transition_cost"] * point["transition_share"] * chosen_transition
        )
        y_values = (
            utility
            - (1.0 - point["transition_share"]) * x_values
        ) / (point["transition_cost"] * point["transition_share"])

        style = line_styles[label]
        ax.plot(x_values, y_values, linewidth=2.0, **style)
        ax.scatter(
            chosen_stable,
            chosen_transition,
            s=220,
            facecolors="none",
            edgecolors=style["color"],
            linewidth=2.2,
            zorder=4,
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=2,
                label=(
                    f"{label}: p={point['transition_share']}, "
                    f"$\\lambda$={point['transition_cost']}"
                ),
            )
        )

    ax.set_xlabel("Stable-period MAE")
    ax.set_ylabel("Transition-period MAE")
    ax.set_title(f"Pareto Geometry on {asset_name}")
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.10),
        ncol=2,
        frameon=False,
        columnspacing=1.4,
        handlelength=2.2,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES_DIR / "fig1_tsla_pareto_front.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_real_regret_surface(selection_data: dict) -> None:
    surface = selection_data["selector_surface"]
    p_values = selection_data["config"]["transition_share_grid"]
    lambda_values = selection_data["config"]["transition_cost_grid"]

    best_selector_grid = np.zeros((len(lambda_values), len(p_values)))
    regret_gap_grid = np.zeros((len(lambda_values), len(p_values)))

    for p_idx, transition_share in enumerate(p_values):
        p_key = f"{transition_share:.2f}"
        for lam_idx, transition_cost in enumerate(lambda_values):
            cell = surface[p_key][str(transition_cost)]
            best_selector = cell["best_selector"]
            best_selector_grid[lam_idx, p_idx] = selector_to_index(best_selector)
            selector_summary = cell["selector_summary"]
            regret_gap_grid[lam_idx, p_idx] = (
                selector_summary["same_period_mae"]["mean_relative_regret"]
                - selector_summary["transition_mae"]["mean_relative_regret"]
            )

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.6))

    cmap = ListedColormap([
        SELECTOR_COLORS["same_period_mae"],
        SELECTOR_COLORS["transition_mae"],
        SELECTOR_COLORS["standard_holdout_mae"],
    ])
    axes[0].imshow(
        best_selector_grid,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=-0.5,
        vmax=len(HEATMAP_SELECTORS) - 0.5,
    )
    axes[0].set_title("Best Selector by Operating Point")
    axes[0].set_xlabel("Transition share p")
    axes[0].set_ylabel("Transition cost $\\lambda$")
    axes[0].set_xticks(np.arange(len(p_values))[::4])
    axes[0].set_xticklabels([f"{p_values[i]:.2f}" for i in range(len(p_values))[::4]])
    axes[0].set_yticks(np.arange(len(lambda_values)))
    axes[0].set_yticklabels([str(v) for v in lambda_values])

    im = axes[1].imshow(
        regret_gap_grid,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
    )
    axes[1].set_title("Mean Normalized Regret Gap: Aggregate MAE - Transition MAE")
    axes[1].set_xlabel("Transition share p")
    axes[1].set_ylabel("Transition cost $\\lambda$")
    axes[1].set_xticks(np.arange(len(p_values))[::4])
    axes[1].set_xticklabels([f"{p_values[i]:.2f}" for i in range(len(p_values))[::4]])
    axes[1].set_yticks(np.arange(len(lambda_values)))
    axes[1].set_yticklabels([str(v) for v in lambda_values])
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    legend_handles = [
        Line2D([0], [0], color=SELECTOR_COLORS[name], linewidth=6, label=SELECTOR_DISPLAY[name])
        for name in HEATMAP_SELECTORS
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        columnspacing=1.4,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES_DIR / "fig2_real_regret_surface.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_subset_robustness(selection_data: dict) -> None:
    subset = selection_data["subset_robustness"]["by_point"]
    point_order = ["aggregate_like", "transition_sensitive", "rare_high_cost", "broad_high_cost"]
    point_labels = ["Aggregate-like", "Transition-sensitive", "Rare/high-cost", "Broad/high-cost"]

    transition_better = [subset[name]["transition_better_than_same_period_subsets"] for name in point_order]
    same_better = [subset[name]["same_period_better_than_transition_subsets"] for name in point_order]

    x = np.arange(len(point_order))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    ax.bar(x - width / 2, same_better, width, color=SELECTOR_COLORS["same_period_mae"], label="Aggregate MAE better")
    ax.bar(x + width / 2, transition_better, width, color=SELECTOR_COLORS["transition_mae"], label="Transition MAE better")

    ax.set_xticks(x)
    ax.set_xticklabels(point_labels)
    ax.set_ylabel("# model subsets")
    ax.set_title("Subset Robustness over All 57 Model Pools")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=False,
    )

    for idx, value in enumerate(same_better):
        ax.text(idx - width / 2, value + 1, str(value), ha="center", va="bottom")
    for idx, value in enumerate(transition_better):
        ax.text(idx + width / 2, value + 1, str(value), ha="center", va="bottom")

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "fig3_subset_robustness.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_synthetic_regret_maps(synthetic_data: dict) -> None:
    surface = synthetic_data["selector_regret_surface"]
    p_values = synthetic_data["config"]["transition_share_grid"]
    lambda_values = synthetic_data["config"]["transition_cost_grid"]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.8))
    cmap = ListedColormap([
        SELECTOR_COLORS["same_period_mae"],
        SELECTOR_COLORS["transition_mae"],
        SELECTOR_COLORS["standard_holdout_mae"],
    ])

    for ax, shift_type in zip(axes.flat, surface):
        selector_grid = np.zeros((len(lambda_values), len(p_values)))
        for p_idx, transition_share in enumerate(p_values):
            p_key = f"{transition_share:.2f}"
            for lam_idx, transition_cost in enumerate(lambda_values):
                selector_grid[lam_idx, p_idx] = selector_to_index(
                    surface[shift_type][p_key][str(transition_cost)]["best_selector"]
                )

        ax.imshow(
            selector_grid,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=-0.5,
            vmax=len(HEATMAP_SELECTORS) - 0.5,
        )
        ax.set_title(shift_type.replace("_", " ").title())
        ax.set_xlabel("Transition share p")
        ax.set_ylabel("Transition cost $\\lambda$")
        ax.set_xticks(np.arange(len(p_values)))
        ax.set_xticklabels([f"{p:.2f}" for p in p_values])
        ax.set_yticks(np.arange(len(lambda_values)))
        ax.set_yticklabels([str(v) for v in lambda_values])

    legend_handles = [
        Line2D([0], [0], color=SELECTOR_COLORS[name], linewidth=6, label=SELECTOR_DISPLAY[name])
        for name in HEATMAP_SELECTORS
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
        columnspacing=1.4,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "fig4_synthetic_regret_maps.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_response_diagnostics(synthetic_data: dict) -> None:
    response = synthetic_data["response_summary"]
    shifts = ["level_shift", "trend_shift"]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
    for ax, shift_type in zip(axes, shifts):
        for model_name, metrics in response[shift_type].items():
            ax.scatter(
                metrics["mean_peak_shock"],
                metrics["mean_recovery_area"],
                s=90,
                color=MODEL_COLORS.get(model_name, "#333333"),
            )
        annotate_scatter_points(
            ax=ax,
            points=response[shift_type],
            x_key="mean_peak_shock",
            y_key="mean_recovery_area",
            offsets=FIG5_LABEL_OFFSETS,
        )

        ax.set_title(shift_type.replace("_", " ").title())
        ax.set_xlabel("Mean Peak Shock")
        ax.set_ylabel("Mean Recovery Area")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_response_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    selection_data = load_json("selection_regret_analysis.json")
    synthetic_data = load_json("synthetic_regime_suite.json")

    plot_case_study_pareto(selection_data)
    plot_real_regret_surface(selection_data)
    plot_subset_robustness(selection_data)
    plot_synthetic_regret_maps(synthetic_data)
    plot_response_diagnostics(synthetic_data)

    print(f"saved figures to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
