"""
CRE evaluation-design metrics.

TFI 仍然保留, 但现在定位为 transition amplification diagnostic,
而不是主选择准则。主分析围绕 deployment utility 与 selection regret。
"""

import numpy as np
from scipy.stats import kendalltau


def compute_tfi(
    errors_transition: np.ndarray,
    errors_stable: np.ndarray,
) -> float:
    """
    计算单个 (模型, transition event) 的 Transition Fragility Index。

    TFI = mean(errors_transition) / mean(errors_stable)
    TFI >> 1 表示模型在 transition 处脆弱。

    参数:
        errors_transition: transition window 内每步的预测误差 (MAE)
        errors_stable: stable window 内每步的预测误差 (MAE)

    返回:
        TFI 值 (float)
    """
    mean_err_transition = np.mean(errors_transition)
    mean_err_stable = np.mean(errors_stable)

    if mean_err_stable < 1e-10:
        return float("inf")

    tfi = mean_err_transition / mean_err_stable
    return float(tfi)


def compute_excess_transition_error(
    errors_transition: np.ndarray,
    errors_stable: np.ndarray,
) -> float:
    """
    计算 transition excess error: transition MAE - stable MAE。

    这是一个绝对量诊断, 避免 TFI 的分母效应成为唯一依据。
    """
    mean_err_transition = np.mean(errors_transition)
    mean_err_stable = np.mean(errors_stable)
    return float(mean_err_transition - mean_err_stable)


def compute_deployment_utility(
    stable_loss: float,
    transition_loss: float,
    transition_share: float,
    transition_cost: float,
) -> float:
    """
    计算部署目标下的 utility / risk:

    U_{lambda, p}(f) = (1 - p) * L_stable(f) + lambda * p * L_transition(f)

    这里越小越好, 与论文中的 loss-based utility 一致。
    """
    if not 0.0 <= transition_share <= 1.0:
        raise ValueError("transition_share must be in [0, 1]")
    if transition_cost <= 0:
        raise ValueError("transition_cost must be positive")

    return float(
        (1.0 - transition_share) * stable_loss
        + transition_cost * transition_share * transition_loss
    )


def compute_selection_regret(
    stable_losses: dict[str, float],
    transition_losses: dict[str, float],
    selected_model: str,
    transition_share: float,
    transition_cost: float,
) -> dict:
    """
    对给定 operating point 计算某个 selector 的 regret。
    """
    utilities = {
        model_name: compute_deployment_utility(
            stable_loss=stable_losses[model_name],
            transition_loss=transition_losses[model_name],
            transition_share=transition_share,
            transition_cost=transition_cost,
        )
        for model_name in stable_losses
    }

    oracle_model = min(utilities, key=utilities.get)
    selected_utility = utilities[selected_model]
    oracle_utility = utilities[oracle_model]

    return {
        "selected_model": selected_model,
        "selected_utility": float(selected_utility),
        "oracle_model": oracle_model,
        "oracle_utility": float(oracle_utility),
        "regret": float(selected_utility - oracle_utility),
        "utilities": utilities,
    }


def evaluate_metric_selector(
    per_model_metrics: dict[str, dict[str, float]],
    selector_metric: str,
    transition_share: float,
    transition_cost: float,
) -> dict:
    """
    给定每个模型的 stable/transition/selector-metric, 评估该 selector 的 regret。
    """
    selected_model = min(
        per_model_metrics,
        key=lambda model_name: per_model_metrics[model_name][selector_metric],
    )
    stable_losses = {
        model_name: values["stable_mae"]
        for model_name, values in per_model_metrics.items()
    }
    transition_losses = {
        model_name: values["transition_mae"]
        for model_name, values in per_model_metrics.items()
    }

    result = compute_selection_regret(
        stable_losses=stable_losses,
        transition_losses=transition_losses,
        selected_model=selected_model,
        transition_share=transition_share,
        transition_cost=transition_cost,
    )
    result["selector_metric"] = selector_metric
    return result


def sweep_metric_selectors(
    per_model_metrics: dict[str, dict[str, float]],
    selector_metrics: list[str],
    transition_shares: list[float],
    transition_costs: list[float],
) -> dict:
    """
    对一组 operating points 扫描 selector regret。
    """
    sweep = {}
    for transition_share in transition_shares:
        p_key = f"{transition_share:.4f}"
        sweep[p_key] = {}
        for transition_cost in transition_costs:
            lam_key = f"{transition_cost:.4f}"
            per_selector = {}
            for selector_metric in selector_metrics:
                per_selector[selector_metric] = evaluate_metric_selector(
                    per_model_metrics=per_model_metrics,
                    selector_metric=selector_metric,
                    transition_share=transition_share,
                    transition_cost=transition_cost,
                )
            sweep[p_key][lam_key] = per_selector
    return sweep


def compute_al(
    errors_after_transition: np.ndarray,
    baseline_mae: float,
    threshold: float = 1.5,
    rolling_window: int = 10,
) -> int:
    """
    计算单个 (模型, transition event) 的 Adaptation Lag。

    AL = 新 regime 开始后, 首次 rolling MAE <= threshold * baseline_mae 的步数。
    如果始终未恢复, AL = 序列剩余长度 (右截断)。

    参数:
        errors_after_transition: transition 结束后新 regime 内每步的预测误差
        baseline_mae: 新 regime 的 stable 区间平均 MAE (基线)
        threshold: 恢复阈值倍数, 默认 1.5, sensitivity sweep {1.2, 1.5, 2.0}
        rolling_window: 计算 rolling MAE 的窗口大小

    返回:
        AL 值 (步数, int)
    """
    n = len(errors_after_transition)
    if n < rolling_window:
        return n

    recovery_threshold = threshold * baseline_mae

    for i in range(rolling_window, n + 1):
        rolling_mae = np.mean(errors_after_transition[i - rolling_window:i])
        if rolling_mae <= recovery_threshold:
            return i - rolling_window

    # 始终未恢复
    return n


def compute_peak_shock(
    errors_after_transition: np.ndarray,
    baseline_mae: float,
    rolling_window: int = 5,
) -> float:
    """
    Peak Shock: post-shift rolling error 相对 stable baseline 的最大增量。
    """
    errors_after_transition = np.asarray(errors_after_transition, dtype=float)
    if errors_after_transition.size == 0:
        return 0.0

    if rolling_window <= 1 or errors_after_transition.size < rolling_window:
        rolling_means = errors_after_transition
    else:
        kernel = np.ones(rolling_window, dtype=float) / rolling_window
        rolling_means = np.convolve(errors_after_transition, kernel, mode="valid")

    excess = rolling_means - baseline_mae
    return float(np.max(excess))


def compute_recovery_area(
    errors_after_transition: np.ndarray,
    baseline_mae: float,
) -> float:
    """
    Recovery Area: post-shift excess error 的面积。
    """
    errors_after_transition = np.asarray(errors_after_transition, dtype=float)
    if errors_after_transition.size == 0:
        return 0.0

    excess = np.maximum(errors_after_transition - baseline_mae, 0.0)
    return float(np.sum(excess))


def compute_ranking_disagreement(
    global_mae_per_model: dict[str, float],
    tfi_per_model: dict[str, float],
) -> dict:
    """
    计算全局 MAE 排名与 TFI 排名之间的 Ranking Disagreement。

    参数:
        global_mae_per_model: {model_name: global_mae}
        tfi_per_model: {model_name: tfi}

    返回:
        dict 包含:
          - kendall_tau: Kendall tau 系数
          - p_value: 双尾 p 值
          - mae_ranking: MAE 排名 dict
          - tfi_ranking: TFI 排名 dict
          - inversions: 排名反转的模型对列表
    """
    models = sorted(global_mae_per_model.keys())
    mae_values = [global_mae_per_model[m] for m in models]
    tfi_values = [tfi_per_model[m] for m in models]

    # 计算排名 (升序, rank 1 = 最好)
    mae_order = np.argsort(np.argsort(mae_values))
    tfi_order = np.argsort(np.argsort(tfi_values))

    mae_ranking = {m: int(r + 1) for m, r in zip(models, mae_order)}
    tfi_ranking = {m: int(r + 1) for m, r in zip(models, tfi_order)}

    # Kendall tau
    tau_stat, p_value = kendalltau(mae_order, tfi_order)

    # 找出排名反转的模型对
    inversions = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            mae_better_i = mae_values[i] < mae_values[j]
            tfi_better_i = tfi_values[i] < tfi_values[j]
            if mae_better_i != tfi_better_i:
                inversions.append((models[i], models[j]))

    return {
        "kendall_tau": float(tau_stat),
        "p_value": float(p_value),
        "mae_ranking": mae_ranking,
        "tfi_ranking": tfi_ranking,
        "inversions": inversions,
        "rank_inversion_rate": len(inversions) / max(1, len(models) * (len(models) - 1) // 2),
    }


def compute_deployment_regret(
    transition_errors: dict[str, list[float]],
    mae_best_model: str,
    tfi_best_model: str,
    winsorize_percentile: float = 0.95,
) -> dict:
    """
    计算 Deployment Regret (MRDR + MADR)。

    在 test transitions 上, 比较按 MAE 选的模型 vs 按 TFI 选的模型的 transition 误差。

    参数:
        transition_errors: {model_name: [每个 transition 的平均误差]}
        mae_best_model: val 上按 global MAE 选出的最优模型名
        tfi_best_model: val 上按 TFI 选出的最优模型名
        winsorize_percentile: winsorize 截断分位数

    返回:
        dict 包含 MRDR (%), MADR (绝对值), 以及每个 transition 的 regret
    """
    mae_best_errors = np.array(transition_errors[mae_best_model])
    tfi_best_errors = np.array(transition_errors[tfi_best_model])

    # 绝对 regret
    absolute_regrets = mae_best_errors - tfi_best_errors

    # 相对 regret (TFI-best 误差为分母)
    # 避免分母过小导致爆炸
    safe_denominator = np.maximum(tfi_best_errors, 1e-8)
    relative_regrets = absolute_regrets / safe_denominator

    # winsorize
    upper_bound = np.percentile(relative_regrets, winsorize_percentile * 100)
    winsorized_regrets = np.clip(relative_regrets, None, upper_bound)

    mrdr = float(np.mean(winsorized_regrets) * 100)
    madr = float(np.mean(absolute_regrets))

    return {
        "mrdr_percent": mrdr,
        "madr": madr,
        "per_transition_absolute_regret": absolute_regrets.tolist(),
        "per_transition_relative_regret": relative_regrets.tolist(),
        "mae_best_model": mae_best_model,
        "tfi_best_model": tfi_best_model,
        "n_transitions": len(absolute_regrets),
    }
