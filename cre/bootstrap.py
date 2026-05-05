"""
Transition-event level bootstrap 模块。

主终点 (MRDR / Kendall-tau) 的统计单元是 transition event,
因此在 event level 做 resampling, 不是 time-step level block bootstrap。
"""

from typing import Callable

import numpy as np


def transition_event_bootstrap(
    data: list,
    statistic_fn: Callable[[list], float],
    n_iterations: int = 1000,
    ci_level: float = 0.95,
    random_seed: int = 42,
) -> dict:
    """
    对 transition event 级别的数据做 bootstrap, 计算置信区间。

    参数:
        data: transition event 级别的数据列表 (如每个 transition 的 regret)
        statistic_fn: 统计量计算函数, 接收 list 返回 float
        n_iterations: bootstrap 重复次数
        ci_level: 置信水平
        random_seed: 随机种子

    返回:
        dict 包含 point_estimate, ci_lower, ci_upper, bootstrap_distribution
    """
    rng = np.random.RandomState(random_seed)
    n = len(data)

    point_estimate = statistic_fn(data)

    bootstrap_stats = np.zeros(n_iterations)
    for b in range(n_iterations):
        # 对 transition events 做有放回抽样
        resampled_indices = rng.randint(0, n, size=n)
        resampled_data = [data[i] for i in resampled_indices]
        bootstrap_stats[b] = statistic_fn(resampled_data)

    alpha = 1.0 - ci_level
    ci_lower = float(np.percentile(bootstrap_stats, alpha / 2 * 100))
    ci_upper = float(np.percentile(bootstrap_stats, (1 - alpha / 2) * 100))

    return {
        "point_estimate": float(point_estimate),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ci_level": ci_level,
        "n_iterations": n_iterations,
        "bootstrap_distribution": bootstrap_stats.tolist(),
    }
