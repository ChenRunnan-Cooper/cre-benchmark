"""
辅助指标: RAS (Regime-Awareness Score)。

已从主 pipeline 降级为辅助分析, 仅对原生支持自适应区间的模型报告。
不纳入主排名和主 taxonomy。
"""

import numpy as np


def compute_ras(
    interval_widths_transition: np.ndarray,
    interval_widths_stable: np.ndarray,
) -> float:
    """
    计算 Regime-Awareness Score。

    RAS = mean(interval_width_transition) / mean(interval_width_stable)
    RAS >> 1 表示模型在 transition 处自动扩大预测区间 (有 "自我感知")。
    RAS ~ 1 表示模型不知道自己不可靠。

    参数:
        interval_widths_transition: transition 窗口内的预测区间宽度
        interval_widths_stable: stable 区间内的预测区间宽度

    返回:
        RAS 值
    """
    mean_width_transition = np.mean(interval_widths_transition)
    mean_width_stable = np.mean(interval_widths_stable)

    if mean_width_stable < 1e-10:
        return float("inf")

    return float(mean_width_transition / mean_width_stable)
