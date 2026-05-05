"""
Cross-Regime Test Splits 生成模块。

三种评估场景:
  CR-Same: train 和 test 在同一 regime (baseline)
  CR-Cross: train context 在 Regime_A, test 在 Regime_B (泛化)
  CR-Transition: test 在变点附近的 transition window (脆弱性)
"""

from dataclasses import dataclass

import numpy as np

from cre.regime_detection import RegimeResult


@dataclass
class EvalWindow:
    """
    单个评估窗口。

    参数:
        context_start: context 窗口起始索引
        context_end: context 窗口结束索引 (不含)
        target_start: 预测目标起始索引
        target_end: 预测目标结束索引 (不含)
        split_type: "cr_same" / "cr_cross" / "cr_transition"
        regime_info: 额外的 regime 信息 (如 source/target regime id)
        transition_idx: 对应的 transition event 索引 (仅 cr_transition 有值)
    """
    context_start: int
    context_end: int
    target_start: int
    target_end: int
    split_type: str
    regime_info: dict
    transition_idx: int = -1


def generate_cr_same_windows(
    regime_result: RegimeResult,
    series_length: int,
    context_length: int = 512,
    horizon: int = 5,
    stride: int = 1,
) -> list[EvalWindow]:
    """
    生成 CR-Same 评估窗口: context 和 target 在同一 regime 内。

    参数:
        regime_result: regime 检测结果
        series_length: 序列总长度
        context_length: 模型 context 长度
        horizon: 预测步数
        stride: 滑动步长

    返回:
        EvalWindow 列表
    """
    windows = []
    labels = regime_result.labels
    stable_mask = regime_result.stable_mask

    # 在每个 regime 的 stable 区间内生成窗口
    for regime_id in range(regime_result.n_regimes):
        regime_indices = np.where((labels == regime_id) & stable_mask)[0]
        if len(regime_indices) < context_length + horizon:
            continue

        # 取 regime 的后 30% 作为 test 区间
        test_start_pos = int(len(regime_indices) * 0.7)
        test_indices = regime_indices[test_start_pos:]

        for i in range(0, len(test_indices) - horizon, stride):
            target_start = int(test_indices[i])
            target_end = target_start + horizon

            # context 从 target 前面取
            context_end = target_start
            context_start = context_end - context_length

            if context_start < 0:
                continue

            windows.append(EvalWindow(
                context_start=context_start,
                context_end=context_end,
                target_start=target_start,
                target_end=target_end,
                split_type="cr_same",
                regime_info={"regime_id": regime_id},
            ))

    return windows


def generate_cr_cross_windows(
    regime_result: RegimeResult,
    series_length: int,
    context_length: int = 512,
    horizon: int = 5,
    stride: int = 1,
) -> list[EvalWindow]:
    """
    生成 CR-Cross 评估窗口: context 来自 Regime_A, target 在 Regime_B。
    只考虑时间上相邻的 regime 对 (A -> B, A 在 B 前面)。

    参数/返回: 同 generate_cr_same_windows
    """
    windows = []
    labels = regime_result.labels
    stable_mask = regime_result.stable_mask
    changepoints = regime_result.changepoints

    for cp_idx, cp in enumerate(changepoints):
        source_regime = cp_idx
        target_regime = cp_idx + 1

        # target: 新 regime 的 stable 区间前部
        target_indices = np.where(
            (labels == target_regime) & stable_mask
        )[0]
        if len(target_indices) < horizon:
            continue

        # 取新 regime stable 区间的前 30% 作为 test
        test_end_pos = min(int(len(target_indices) * 0.3), 50)
        test_indices = target_indices[:test_end_pos]

        for i in range(0, len(test_indices) - horizon, stride):
            target_start = int(test_indices[i])
            target_end = target_start + horizon

            # context 从旧 regime 取 (变点之前)
            context_end = cp
            context_start = context_end - context_length

            if context_start < 0:
                continue

            windows.append(EvalWindow(
                context_start=context_start,
                context_end=context_end,
                target_start=target_start,
                target_end=target_end,
                split_type="cr_cross",
                regime_info={
                    "source_regime": source_regime,
                    "target_regime": target_regime,
                },
            ))

    return windows


def generate_cr_transition_windows(
    regime_result: RegimeResult,
    series_length: int,
    context_length: int = 512,
    horizon: int = 5,
    stride: int = 1,
) -> list[EvalWindow]:
    """
    生成 CR-Transition 评估窗口: target 在变点附近的 transition window 内。

    参数/返回: 同 generate_cr_same_windows
    """
    windows = []

    for t_idx, (tw_start, tw_end) in enumerate(regime_result.transition_windows):
        # 在 transition window 内生成 target 位置
        for target_start in range(tw_start, tw_end - horizon, stride):
            target_end = target_start + horizon

            # context 从 transition window 前面取
            context_end = target_start
            context_start = context_end - context_length

            if context_start < 0:
                continue

            windows.append(EvalWindow(
                context_start=context_start,
                context_end=context_end,
                target_start=target_start,
                target_end=target_end,
                split_type="cr_transition",
                regime_info={"transition_idx": t_idx},
                transition_idx=t_idx,
            ))

    return windows


def generate_all_windows(
    regime_result: RegimeResult,
    series_length: int,
    context_length: int = 512,
    horizon: int = 5,
    stride: int = 1,
) -> dict[str, list[EvalWindow]]:
    """
    一次性生成所有三种 split 的评估窗口。

    返回:
        dict, key 为 split_type, value 为 EvalWindow 列表
    """
    cr_same = generate_cr_same_windows(
        regime_result, series_length, context_length, horizon, stride
    )
    cr_cross = generate_cr_cross_windows(
        regime_result, series_length, context_length, horizon, stride
    )
    cr_transition = generate_cr_transition_windows(
        regime_result, series_length, context_length, horizon, stride
    )

    return {
        "cr_same": cr_same,
        "cr_cross": cr_cross,
        "cr_transition": cr_transition,
    }
