"""
Regime 检测模块。

主方法 (v11 决策同步):
  - 金融领域: VIX > 25 + min_regime=30 作为主 regime 检测方案
    (PELT 在日频收益率上过于敏感，即使极大 penalty 仍产生 30+ 变点)
  - 能源领域: 已知事件日期 anchor 作为主方案
  - PELT 降级为 sensitivity 验证

鲁棒性验证: PELT (ruptures) / BOCPD (可选)

关键决策:
  - 金融领域以 S&P 500 指数的 regime 为准 (市场级)
  - 能源领域以德国电力价格的 regime 为准 (基准国)
  - 个股/其他国家仅做 sensitivity
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import ruptures as rpt


@dataclass
class RegimeResult:
    """
    Regime 检测结果。

    参数:
        changepoints: 变点位置索引列表 (不含序列末尾)
        labels: 每个时间步的 regime 标签 (从 0 开始)
        n_regimes: regime 总数
        transition_windows: 每个变点对应的 transition 窗口 [(start, end), ...]
        stable_mask: 布尔数组, True 表示该步属于 stable 区间
        transition_mask: 布尔数组, True 表示该步属于 transition 窗口
    """
    changepoints: list[int] = field(default_factory=list)
    labels: Optional[np.ndarray] = None
    n_regimes: int = 0
    transition_windows: list[tuple[int, int]] = field(default_factory=list)
    stable_mask: Optional[np.ndarray] = None
    transition_mask: Optional[np.ndarray] = None


def detect_regimes_pelt(
    series: np.ndarray,
    cost: str = "rbf",
    penalty_value: Optional[float] = None,
    min_size: int = 30,
) -> list[int]:
    """
    使用 PELT 算法检测变点。

    参数:
        series: 一维时序数组 (如对数收益率)
        cost: ruptures cost function, 默认 "rbf"
        penalty_value: 惩罚项; None 时使用 BIC 自动选择
        min_size: 两个变点之间的最小间隔

    返回:
        变点位置列表 (不含序列末尾)
    """
    n = len(series)
    signal = series.reshape(-1, 1)

    algo = rpt.Pelt(model=cost, min_size=min_size).fit(signal)

    if penalty_value is None:
        # BIC 惩罚: log(n) * n_features * variance
        penalty_value = np.log(n) * np.var(series)

    raw_changepoints = algo.predict(pen=penalty_value)

    # ruptures 返回的最后一个元素是序列长度, 去掉
    changepoints = [cp for cp in raw_changepoints if cp < n]
    return changepoints


def build_regime_result(
    series_length: int,
    changepoints: list[int],
    window_half_width: int = 10,
) -> RegimeResult:
    """
    根据变点列表构建完整的 regime 标注。

    参数:
        series_length: 序列总长度
        changepoints: 变点位置列表
        window_half_width: transition 窗口半宽, 默认 10 步

    返回:
        RegimeResult 包含 labels, masks, windows
    """
    # 生成 regime 标签
    labels = np.zeros(series_length, dtype=int)
    sorted_cps = sorted(changepoints)
    for i, cp in enumerate(sorted_cps):
        labels[cp:] = i + 1
    n_regimes = len(sorted_cps) + 1

    # 生成 transition windows 和 masks
    transition_mask = np.zeros(series_length, dtype=bool)
    transition_windows = []

    for cp in sorted_cps:
        start = max(0, cp - window_half_width)
        end = min(series_length, cp + window_half_width)
        transition_mask[start:end] = True
        transition_windows.append((start, end))

    stable_mask = ~transition_mask

    return RegimeResult(
        changepoints=sorted_cps,
        labels=labels,
        n_regimes=n_regimes,
        transition_windows=transition_windows,
        stable_mask=stable_mask,
        transition_mask=transition_mask,
    )


def build_regime_result_from_mask(
    high_regime_mask: np.ndarray,
    series_length: int,
    window_half_width: int = 10,
    min_regime_length: int = 30,
) -> RegimeResult:
    """
    根据布尔 mask 构建 RegimeResult。
    mask 中 True->False 和 False->True 的边界视为变点。

    参数:
        high_regime_mask: 布尔数组, True 表示 high-regime 时段
        series_length: 序列总长度
        window_half_width: transition 窗口半宽
        min_regime_length: 合并短于此长度的 regime

    返回:
        RegimeResult
    """
    mask = np.asarray(high_regime_mask, dtype=bool)
    diff = np.diff(mask.astype(int))
    raw_changepoints = list(np.where(diff != 0)[0] + 1)

    merged_cps = merge_short_regimes(raw_changepoints, min_regime_length)

    return build_regime_result(
        series_length=series_length,
        changepoints=merged_cps,
        window_half_width=window_half_width,
    )


def merge_short_regimes(
    transitions: list[int],
    min_regime_length: int = 30,
) -> list[int]:
    """
    合并持续时间过短的 regime。
    如果两个相邻变点之间的 regime 短于 min_regime_length, 则删除这对变点。

    参数:
        transitions: 变点位置列表
        min_regime_length: regime 最短持续步数

    返回:
        合并后的变点列表
    """
    if len(transitions) == 0:
        return []

    merged = list(transitions)
    changed = True
    while changed:
        changed = False
        new_merged = []
        i = 0
        while i < len(merged):
            if i + 1 < len(merged) and (merged[i + 1] - merged[i]) < min_regime_length:
                i += 2
                changed = True
                continue
            new_merged.append(merged[i])
            i += 1
        merged = new_merged
    return merged


def detect_regimes_vix_anchor(
    vix_series: np.ndarray,
    threshold: float = 25.0,
    min_regime_length: int = 30,
) -> list[int]:
    """
    使用 VIX 阈值作为外生 regime anchor。
    自动合并持续时间过短的 regime。

    参数:
        vix_series: VIX 日频数据
        threshold: 高波动率阈值
        min_regime_length: regime 最短持续交易日数

    返回:
        变点位置列表 (合并后)
    """
    is_high_vol = (vix_series > threshold).astype(int)
    raw_transitions = np.where(np.diff(is_high_vol) != 0)[0] + 1
    merged = merge_short_regimes(raw_transitions.tolist(), min_regime_length)
    return merged


def detect_regimes_event_anchor(
    dates: pd.DatetimeIndex,
    event_dates: list[str],
    offset_days: int = 0,
) -> list[int]:
    """
    使用已知事件日期作为外生 regime anchor。

    参数:
        dates: 时序的日期索引
        event_dates: 事件日期字符串列表 (如 ["2022-02-24", "2022-09-26"])
        offset_days: 事件日期偏移天数

    返回:
        变点位置列表 (事件日期在序列中的索引位置)
    """
    changepoints = []
    for event_str in event_dates:
        event_date = pd.Timestamp(event_str) + pd.Timedelta(days=offset_days)
        # 找到距离事件日期最近的数据点
        idx = dates.searchsorted(event_date)
        if 0 < idx < len(dates):
            changepoints.append(int(idx))
    return sorted(set(changepoints))


def detect_regimes_bocpd(
    series: np.ndarray,
    hazard_lambda: int = 200,
    threshold: float = 0.5,
    min_distance: int = 30,
) -> list[int]:
    """
    Bayesian Online Changepoint Detection (Adams & MacKay, 2007)。
    纯 numpy 实现, 不依赖外部 BOCPD 包 (避免 scipy 版本兼容问题)。

    算法: 维护 run length 后验分布, 在每个时间步计算新观测在
    当前 run length 下的预测概率 vs 变点发生的概率。
    使用高斯共轭先验 (Normal-Inverse-Gamma)。

    参数:
        series: 一维时序数组
        hazard_lambda: 常数 hazard rate = 1/lambda, 控制变点先验频率
        threshold: 变点后验概率阈值
        min_distance: 相邻变点最小间隔

    返回:
        变点位置列表
    """
    n = len(series)
    # Normal-Inverse-Gamma 超先验参数
    mu0 = 0.0
    kappa0 = 1.0
    alpha0 = 1.0
    beta0 = 1.0

    # R[t, r] = P(run length = r at time t)
    # 只需要保留当前和前一步
    max_rl = n + 1
    R = np.zeros(max_rl)
    R[0] = 1.0

    # 充分统计量 (按 run length 索引)
    mu_params = np.full(max_rl, mu0)
    kappa_params = np.full(max_rl, kappa0)
    alpha_params = np.full(max_rl, alpha0)
    beta_params = np.full(max_rl, beta0)

    changepoint_prob = np.zeros(n)

    for t in range(n):
        x = series[t]

        # Student-t 预测概率: p(x | run length = r)
        # df = 2 * alpha, loc = mu, scale = sqrt(beta * (kappa + 1) / (alpha * kappa))
        df = 2.0 * alpha_params[: t + 1]
        loc = mu_params[: t + 1]
        scale2 = (
            beta_params[: t + 1]
            * (kappa_params[: t + 1] + 1.0)
            / (alpha_params[: t + 1] * kappa_params[: t + 1])
        )
        scale = np.sqrt(np.maximum(scale2, 1e-10))

        # Student-t log pdf
        z = (x - loc) / scale
        from scipy.special import gammaln

        log_pred = (
            gammaln((df + 1.0) / 2.0)
            - gammaln(df / 2.0)
            - 0.5 * np.log(df * np.pi)
            - np.log(scale)
            - ((df + 1.0) / 2.0) * np.log(1.0 + z**2 / df)
        )
        pred_probs = np.exp(log_pred - np.max(log_pred))

        # Growth probabilities
        hazard = 1.0 / hazard_lambda
        R_new = np.zeros(max_rl)
        R_new[1 : t + 2] = R[: t + 1] * pred_probs * (1.0 - hazard)
        R_new[0] = np.sum(R[: t + 1] * pred_probs * hazard)

        # 归一化
        total = R_new.sum()
        if total > 0:
            R_new /= total
        R = R_new

        # 变点概率 = P(run length = 0)
        changepoint_prob[t] = R[0]

        # 更新充分统计量 (NIG 后验)
        new_mu = (kappa_params * mu_params + x) / (kappa_params + 1.0)
        new_kappa = kappa_params + 1.0
        new_alpha = alpha_params + 0.5
        new_beta = beta_params + (
            kappa_params * (x - mu_params) ** 2 / (2.0 * (kappa_params + 1.0))
        )

        mu_params[1 : t + 2] = new_mu[: t + 1]
        kappa_params[1 : t + 2] = new_kappa[: t + 1]
        alpha_params[1 : t + 2] = new_alpha[: t + 1]
        beta_params[1 : t + 2] = new_beta[: t + 1]

        # run length = 0 对应先验
        mu_params[0] = mu0
        kappa_params[0] = kappa0
        alpha_params[0] = alpha0
        beta_params[0] = beta0

    # 从 changepoint_prob 中提取变点
    changepoints = []
    for i in range(1, n - 1):
        if (
            changepoint_prob[i] > threshold
            and changepoint_prob[i] >= changepoint_prob[i - 1]
            and changepoint_prob[i] >= changepoint_prob[i + 1]
        ):
            if not changepoints or (i - changepoints[-1]) >= min_distance:
                changepoints.append(i)

    return changepoints
