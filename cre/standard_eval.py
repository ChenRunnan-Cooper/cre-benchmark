"""
标准评估模块 -- 计算"传统全局 MAE"。

这个模块实现的是 practitioner 通常使用的评估方式:
简单的时间序列 chronological holdout + rolling window 预测。
不涉及任何 regime 信息。

与 CRE protocol 的关系:
  - standard_eval 计算的 global MAE = "传统评估指标" (论文要批判的)
  - CRE metrics (TFI/AL) = "transition-aware 诊断指标" (论文提出的)
  - 论文的核心 claim: 这两种指标给出的模型排名不同
"""

import numpy as np


def compute_standard_global_mae(
    model,
    series: np.ndarray,
    context_length: int = 128,
    horizon: int = 5,
    test_ratio: float = 0.2,
    stride: int = 1,
) -> dict:
    """
    用标准 chronological holdout 计算全局 MAE。

    评估流程 (与 CRE 完全独立):
      1. 按时间切分: 前 (1-test_ratio) 为历史, 后 test_ratio 为 test
      2. 在 test 区间内做 rolling window 预测
      3. 报告平均 MAE

    参数:
        model: BaseForecaster 实例
        series: 完整时序数据 (一维)
        context_length: 模型 context 长度
        horizon: 预测步数
        test_ratio: test 区间占比
        stride: 滑动步长

    返回:
        dict 包含 global_mae, n_windows, per_window_errors
    """
    n = len(series)
    test_start = int(n * (1 - test_ratio))

    errors = []
    for t in range(test_start, n - horizon, stride):
        context_end = t
        context_start = context_end - context_length

        if context_start < 0:
            continue

        context = series[context_start:context_end]
        target = series[t:t + horizon]

        try:
            pred = model.predict(context, horizon)
            pred = pred[:len(target)]
            mae = float(np.mean(np.abs(pred - target[:len(pred)])))
            errors.append(mae)
        except Exception:
            continue

    global_mae = float(np.mean(errors)) if errors else float("nan")

    return {
        "global_mae": global_mae,
        "n_windows": len(errors),
        "test_start_index": test_start,
        "per_window_errors": errors,
    }
