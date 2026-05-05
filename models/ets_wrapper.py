"""
ETS (Exponential Smoothing) 模型封装。

在 context 窗口内拟合 Holt-Winters, 然后预测 horizon 步。
"""

import warnings

import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from models.base import BaseForecaster


class ETSForecaster(BaseForecaster):
    """
    Holt-Winters Exponential Smoothing 封装。

    参数:
        trend: 趋势类型 ("add" / "mul" / None)
        seasonal: 季节性类型 ("add" / "mul" / None)
        seasonal_periods: 季节周期 (如 5 = 一周交易日)
    """

    def __init__(
        self,
        trend: str = "add",
        seasonal: str = None,
        seasonal_periods: int = None,
    ):
        super().__init__(name="ETS", device="cpu")
        self.trend = trend
        self.seasonal = seasonal
        self.seasonal_periods = seasonal_periods

    def predict(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """
        在 context 上拟合 ETS 并预测。
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = ExponentialSmoothing(
                    context,
                    trend=self.trend,
                    seasonal=self.seasonal,
                    seasonal_periods=self.seasonal_periods,
                ).fit(optimized=True)
                forecasts = model.forecast(horizon)
            except Exception:
                # 如果拟合失败 (如序列太短/不适合趋势), 降级为简单均值
                forecasts = np.full(horizon, np.mean(context[-20:]))

        return np.asarray(forecasts, dtype=np.float64)
