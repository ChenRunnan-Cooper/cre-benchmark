"""
ARIMA 模型封装。

在 context 窗口内拟合 auto_arima, 然后预测 horizon 步。
每次调用 predict 都重新拟合 (滑动窗口方式)。
"""

import warnings

import numpy as np
from pmdarima import auto_arima

from models.base import BaseForecaster


class ARIMAForecaster(BaseForecaster):
    """
    Auto-ARIMA 封装。

    参数:
        max_p: AR 阶数上限
        max_q: MA 阶数上限
        seasonal: 是否考虑季节性
    """

    def __init__(
        self,
        max_p: int = 5,
        max_q: int = 5,
        seasonal: bool = False,
    ):
        super().__init__(name="ARIMA", device="cpu")
        self.max_p = max_p
        self.max_q = max_q
        self.seasonal = seasonal

    def predict(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """
        在 context 上拟合 ARIMA 并预测。
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = auto_arima(
                context,
                max_p=self.max_p,
                max_q=self.max_q,
                seasonal=self.seasonal,
                suppress_warnings=True,
                error_action="ignore",
                stepwise=True,
            )
            forecasts = model.predict(n_periods=horizon)

        return np.asarray(forecasts, dtype=np.float64)
