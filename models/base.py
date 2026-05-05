"""
模型统一推理接口。

所有被评估模型 (foundation / 判别式 / 传统统计) 必须实现此接口。
"""

from abc import ABC, abstractmethod

import numpy as np


class BaseForecaster(ABC):
    """
    所有预测模型的基类。

    子类必须实现 predict 方法。
    可选实现 predict_with_interval 以支持 RAS 辅助分析。
    """

    def __init__(self, name: str, device: str = "cpu"):
        """
        参数:
            name: 模型名称 (用于结果标识)
            device: 推理设备 ("cpu" / "mps" / "cuda")
        """
        self.name = name
        self.device = device

    @abstractmethod
    def predict(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """
        给定历史 context, 预测未来 horizon 步。

        参数:
            context: 一维数组, 长度 = context_length
            horizon: 预测步数

        返回:
            predictions: 一维数组, 长度 = horizon (点预测, 中位数)
        """
        raise NotImplementedError

    def predict_with_interval(
        self,
        context: np.ndarray,
        horizon: int,
        quantiles: tuple[float, float] = (0.1, 0.9),
    ) -> dict:
        """
        带预测区间的推理 (可选, 用于 RAS 辅助分析)。

        参数:
            context: 一维数组
            horizon: 预测步数
            quantiles: 下/上分位数

        返回:
            dict 包含 "median", "lower", "upper" 三个 np.ndarray
        """
        median = self.predict(context, horizon)
        return {
            "median": median,
            "lower": median,
            "upper": median,
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', device='{self.device}')"
