"""
Amazon Chronos 模型封装。

Chronos 基于 T5 架构, 通过量化将时序转为 token 序列。
支持概率预测 (多次采样得到预测分布)。

使用 Chronos-T5-base (200M) 或 Chronos-Bolt-base (更快)。
"""

import numpy as np
import torch

from models.base import BaseForecaster


class ChronosForecaster(BaseForecaster):
    """
    Chronos 预测模型封装。

    参数:
        model_id: HuggingFace 模型 ID
        device: 推理设备 ("cpu" / "mps")
        num_samples: 采样次数 (用于计算中位数和分位数)
    """

    def __init__(
        self,
        model_id: str = "amazon/chronos-t5-base",
        device: str = "cpu",
        num_samples: int = 20,
    ):
        name = model_id.split("/")[-1]
        super().__init__(name=name, device=device)
        self.model_id = model_id
        self.num_samples = num_samples
        self.pipeline = None

    def _load_model(self):
        """
        懒加载模型 (首次 predict 时才加载, 节省内存)。
        """
        if self.pipeline is not None:
            return

        from chronos import ChronosPipeline

        # Chronos 内部处理 device mapping
        self.pipeline = ChronosPipeline.from_pretrained(
            self.model_id,
            device_map=self.device,
            dtype=torch.float32,
        )

    def predict(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """
        给定 context, 预测 horizon 步 (返回中位数预测)。
        """
        self._load_model()

        context_tensor = torch.tensor(context, dtype=torch.float32)

        with torch.no_grad():
            # forecast shape: [1, num_samples, horizon]
            forecast = self.pipeline.predict(
                context_tensor,
                horizon,
                num_samples=self.num_samples,
            )

        # 取中位数作为点预测
        median_forecast = np.median(forecast[0].cpu().numpy(), axis=0)
        return median_forecast

    def predict_with_interval(
        self,
        context: np.ndarray,
        horizon: int,
        quantiles: tuple[float, float] = (0.1, 0.9),
    ) -> dict:
        """
        带预测区间的推理 (Chronos 原生支持概率预测)。
        """
        self._load_model()

        context_tensor = torch.tensor(context, dtype=torch.float32)

        with torch.no_grad():
            forecast = self.pipeline.predict(
                context_tensor,
                horizon,
                num_samples=self.num_samples,
            )

        samples = forecast[0].cpu().numpy()
        median = np.median(samples, axis=0)
        lower = np.quantile(samples, quantiles[0], axis=0)
        upper = np.quantile(samples, quantiles[1], axis=0)

        return {
            "median": median,
            "lower": lower,
            "upper": upper,
        }

    def release(self):
        """
        释放模型显存 (跑完一个模型后调用, 为下一个模型腾空间)。
        """
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
