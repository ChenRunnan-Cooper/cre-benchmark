"""
Salesforce Moirai 模型封装。

Moirai 使用 uni2ts 包 + gluonts 的 PyTorchPredictor 接口。
支持 moirai-1.0-R-small (14M) 和 moirai-1.0-R-base (91M)。
"""

import numpy as np
import pandas as pd

from models.base import BaseForecaster


class MoiraiForecaster(BaseForecaster):
    """
    Moirai 封装。

    参数:
        model_id: HuggingFace 模型 ID (如 "Salesforce/moirai-1.0-R-small")
        device: 推理设备 ("cpu" / "cuda")
        context_length: 模型 context 长度
        num_samples: 采样数 (取均值作为点预测)
    """

    def __init__(
        self,
        model_id: str = "Salesforce/moirai-1.0-R-small",
        device: str = "cpu",
        context_length: int = 128,
        num_samples: int = 20,
    ):
        name = model_id.split("/")[-1]
        super().__init__(name=name, device=device)
        self.model_id = model_id
        self.context_length = context_length
        self.num_samples = num_samples
        self._predictor = None
        self._current_horizon = None

    def _load_predictor(self, horizon: int):
        """
        懒加载 Moirai predictor。horizon 变化时重新创建。
        """
        if self._predictor is not None and self._current_horizon == horizon:
            return

        from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

        module = MoiraiModule.from_pretrained(self.model_id)

        forecast_model = MoiraiForecast(
            module=module,
            prediction_length=horizon,
            context_length=self.context_length,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
            num_samples=self.num_samples,
        )

        self._predictor = forecast_model.create_predictor(
            batch_size=1, device=self.device,
        )
        self._current_horizon = horizon

    def predict(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """
        给定 context, 预测 horizon 步。

        参数:
            context: 一维数组, 长度 = context_length
            horizon: 预测步数

        返回:
            predictions: 一维数组, 长度 = horizon
        """
        self._load_predictor(horizon)

        from gluonts.dataset.common import ListDataset

        ctx = context.astype(np.float32)

        dataset = ListDataset(
            [{"target": ctx, "start": pd.Period("2020-01-01", freq="D")}],
            freq="D",
        )

        forecasts = list(self._predictor.predict(dataset))
        forecast = forecasts[0]

        return np.asarray(forecast.mean[:horizon], dtype=np.float64)

    def release(self):
        """释放模型资源。"""
        if self._predictor is not None:
            del self._predictor
            self._predictor = None
            self._current_horizon = None
