"""
Google TimesFM 模型封装。

TimesFM 2.0 是 Google Research 的时序基础模型 (200M 参数)。
支持 PyTorch backend, 可在 CPU/MPS 上运行。
"""

import numpy as np

from models.base import BaseForecaster


class TimesFMForecaster(BaseForecaster):
    """
    TimesFM 封装。

    参数:
        model_id: HuggingFace 模型 ID
        device: 推理设备 ("cpu" / "mps" / "cuda")
        context_length: 模型 context 长度
    """

    def __init__(
        self,
        model_id: str = "google/timesfm-1.0-200m-pytorch",
        device: str = "cpu",
        context_length: int = 512,
    ):
        name = model_id.split("/")[-1]
        super().__init__(name=name, device=device)
        self.model_id = model_id
        self.context_length = context_length
        self.model = None

    def _load_model(self):
        """
        懒加载 TimesFM 模型。
        通过 local_dir 参数让 snapshot_download 复用已下载的本地缓存，
        避免重复从 HuggingFace 下载。
        """
        if self.model is not None:
            return

        import timesfm
        import os

        local_dir = os.path.expanduser(
            os.environ.get("TIMESFM_LOCAL_DIR", "/tmp/timesfm-1.0-cache")
        )
        ckpt_path = os.path.join(local_dir, "torch_model.ckpt")
        use_local = os.path.isfile(ckpt_path)

        self.model = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(
                per_core_batch_size=32,
                horizon_len=128,
                backend="gpu" if self.device != "cpu" else "cpu",
            ),
            checkpoint=timesfm.TimesFmCheckpoint(
                huggingface_repo_id=self.model_id,
                local_dir=local_dir if use_local else None,
            ),
        )

    def predict(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """
        给定 context, 预测 horizon 步。
        """
        self._load_model()

        # TimesFM 接受 list of arrays
        context_2d = context.reshape(1, -1).astype(np.float32)

        # 频率提示: 0 = unknown/daily
        frequency_input = [0]

        point_forecast, _ = self.model.forecast(
            context_2d,
            freq=frequency_input,
        )

        # 截取需要的 horizon 长度
        forecast = point_forecast[0, :horizon]
        return np.asarray(forecast, dtype=np.float64)

    def release(self):
        if self.model is not None:
            del self.model
            self.model = None
