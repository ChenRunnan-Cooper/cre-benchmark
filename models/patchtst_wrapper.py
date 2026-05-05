"""
PatchTST 模型封装。

PatchTST 是判别式时序模型 (非 foundation model)。
需要在特定领域数据上训练后才能推理。
训练策略: 每领域训练 1 个, freeze 后在所有 splits 上推理。
"""

import numpy as np
import torch
import torch.nn as nn

from models.base import BaseForecaster


class SimplePatchTST(nn.Module):
    """
    简化版 PatchTST 实现 (用于本项目的评估对比)。

    参数:
        context_length: 输入序列长度
        horizon: 预测长度
        patch_size: patch 大小
        d_model: 隐藏层维度
        n_heads: 注意力头数
        n_layers: Transformer 层数
        dropout: dropout 率
    """

    def __init__(
        self,
        context_length: int = 512,
        horizon: int = 5,
        patch_size: int = 16,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.context_length = context_length
        self.horizon = horizon
        self.patch_size = patch_size

        n_patches = context_length // patch_size

        # 把输入序列分成 patches 并投影到 d_model 维
        self.patch_embedding = nn.Linear(patch_size, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.head = nn.Linear(d_model * n_patches, horizon)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: [batch, context_length]
        返回:
            [batch, horizon]
        """
        batch_size = x.shape[0]
        # 截断到 patch_size 的整数倍
        effective_len = (self.context_length // self.patch_size) * self.patch_size
        x = x[:, -effective_len:]

        # 分 patch: [batch, n_patches, patch_size]
        patches = x.unfold(dimension=1, size=self.patch_size, step=self.patch_size)

        # 投影: [batch, n_patches, d_model]
        embedded = self.patch_embedding(patches) + self.pos_embedding

        # Transformer encoder
        encoded = self.encoder(self.dropout(embedded))

        # Flatten + 预测
        flat = encoded.reshape(batch_size, -1)
        output = self.head(flat)
        return output


class PatchTSTForecaster(BaseForecaster):
    """
    PatchTST 封装, 含训练和推理。

    参数:
        context_length: 输入序列长度
        horizon: 预测长度
        device: 推理设备
        epochs: 训练轮数
        lr: 学习率
    """

    def __init__(
        self,
        context_length: int = 512,
        horizon: int = 5,
        device: str = "cpu",
        epochs: int = 100,
        lr: float = 1e-3,
    ):
        super().__init__(name="PatchTST", device=device)
        self.context_length = context_length
        self.horizon = horizon
        self.epochs = epochs
        self.lr = lr
        self.model = None
        self._trained = False
        self._norm_mean = 0.0
        self._norm_std = 1.0

    def train_model(self, series: np.ndarray, val_ratio: float = 0.1):
        """
        在给定序列上训练 PatchTST。

        参数:
            series: 一维训练序列
            val_ratio: 验证集比例 (用于 early stopping)
        """
        device = torch.device(self.device)

        self.model = SimplePatchTST(
            context_length=self.context_length,
            horizon=self.horizon,
        ).to(device)

        # 构造训练样本: sliding window
        n = len(series)
        total_len = self.context_length + self.horizon
        if n < total_len + 10:
            print(f"训练数据太短 ({n} < {total_len + 10}), 跳过训练")
            return

        indices = list(range(0, n - total_len, 1))
        val_start = int(len(indices) * (1 - val_ratio))
        train_indices = indices[:val_start]
        val_indices = indices[val_start:]

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        best_val_loss = float("inf")
        patience = 10
        patience_counter = 0

        def _make_batch(idxs):
            """
            构造 instance-normalized 的 batch。
            每个样本用自己 context 窗口的 mean/std 标准化。
            """
            x_list = []
            y_list = []
            for i in idxs:
                ctx = series[i:i + self.context_length]
                tgt = series[i + self.context_length:i + total_len]
                # Instance normalization
                ctx_mean = ctx.mean()
                ctx_std = ctx.std()
                if ctx_std < 1e-8:
                    ctx_std = 1.0
                x_list.append(torch.tensor((ctx - ctx_mean) / ctx_std, dtype=torch.float32))
                y_list.append(torch.tensor((tgt - ctx_mean) / ctx_std, dtype=torch.float32))
            return torch.stack(x_list).to(device), torch.stack(y_list).to(device)

        for epoch in range(self.epochs):
            self.model.train()
            np.random.shuffle(train_indices)
            batch_size = 32

            for batch_start in range(0, len(train_indices), batch_size):
                batch_idx = train_indices[batch_start:batch_start + batch_size]
                x_batch, y_batch = _make_batch(batch_idx)

                optimizer.zero_grad()
                pred = self.model(x_batch)
                loss = loss_fn(pred, y_batch)
                loss.backward()
                optimizer.step()

            # 验证
            self.model.eval()
            with torch.no_grad():
                x_val, y_val = _make_batch(val_indices)
                val_pred = self.model(x_val)
                val_loss = loss_fn(val_pred, y_val).item()

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        # 恢复最优参数
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        self._trained = True
        print(f"PatchTST 训练完成: {epoch + 1} epochs, best val loss = {best_val_loss:.6f}")

    def predict(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """
        给定原始价格 context, 预测未来 horizon 步。
        使用 instance normalization (RevIN 风格): 每次推理时用当前 context 窗口的
        mean/std 做标准化, 预测后再还原。不依赖训练集的全局统计量。
        """
        if not self._trained or self.model is None:
            raise RuntimeError("PatchTST 未训练。请先调用 train_model()。")

        device = torch.device(self.device)
        ctx = context[-self.context_length:]

        # Instance normalization: 用当前窗口的 mean/std
        ctx_mean = float(np.mean(ctx))
        ctx_std = float(np.std(ctx))
        if ctx_std < 1e-8:
            ctx_std = 1.0

        normalized_context = (ctx - ctx_mean) / ctx_std
        context_tensor = torch.tensor(
            normalized_context, dtype=torch.float32, device=device
        ).unsqueeze(0)

        with torch.no_grad():
            pred_normalized = self.model(context_tensor)

        # 还原到原始量级 (用当前窗口的统计量)
        result = pred_normalized[0, :horizon].cpu().numpy() * ctx_std + ctx_mean
        return result.astype(np.float64)

    def release(self):
        if self.model is not None:
            del self.model
            self.model = None
            self._trained = False
