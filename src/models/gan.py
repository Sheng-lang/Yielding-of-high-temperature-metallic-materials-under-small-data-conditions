"""
条件GAN (cGAN) 数据增强模块

目标: 在保持物理合理性的前提下，生成合成表格数据以扩充稀疏温度分布。

架构:
- Generator: noise + condition → synthetic features
- Discriminator: (features, condition) → real/fake

训练完成后，Generator可批量生成合成样本，
经Eq.22物理有效性过滤后注入ANN训练集。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional, Tuple, Dict
from dataclasses import dataclass


class Generator(nn.Module):
    """
    条件生成器网络

    输入: 拼接 [噪声向量 z, 条件向量 c]
    输出: 合成特征向量 x_fake（与真实数据同维度）
    """

    def __init__(
        self,
        noise_dim: int = 16,
        condition_dim: int = 3,
        output_dim: int = 4,  # T, E, d, yield
        hidden_dims: list = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]

        input_dim = noise_dim + condition_dim

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)
        self.noise_dim = noise_dim

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """z: (batch, noise_dim), c: (batch, condition_dim)"""
        input_vec = torch.cat([z, c], dim=1)
        return self.net(input_vec)

    def generate(self, c: torch.Tensor, n_samples: Optional[int] = None) -> torch.Tensor:
        """
        生成给定条件下的合成数据。
        
        如果n_samples不为None，则重复/截断c到该数量。
        """
        if n_samples is not None and n_samples != c.shape[0]:
            # 通过索引循环扩展或截断
            idx = torch.arange(n_samples) % c.shape[0]
            c = c[idx]

        batch_size = c.shape[0]
        z = torch.randn(batch_size, self.noise_dim, device=c.device, dtype=c.dtype)
        return self.forward(z, c)


class Discriminator(nn.Module):
    """
    条件判别器网络

    输入: 拼接 [特征向量 x, 条件向量 c]
    输出: 真实概率标量
    """

    def __init__(
        self,
        feature_dim: int = 4,
        condition_dim: int = 3,
        hidden_dims: list = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]

        input_dim = feature_dim + condition_dim

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """x: (batch, feature_dim), c: (batch, condition_dim)"""
        input_vec = torch.cat([x, c], dim=1)
        return self.net(input_vec)


@dataclass
class GANTrainingConfig:
    """cGAN超参数配置"""
    noise_dim: int = 16
    condition_dim: int = 3
    output_dim: int = 4       # [T_norm, E_norm, d_norm, yield_norm]
    gen_hidden: list = None   # default [128, 64]
    disc_hidden: list = None  # default [128, 64]
    dropout: float = 0.2
    lr_g: float = 1e-3
    lr_d: float = 5e-4
    epochs: int = 2000
    batch_size: int = 32
    device: str = "cpu"


class ConditionalGAN:
    """
    条件GAN训练管理类

    完整的训练循环、生成和物理过滤流程。
    """

    def __init__(self, config: GANTrainingConfig):
        self.config = config
        self.device = torch.device(config.device)

        # 构建网络
        if config.gen_hidden is None:
            config.gen_hidden = [128, 64]
        if config.disc_hidden is None:
            config.disc_hidden = [128, 64]

        self.generator = Generator(
            noise_dim=config.noise_dim,
            condition_dim=config.condition_dim,
            output_dim=config.output_dim,
            hidden_dims=config.gen_hidden,
            dropout=config.dropout,
        ).to(self.device)

        self.discriminator = Discriminator(
            feature_dim=config.output_dim,
            condition_dim=config.condition_dim,
            hidden_dims=config.disc_hidden,
            dropout=config.dropout,
        ).to(self.device)

        # 优化器
        self.opt_g = optim.Adam(self.generator.parameters(), lr=config.lr_g, betas=(0.5, 0.999))
        self.opt_d = optim.Adam(self.discriminator.parameters(), lr=config.lr_d, betas=(0.5, 0.999))

        # 损失函数（BCE with logits）
        self.adversarial_loss = nn.BCEWithLogitsLoss()

        self.training_history = {"d_loss": [], "g_loss": []}

    def train(
        self,
        X_features: np.ndarray,      # (N, 3) 归一化特征 [T, E, d]
        y_target: np.ndarray,         # (N,) 屈服强度
        condition_cols: np.ndarray = None,  # 用于条件的列（默认使用X）
        verbose: bool = True,
    ) -> dict:
        """
        训练cGAN。

        参数:
            X_features: 归一化特征矩阵 (N, 3)
            y_target: 目标值 (N,)
            condition_cols: 条件向量（默认用X_features本身）
        """
        cfg = self.config

        # 准备数据
        X_tensor = torch.FloatTensor(X_features).to(self.device)
        y_tensor = torch.FloatTensor(y_target).unsqueeze(1).to(self.device)

        # 特征+目标拼接为完整输出
        data_full = torch.cat([X_tensor, y_tensor], dim=1)  # (N, 4)

        if condition_cols is None:
            condition = X_tensor
        else:
            condition = torch.FloatTensor(condition_cols).to(self.device)

        dataset = torch.utils.data.TensorDataset(data_full, condition)
        loader = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

        valid = nn.Sigmoid()
        ones_val = 1.0
        zeros_val = 0.0

        for epoch in range(cfg.epochs):
            epoch_d_loss = 0.0
            epoch_g_loss = 0.0
            n_batches = 0

            for real_data, cond in loader:
                real_data = real_data.to(self.device)
                cond = cond.to(self.device)
                batch_size = real_data.shape[0]

                # === 训练判别器 ===
                self.opt_d.zero_grad()

                # 真实样本标签为1
                labels_real = torch.full((batch_size, 1), ones_val, device=self.device)
                output_real = self.discriminator(real_data, cond)
                loss_real = self.adversarial_loss(output_real, labels_real)

                # 假样本标签为0
                noise = torch.randn(batch_size, cfg.noise_dim, device=self.device)
                fake_data = self.generator(noise, cond)
                labels_fake = torch.full((batch_size, 1), zeros_val, device=self.device)
                output_fake = self.discriminator(fake_data.detach(), cond)
                loss_fake = self.adversarial_loss(output_fake, labels_fake)

                loss_d = (loss_real + loss_fake) / 2
                loss_d.backward()
                self.opt_d.step()
                epoch_d_loss += loss_d.item()

                # === 训练生成器 ===
                self.opt_g.zero_grad()

                # 生成器希望判别器认为假样本是真的
                output_gen = self.discriminator(fake_data, cond)
                loss_g = self.adversarial_loss(output_gen, labels_real)
                loss_g.backward()
                self.opt_g.step()
                epoch_g_loss += loss_g.item()

                n_batches += 1

            self.training_history["d_loss"].append(epoch_d_loss / max(n_batches, 1))
            self.training_history["g_loss"].append(epoch_g_loss / max(n_batches, 1))

            if verbose and (epoch + 1) % 200 == 0:
                print(f"  [GAN] Epoch {epoch+1}/{cfg.epochs} | "
                      f"D_loss: {self.training_history['d_loss'][-1]:.4f} | "
                      f"G_loss: {self.training_history['g_loss'][-1]:.4f}")

        return {
            "d_losses": self.training_history["d_loss"],
            "g_losses": self.training_history["g_loss"],
        }

    @torch.no_grad()
    def generate_synthetic(
        self,
        conditions: np.ndarray,
        n_per_condition: int = 3,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        批量生成合成数据。

        参数:
            conditions: 条件数组 (M, condition_dim)，通常为归一化的[T, E]
            n_per_condition: 每个条件生成的样本数

        返回:
            X_synthetic (M*n_per_condition, 3): 生成的特征
            y_synthetic (M*n_per_condition,): 生成的屈服强度
        """
        self.generator.eval()
        cond_tensor = torch.FloatTensor(conditions).to(self.device)

        all_outputs = []
        for _ in range(n_per_condition):
            out = self.generator.generate(cond_tensor)
            all_outputs.append(out.cpu().numpy())

        all_data = np.vstack(all_outputs)  # (M*n, 4)
        X_syn = all_data[:, :3]           # [T, E, d]
        y_syn = all_data[:, 3]            # yield

        return X_syn, y_syn

    def filter_by_physics(
        self,
        X_synthetic: np.ndarray,
        y_synthetic: np.ndarray,
        eq22_model=None,
        max_deviation_pct: float = 50.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Eq.22物理有效性过滤：丢弃与理论预测偏差过大的样本。

        参数:
            max_deviation_pct: 允许的最大偏差百分比
        """
        if eq22_model is None or len(y_synthetic) == 0:
            return X_synthetic, y_synthetic

        import torch
        from ...physics.equation22 import Equation22, MaterialParameters

        # 这里需要原始尺度的T、E、d来计算Eq.22
        # 注意：传入的是归一化特征，需要反归一化
        # 此方法在Pipeline中调用时已处理反归一化
        # 这里做简单相对偏差检查作为占位
        # 实际过滤逻辑在pipeline中完成
        deviations = np.abs(y_synthetic - np.median(y_synthetic)) / (np.median(np.abs(y_synthetic)) + 1e-8)
        mask = deviations < (max_deviation_pct / 100.0)

        return X_synthetic[mask], y_synthetic[mask]

    def plot_training_history(self, save_path: str):
        """绘制GAN训练loss曲线"""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(self.training_history["d_loss"], label="Discriminator", alpha=0.7)
        ax.plot(self.training_history["g_loss"], label="Generator", alpha=0.7)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("cGAN Training History")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
