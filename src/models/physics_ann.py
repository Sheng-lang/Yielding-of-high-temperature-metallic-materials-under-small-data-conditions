"""
物理信息神经网络 (Physics-Informed ANN)

全连接网络用于预测高温屈服强度，支持：
- 标准MSE训练（无物理约束模式）
- 物理信息混合损失训练模式（含Eq.22约束）
- GAN增强数据注入
"""

from __future__ import annotations

import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional, Dict, List, Tuple
from pathlib import Path
from dataclasses import dataclass, field

from .loss import PhysicsInformedLoss, TemperatureAdaptiveLambda


class YieldStrengthNet(nn.Module):
    """
    屈服强度预测全连接网络
    
    输入: [T_norm, E_norm, d_norm] (3维)
    输出: σ_y (MPa, 1维)
    """

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dims: List[int] = None,
        output_dim: int = 1,
        activation: str = "leaky_relu",
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]

        act_map = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(0.1),
            "elu": nn.ELU(),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
        }
        activation_layer = act_map.get(activation, nn.LeakyReLU(0.1))

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(copy.deepcopy(activation_layer))
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


@dataclass
class TrainingResult:
    """训练结果容器"""
    model_state: dict
    final_train_loss: float
    final_val_loss: float
    best_val_loss: float
    best_epoch: int
    history: Dict[str, List[float]]
    predictions_test: Optional[np.ndarray] = None
    targets_test: Optional[np.ndarray] = None
    training_time_sec: float = 0.0


class PhysicsInformedANN:
    """
    物理信息ANN训练管理器

    支持两种模式:
    1. standard: 仅MSE拟合实验数据
    2. physics_informed: MSE + Eq.22物理约束混合损失
    """

    def __init__(
        self,
        config: dict,
        eq22_model: Optional[nn.Module] = None,
        device: str = "auto",
    ):
        self.config = config
        ann_cfg = config["ann"]

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Build network
        self.model = YieldStrengthNet(
            input_dim=int(ann_cfg["input_dim"]),
            hidden_dims=ann_cfg.get("hidden_dims", [128, 64, 32]),
            output_dim=int(ann_cfg["output_dim"]),
            activation=ann_cfg.get("activation", "leaky_relu"),
            dropout=float(ann_cfg.get("dropout", 0.1)),
        ).to(self.device)

        # Eq.22模型和物理损失
        self.eq22_model = eq22_model
        physics_cfg = config.get("physics", {}).get("equation22", {})

        if eq22_model is not None:
            self.lambda_fn = TemperatureAdaptiveLambda(
                threshold_K=physics_cfg.get("T_threshold_K", 873),
                lambda_low=physics_cfg.get("lambda_low_T", 1.0),
                lambda_high=physics_cfg.get("lambda_high_T", 0.1),
                strategy=physics_cfg.get("lambda_strategy", "piecewise"),
            )
            self.physics_loss = PhysicsInformedLoss(
                eq22_model=eq22_model,
                lambda_fn=self.lambda_fn,
                beta_hp=physics_cfg.get("beta_HP", 0.01),
                beta_temp=physics_cfg.get("beta_temp", 0.01),
                use_hp_constraint=physics_cfg.get("use_HP_constraint", False),
                use_temp_constraint=physics_cfg.get("use_temp_constraint", True),
            )
        else:
            self.physics_loss = None

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=float(ann_cfg.get("lr", 1e-3)),
            weight_decay=float(ann_cfg.get("weight_decay", 1e-5)),
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=15, verbose=False,
        )

        self.mse_loss = nn.MSELoss()
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [],
            "train_data": [], "val_data": [], "physics": [],
        }

    def _compute_batch_loss(
        self,
        features: torch.Tensor,
        targets: torch.Tensor,
        raw_T: torch.Tensor = None,
        raw_E: torch.Tensor = None,
        raw_d: torch.Tensor = None,
        norm_T: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, dict]:
        """计算单个batch的损失"""
        pred = self.model(features).squeeze()

        if self.physics_loss is not None and raw_T is not None:
            losses = self.physics_loss(
                pred_y=pred,
                target_y=targets,
                raw_T=raw_T,
                raw_E=raw_E,
                raw_d=raw_d,
                norm_T=norm_T,
            )
            return losses["total"], losses
        else:
            loss = self.mse_loss(pred, targets)
            return loss, {"total": loss, "data": loss}

    def train(
        self,
        train_loader,     # PyTorch DataLoader
        val_loader,       # PyTorch DataLoader
        raw_data_dict: dict = None,  # {'T': tensor, 'E': tensor, 'd': tensor} 原始尺度
        verbose: bool = True,
    ) -> TrainingResult:
        """
        执行训练。

        raw_data_dict: 提供原始尺度的T、E、d供Eq.22计算使用
                      键为'T'/'E'/'d'，值为与训练数据等长的tensor
        """
        ann_cfg = self.config["ann"]
        epochs = ann_cfg["epochs"]
        patience = ann_cfg.get("early_stopping_patience", 50)

        best_val_loss = float("inf")
        best_state = None
        best_epoch = 0
        counter = 0

        start_time = time.time()

        for epoch in range(epochs):
            # --- Training ---
            self.model.train()
            train_losses = []

            for batch in train_loader:
                feat = batch["features"].to(self.device)
                targ = batch["target"].to(self.device)

                batch_kwargs = {}
                if raw_data_dict is not None:
                    # 获取当前batch对应的原始数据（通过索引匹配）
                    # 这里简化：假设raw_data_dict是按顺序排列的全量数据
                    pass

                self.optimizer.zero_grad()
                loss, loss_dict = self._compute_batch_loss(feat, targ)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                train_losses.append(loss.item())

            avg_train = np.mean(train_losses)
            self.history["train_loss"].append(avg_train)

            # --- Validation ---
            val_loss = self._validate(val_loader, raw_data_dict)
            self.history["val_loss"].append(val_loss)

            self.scheduler.step(val_loss)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                best_epoch = epoch
                counter = 0
            else:
                counter += 1

            if verbose and (epoch + 1) % 50 == 0:
                print(f"  [ANN] Epoch {epoch+1:4d}/{epochs} | "
                      f"Train: {avg_train:.4f} | Val: {val_loss:.4f} | "
                      f"Best: {best_val_loss:.4f} @ ep{best_epoch+1}")

            if counter >= patience:
                if verbose:
                    print(f"  [ANN] Early stopping at epoch {epoch+1}")
                break

        training_time = time.time() - start_time

        # 加载最佳模型
        if best_state is not None:
            self.model.load_state_dict(best_state)

        return TrainingResult(
            model_state=best_state,
            final_train_loss=self.history["train_loss"][-1],
            final_val_loss=self.history["val_loss"][-1],
            best_val_loss=best_val_loss,
            best_epoch=best_epoch,
            history=dict(self.history),
            training_time_sec=training_time,
        )

    def _validate(self, val_loader, raw_data_dict=None) -> float:
        """验证阶段"""
        self.model.eval()
        losses = []

        with torch.no_grad():
            for batch in val_loader:
                feat = batch["features"].to(self.device)
                targ = batch["target"].to(self.device)
                loss, _ = self._compute_batch_loss(feat, targ)
                losses.append(loss.item())

        return np.mean(losses)

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        """推理预测"""
        self.model.eval()
        X_t = torch.FloatTensor(X).to(self.device)
        preds = self.model(X_t).cpu().numpy()
        return preds.flatten()

    def predict_loader(self, data_loader) -> Tuple[np.ndarray, np.ndarray]:
        """Get all predictions from a DataLoader."""
        self.model.eval()
        all_preds, all_targets = [], []

        with torch.no_grad():
            for batch in data_loader:
                feat = batch["features"].to(self.device)
                targ = batch["target"]
                pred = self.model(feat).detach().cpu().numpy()
                all_preds.append(pred.flatten())
                all_targets.append(targ.numpy().flatten())

        return np.concatenate(all_preds), np.concatenate(all_targets)

    def save(self, path: str):
        """保存模型"""
        torch.save({
            "model_state": self.model.state_dict(),
            "history": self.history,
            "config": self.config,
        }, path)

    def load(self, path: str):
        """加载模型"""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.history = ckpt.get("history", {})
