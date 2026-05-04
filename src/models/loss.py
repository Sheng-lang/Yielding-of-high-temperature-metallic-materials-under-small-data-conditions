"""
物理信息损失函数 — 温度自适应混合损失

L_total = L_data + λ(T) · L_physics + β₁ · L_HP + β₂ · L_Temp

核心设计:
- λ(T): 温度自适应权重函数
  - T ≤ 873K: Eq.22准确 → λ大（强约束）
  - T > 873K:  Eq.22高估 → λ小（弱约束，让ANN自由修正）

- L_physics: ANN预测与Eq.22理论值的偏差
- L_HP: Hall-Petch单调性软约束（可选）
- L_Temp: 热软化单调性软约束（可选）
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Literal


class TemperatureAdaptiveLambda(nn.Module):
    """
    温度自适应物理约束权重 λ(T)

    支持三种策略：
    - piecewise: 分段常数函数（推荐）
    - linear:   线性过渡
    - constant: 常数权重
    """

    def __init__(
        self,
        threshold_K: float = 873.0,
        lambda_low: float = 1.0,
        lambda_high: float = 0.1,
        strategy: str = "piecewise",
        T_min: float = 298.0,
        T_max: float = 1273.0,
    ):
        super().__init__()
        self.threshold_K = threshold_K
        self.lambda_low = lambda_low
        self.lambda_high = lambda_high
        self.strategy = strategy
        self.T_min = T_min
        self.T_max = T_max

    def forward(self, T_normalized: torch.Tensor) -> torch.Tensor:
        """
        计算每个样本的λ值。

        参数:
            T_normalized: 归一化后的温度张量（任意shape）

        返回:
            λ张量（与输入同shape）
        """
        if self.strategy == "piecewise":
            # 需要反归一化来判断实际温度是否超过阈值
            # 这里假设调用者会传入原始T或提供映射信息
            # 简化实现：基于归一化值的线性映射估算
            # 更精确的做法在Pipeline中使用原始温度
            threshold_norm = (self.threshold_K - self.T_min) / (self.T_max - self.T_min + 1e-8)
            result = torch.where(
                T_normalized <= threshold_norm,
                torch.full_like(T_normalized, self.lambda_low),
                torch.full_like(T_normalized, self.lambda_high),
            )

        elif self.strategy == "linear":
            threshold_norm = (self.threshold_K - self.T_min) / (self.T_max - self.T_min + 1e-8)
            slope = (self.lambda_low - self.lambda_high) / (1.0 - threshold_norm + 1e-8)
            intercept = self.lambda_high - slope * threshold_norm
            result = torch.clamp(slope * T_normalized + intercept,
                                 min=min(self.lambda_low, self.lambda_high),
                                 max=max(self.lambda_low, self.lambda_high))

        elif self.strategy == "constant":
            result = torch.full_like(T_normalized, self.lambda_low)

        else:
            raise ValueError(f"Unknown lambda strategy: {self.strategy}")

        return result

    def forward_raw_T(self, T_raw: torch.Tensor) -> torch.Tensor:
        """使用原始温度(K)计算λ（更精确）"""
        if self.strategy == "piecewise":
            result = torch.where(
                T_raw <= self.threshold_K,
                torch.full_like(T_raw, self.lambda_low),
                torch.full_like(T_raw, self.lambda_high),
            )
        elif self.strategy == "linear":
            slope = (self.lambda_low - self.lambda_high) / (self.threshold_K - self.T_min + 1e-8)
            intercept = self.lambda_low - slope * self.threshold_K
            result = torch.clamp(
                slope * T_raw + intercept,
                min=min(self.lambda_low, self.lambda_high),
                max=max(self.lambda_low, self.lambda_high),
            )
        else:
            result = torch.full_like(T_raw, self.lambda_low)

        return result


class PhysicsInformedLoss(nn.Module):
    """
    物理信息混合损失函数

    L_total = MSE(σ_pred, σ_exp) 
              + λ(T) * MSE(σ_pred, σ_eq22)
              + β_HP * L_HP_monotonicity
              + β_Temp * L_temp_monotonicity
    """

    def __init__(
        self,
        eq22_model: nn.Module,          # Equation22实例
        lambda_fn: TemperatureAdaptiveLambda,
        beta_hp: float = 0.01,
        beta_temp: float = 0.01,
        use_hp_constraint: bool = False,
        use_temp_constraint: bool = True,
    ):
        super().__init__()
        self.eq22_model = eq22_model
        self.lambda_fn = lambda_fn
        self.beta_hp = beta_hp
        self.beta_temp = beta_temp
        self.use_hp_constraint = use_hp_constraint
        self.use_temp_constraint = use_temp_constraint

        self.mse = nn.MSELoss(reduction="mean")

    def forward(
        self,
        pred_y: torch.Tensor,             # ANN预测的屈服强度 (batch,)
        target_y: torch.Tensor,           # 实验屈服强度 (batch,)
        raw_T: torch.Tensor,              # 原始温度 (K) (batch,)
        raw_E: Optional[torch.Tensor] = None,
        raw_d: Optional[torch.Tensor] = None,
        norm_T: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        计算总损失及各分项。

        返回:
            dict包含 'total', 'data', 'physics', 'hp', 'temp' 各项损失
        """
        # 1. 数据拟合损失
        L_data = self.mse(pred_y.squeeze(), target_y)

        # 2. 物理一致性损失（Eq.22偏差惩罚）
        eq22_pred = self.eq22_model(raw_T, E=raw_E, d=raw_d)
        L_physics = self.mse(pred_y.squeeze(), eq22_pred)

        # 温度自适应权重
        if norm_T is not None:
            lam = self.lambda_fn(norm_T)
        else:
            lam = self.lambda_fn.forward_raw_T(raw_T)

        L_physics_weighted = (lam * (pred_y.squeeze() - eq22_pred) ** 2).mean()

        total = L_data + L_physics_weighted

        losses = {
            "total": total,
            "data": L_data,
            "physics": L_physics_weighted,
            "lambda_mean": lam.mean(),
        }

        # 3. Hall-Petch单调性软约束（可选）
        # d越小 → σ越大。如果批次内d变化，检查相关性
        if self.use_hp_constraint and raw_d is not None:
            # 使用梯度符号惩罚：∂σ/∂d 应 < 0
            # 这里简化为对pred_y关于d的数值梯度
            L_hp = self._monotonicity_penalty(raw_d, pred_y, expected_negative=True)
            total = total + self.beta_hp * L_hp
            losses["hp"] = L_hp
        else:
            losses["hp"] = torch.tensor(0.0)

        # 4. 热软化单调性软约束（可选）
        # T越高 → σ越小
        if self.use_temp_constraint:
            L_temp = self._monotonicity_penalty(raw_T, pred_y, expected_negative=True)
            total = total + self.beta_temp * L_temp
            losses["temp"] = L_temp
        else:
            losses["temp"] = torch.tensor(0.0)

        losses["total"] = total
        return losses

    def _monotonicity_penalty(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        expected_negative: bool = True,
    ) -> torch.Tensor:
        """
        单调性软约束惩罚项。

        对x排序后检查y的单调趋势，违反则施加惩罚。
        使用Spearman风格的相关性惩罚。
        """
        # 中心化
        xc = x - x.mean()
        yc = y - y.mean()

        # 协方差
        cov = (xc * yc).mean()
        var_x = (xc ** 2).mean() + 1e-8

        # 类似回归系数
        beta = cov / var_x

        if expected_negative:
            # 期望beta < 0（负相关），违反时惩罚正值部分
            penalty = torch.relu(beta) ** 2
        else:
            penalty = torch.relu(-beta) ** 2

        return penalty
