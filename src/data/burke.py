"""
Burke方程晶粒长大插值器

HEAs在高温下发生晶粒长大，导致有效晶粒尺寸随温度升高而增大。
由于实验仅提供有限温度点的晶粒尺寸测量值，使用经典Burke方程进行插值:

    d^n - d_0^n = k * t

其中:
  - n: 生长指数（典型值2~4，金属通常取4）
  - k: 温度相关的速率常数（Arrhenius型: k = k_0 * exp(-Q/RT)）
  - t: 时间

本模块利用已知的有限个温度点反推k-T关系，然后内插任意温度的晶粒尺寸。
"""

from __future__ import annotations

import numpy as np
import torch
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class BurkeParams:
    """Burke方程参数"""
    n: float = 4.0          # 生长指数
    k0: float = 1e20        # 前置因子
    Q_Jmol: float = 300e3   # 激活能 (J/mol)
    R: float = 8.314        # 气体常数


def burke_equation(d0: float, k: float, t: float, n: float = 4.0) -> float:
    """Burke方程: d^n = d_0^n + k*t"""
    return (d0**n + k * t) ** (1.0 / n)


class BurkeGrainGrowthInterpolator:
    """
    基于Burke方程的晶粒尺寸温度插值器。

    工作流程:
    1. 从已知数据点（有实测晶粒尺寸的温度点）反推等效k值
    2. 对k-T关系建模（指数拟合）
    3. 内插/外推任意温度的晶粒尺寸
    """

    def __init__(
        self,
        temperatures: np.ndarray,
        measured_grain_sizes: np.ndarray,
        d0: float,
        t_ref: float = 1.0,
        n_exp: float = 4.0,
    ):
        """
        参数:
            temperatures: 有实测晶粒尺寸的温度数组 (K)
            measured_grain_sizes: 对应的有效晶粒尺寸 (μm)
            d0: 初始/参考温度晶粒尺寸 (μm)
            t_ref: 参考时间（小时），用于归一化k
            n_exp: Burke方程生长指数
        """
        self.temperatures = temperatures.astype(float)
        self.measured_d = measured_grain_sizes.astype(float)
        self.d0 = float(d0)
        self.t_ref = float(t_ref)
        self.n = float(n_exp)

        # 从已知点反推k值
        self._fit_k_from_measurements()

    def _fit_k_from_measurements(self):
        """根据实测晶粒尺寸反推各温度点的等效k值"""
        k_values = []
        valid_temps = []

        for T, d_meas in zip(self.temperatures, self.measured_d):
            if d_meas > 0 and d_meas != self.d0:
                k = (d_meas**self.n - self.d0**self.n) / self.t_ref
                k_values.append(k)
                valid_temps.append(T)

        self.k_temps = np.array(valid_temps)
        self.k_values = np.array(k_values)

        # 对k-T做对数线性拟合: ln(k) = ln(k0) - Q/(R*T)
        if len(self.k_values) >= 2:
            inv_T = 1.0 / self.k_temps
            ln_k = np.log(np.maximum(self.k_values, 1e-40))

            # 最小二乘拟合
            A = np.vstack([np.ones(len(inv_T)), -inv_T]).T
            coeffs, *_ = np.linalg.lstsq(A, ln_k, rcond=None)

            self.ln_k0_fit = coeffs[0]
            self.Q_over_R_fit = coeffs[1]  # Q/R

            self._fitted = True
        else:
            self._fitted = False
            # 使用默认参数
            self.ln_k0_fit = 0.0
            self.Q_over_R_fit = 0.0

    def interpolate(self, T: np.ndarray) -> np.ndarray:
        """
        内插/外推给定温度下的晶粒尺寸。

        参数:
            T: 温度数组 (K)

        返回:
            晶粒尺寸数组 (μm)
        """
        T = np.asarray(T, dtype=float)
        result = np.full_like(T, self.d0)

        for i, ti in enumerate(T):
            if ti <= self.temperatures.min():
                # 低温区：无显著长大，保持d0
                result[i] = self.d0
            elif self._fitted:
                # 使用拟合的Arrhenius关系
                ln_k = self.ln_k0_fit - self.Q_over_R_fit / ti
                k = np.exp(np.clip(ln_k, -100, 100))
                d_new = burke_equation(self.d0, k, self.t_ref, self.n)
                result[i] = d_new
            else:
                result[i] = self.d0

        return result

    def interpolate_torch(self, T: torch.Tensor) -> torch.Tensor:
        """PyTorch版本（可微分），用于端到端训练"""
        ln_k0 = torch.tensor(self.ln_k0_fit, dtype=T.dtype, device=T.device)
        QR = torch.tensor(self.Q_over_R_fit, dtype=T.dtype, device=T.device)
        d0_t = torch.tensor(self.d0, dtype=T.dtype, device=T.device)
        n_t = torch.tensor(self.n, dtype=T.dtype, device=T.device)
        t_ref_t = torch.tensor(self.t_ref, dtype=T.dtype, device=T.device)

        ln_k = ln_k0 - QR / T
        k = torch.exp(torch.clamp(ln_k, min=-100, max=100))
        d_new = (d0_t**n_t + k * t_ref_t) ** (1.0 / n_t)

        # 低温保护：低于最低已知温度时返回d0
        T_min = torch.tensor(self.temperatures.min(), dtype=T.dtype, device=T.device)
        return torch.where(T <= T_min, d0_t, d_new)


def interpolate_hea_grain_size(
    df: pd.DataFrame,
    d0: float,
    n_exp: float = 4.0,
    t_hours: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    HEA晶粒尺寸便捷插值函数。

    从DataFrame提取已有晶粒尺寸的温度点，补全缺失值。

    返回:
        all_temps: 所有温度值
        interpolated_d: 对应的插值晶粒尺寸
    """
    import pandas as pd

    # 找到有有效d_effective的行
    has_d = df["d_effective_um"].notna()
    known_temps = df.loc[has_d, "T_K"].values
    known_d = df.loc[has_d, "d_effective_um"].values

    interpolator = BurkeGrainGrowthInterpolator(
        temperatures=known_temps,
        measured_grain_sizes=known_d,
        d0=d0,
        t_ref=t_hours,
        n_exp=n_exp,
    )

    all_temps = df["T_K"].values
    interpolated_d = interpolator.interpolate(all_temps)

    return all_temps, interpolated_d
