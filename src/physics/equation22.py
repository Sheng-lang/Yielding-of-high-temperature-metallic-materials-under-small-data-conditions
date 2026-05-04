"""
Eq.22 物理模型：温度-晶粒尺寸-杨氏模量-屈服强度耦合模型

参考文献: He et al., "Construction, validation, and analysis of a temperature-grain
size-yield strength coupled model without fitting parameters"

Eq.22 公式:
  σ_y(T) = [ (1+ν₀)/(1+ν) · E(T)/E₀ · d₀/d(T) · (1 - (T-T₀)/(T_m-T₀)) ]^0.5 · σ_y(T₀)

其中:
  - ν: 泊松比（简化为常数）
  - E(T): 温度T下的杨氏模量
  - d(T): 温度T下的有效晶粒尺寸
  - T_m: 熔点
  - T₀: 参考温度（室温）
  - σ_y(T₀): 参考温度屈服强度

注意：本实现中泊松比简化为不随温度变化的常数。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, Union


@dataclass
class MaterialParameters:
    """材料物理参数容器"""
    Tm_K: float           # 熔点 (K)
    T0_K: float = 298.0   # 参考温度 (K)
    E0_GPa: float = 80.9  # 参考温度杨氏模量 (GPa)
    sigma_y0_MPa: float = 940.0  # 参考温度屈服强度 (MPa)
    d0_um: float = 0.50   # 参考温度晶粒尺寸 (μm)
    nu: float = 0.30      # 泊松比（常数近似）
    nu0: float = 0.30     # 参考温度泊松比


class Equation22(nn.Module):
    """
    Eq.22 耦合模型的PyTorch可微分实现。

    支持批量计算和反向传播，可直接嵌入ANN训练作为物理约束。

    用法示例:
        >>> params = MaterialParameters(Tm_K=1553, E0_GPa=80.9, sigma_y0_MPa=940)
        >>> model = Equation22(params)
        >>> T = torch.tensor([298.0, 573.0, 873.0])
        >>> E = torch.tensor([80.9, 72.8, 50.0])
        >>> d = torch.tensor([0.5, 0.5, 0.5])
        >>> sigma_y = model(T, E, d)
    """

    def __init__(self, params: MaterialParameters):
        super().__init__()
        self.params = params

        # 注册为buffer（不参与梯度计算但会随模型移动设备）
        self.register_buffer("Tm", torch.tensor(params.Tm_K))
        self.register_buffer("T0", torch.tensor(params.T0_K))
        self.register_buffer("E0", torch.tensor(params.E0_GPa))
        self.register_buffer("sigma_y0", torch.tensor(params.sigma_y0_MPa))
        self.register_buffer("d0", torch.tensor(params.d0_um))
        self.register_buffer("nu", torch.tensor(params.nu))
        self.register_buffer("nu0", torch.tensor(params.nu0))

    def forward(
        self,
        T: torch.Tensor,
        E: Union[torch.Tensor, None] = None,
        d: Union[torch.Tensor, None] = None,
    ) -> torch.Tensor:
        """
        计算Eq.22预测的屈服强度。

        参数:
            T: 温度张量 (K), shape (*,)
            E: 杨氏模量张量 (GPa), shape (*,) 或 None（使用参考值）
            d: 有效晶粒尺寸张量 (μm), shape (*,) 或 None（使用参考值）

        返回:
            屈服强度预测值 (MPa), shape (*,)
        """
        # 确保输入为tensor并移动到正确设备
        T = torch.as_tensor(T, dtype=self.Tm.dtype, device=self.Tm.device)
        original_shape = T.shape

        if E is None:
            E = self.E0.expand_as(T)
        else:
            E = torch.as_tensor(E, dtype=self.E0.dtype, device=self.E0.device)

        if d is None:
            d = self.d0.expand_as(T)
        else:
            d = torch.as_tensor(d, dtype=self.d0.dtype, device=self.d0.device)

        # --- Eq.22 各项 ---
        # 泊松比项 (1+ν₀)/(1+ν)，因ν=ν₀=const，此项=1
        nu_ratio = (1.0 + self.nu0) / (1.0 + self.nu)

        # 模量项 E(T)/E₀
        E_ratio = E / self.E0

        # 晶粒尺寸项 d₀/d(T)
        d_ratio = self.d0 / torch.clamp(d, min=1e-8)

        # 温度软化项 [1 - (T-T₀)/(T_m-T₀)]
        temp_factor = 1.0 - (T - self.T0) / (self.Tm - self.T0)

        # 组合并开方
        combined = nu_ratio * E_ratio * d_ratio * temp_factor
        combined = torch.clamp(combined, min=0.0)  # 物理约束：非负

        sigma_y = torch.sqrt(combined) * self.sigma_y0

        return sigma_y.reshape(original_shape)

    def compute_components(
        self,
        T: torch.Tensor,
        E: Optional[torch.Tensor] = None,
        d: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """返回Eq.22各分解项的详细分析。"""
        T = torch.as_tensor(T, dtype=self.Tm.dtype, device=self.Tm.device)

        if E is None:
            E = self.E0.expand_as(T)
        else:
            E = torch.as_tensor(E, dtype=self.E0.dtype, device=self.E0.device)

        if d is None:
            d = self.d0.expand_as(T)
        else:
            d = torch.as_tensor(d, dtype=self.d0.dtype, device=self.d0.device)

        nu_ratio = (1.0 + self.nu0) / (1.0 + self.nu)
        E_ratio = E / self.E0
        d_ratio = self.d0 / torch.clamp(d, min=1e-8)
        temp_factor = 1.0 - (T - self.T0) / (self.Tm - self.T0)

        components = {
            "nu_factor": nu_ratio,
            "E_factor": E_ratio,
            "d_factor": d_ratio,
            "temp_factor": torch.clamp(temp_factor, min=0.0),
            "combined": torch.clamp(nu_ratio * E_ratio * d_ratio * temp_factor, min=0.0),
        }
        components["sigma_y"] = torch.sqrt(components["combined"]) * self.sigma_y0

        return components

    def get_derivation_chain(self) -> str:
        """Return full derivation chain text."""
        return f"""Eq.22 Derivation Chain -- {self.params.__class__.__name__}:

sigma_y(T) = sqrt(A * B * C * D) * sigma_y(T_ref)

where:
  A = (1+nu_ref)/(1+nu) = (1+{self.params.nu0})/(1+{self.params.nu})
  B = E(T)/E_ref   (temperature-dependent Young's modulus ratio)
  C = d_ref/d(T)   (Hall-Petch grain refinement factor)
  D = 1-(T-T_ref)/(Tm-T_ref)  (thermal softening factor)

Parameter values:
  Tm     = {self.params.Tm_K} K
  T_ref  = {self.params.T0_K} K
  E_ref  = {self.params.E0_GPa} GPa
  sigma_y(T_ref) = {self.params.sigma_y0_MPa} MPa
  d_ref  = {self.params.d0_um} um
  nu ~ {self.params.nu}
"""


def compute_eq22_prediction(
    T: np.ndarray | float | torch.Tensor,
    E: np.ndarray | float | torch.Tensor | None = None,
    d: np.ndarray | float | torch.Tensor | None = None,
    params: MaterialParameters | None = None,
) -> np.ndarray:
    """
    便捷函数：使用numpy接口计算Eq.22预测值（无需构建Module）。

    参数和返回值均为numpy数组或标量。
    """
    if params is None:
        params = MaterialParameters()

    is_numpy_input = isinstance(T, (np.ndarray, float, int))

    model = Equation22(params).eval()
    with torch.no_grad():
        result = model(T, E=E, d=d)

    if is_numpy_input:
        return result.cpu().numpy()
    return result
