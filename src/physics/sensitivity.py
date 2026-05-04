"""
Eq.22 参数敏感性分析工具

支持对各个物理参数进行单因素/双因素敏感性扫描，
用于理解模型行为和验证ANN学习结果的合理性。
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from .equation22 import Equation22, compute_eq22_prediction, MaterialParameters


@dataclass
class SensitivityResult:
    """敏感性分析结果容器"""
    param_name: str
    base_value: float
    variation_range: Tuple[float, float]
    values: np.ndarray
    predictions: np.ndarray
    sensitivity_coefficients: np.ndarray = None  # 归一化敏感系数 d(lnσ)/d(lnx)


class SensitivityAnalyzer:
    """
    Eq.22参数敏感性分析器

    支持的分析类型：
    1. 单因素敏感性分析 — 固定其他参数，扫描一个参数
    2. 双因素交互效应 — 同时变化两个参数，生成热力图
    3. 全局敏感性分析 — 计算各参数对输出的方差贡献
    """

    def __init__(self, params: MaterialParameters):
        self.params = params
        self.model = Equation22(params).eval()

    def single_parameter_sensitivity(
        self,
        param_name: str,
        n_points: int = 100,
        pct_range: float = 0.5,
        fixed_T: float = 298.0,
        fixed_E: Optional[float] = None,
        fixed_d: Optional[float] = None,
    ) -> SensitivityResult:
        """
        单因素敏感性扫描。

        参数:
            param_name: 要扫描的参数名 ('T', 'E', 'd')
            n_points: 扫描点数
            pct_range: 变化范围百分比（相对于基础值的±pct_range）
            fixed_T/E/d: 其他固定参数值

        返回:
            SensitivityResult对象
        """
        base_values = {"T": fixed_T or self.params.T0_K,
                       "E": fixed_E or self.params.E0_GPa,
                       "d": fixed_d or self.params.d0_um}

        base = base_values[param_name]
        low = max(base * (1 - pct_range), 1e-6 if param_name == "d" else 1.0)
        high = base * (1 + pct_range)

        values = np.linspace(low, high, n_points)

        predictions_list = []
        for v in values:
            kwargs = {
                "T": v if param_name == "T" else torch.tensor(fixed_T or self.params.T0_K),
                "E": v if param_name == "E" else torch.tensor(fixed_E or self.params.E0_GPa),
                "d": v if param_name == "d" else torch.tensor(fixed_d or self.params.d0_um),
            }
            with torch.no_grad():
                pred = self.model(**kwargs)
                predictions_list.append(pred.item())

        predictions = np.array(predictions_list)

        # 计算归一化敏感系数 (对数导数)
        if len(values) > 1 and predictions[0] > 0:
            log_sigma = np.log(np.maximum(predictions, 1e-10))
            log_x = np.log(np.maximum(values, 1e-10))
            sens_coef = np.gradient(log_sigma, log_x)
        else:
            sens_coef = np.zeros_like(predictions)

        return SensitivityResult(
            param_name=param_name,
            base_value=base,
            variation_range=(low, high),
            values=values,
            predictions=predictions,
            sensitivity_coefficients=sens_coef,
        )

    def two_parameter_interaction(
        self,
        param1: str,
        param2: str,
        n_points: int = 50,
        pct_range: float = 0.5,
        fixed_values: dict = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        双因素交互效应分析。

        返回:
            grid1, grid2, predictions_grid (2D)
        """
        defaults = {"T": self.params.T0_K, "E": self.params.E0_GPa, "d": self.params.d0_um}
        if fixed_values:
            defaults.update(fixed_values)

        base1 = defaults[param1]
        base2 = defaults[param2]

        vals1 = np.linspace(
            max(base1 * (1 - pct_range), 1e-6 if param1 == "d" else 1.0),
            base1 * (1 + pct_range), n_points
        )
        vals2 = np.linspace(
            max(base2 * (1 - pct_range), 1e-6 if param2 == "d" else 1.0),
            base2 * (1 + pct_range), n_points
        )

        grid1, grid2 = np.meshgrid(vals1, vals2)
        predictions_grid = np.zeros((n_points, n_points))

        for i in range(n_points):
            for j in range(n_points):
                kwargs = dict(defaults)
                kwargs[param1] = grid1[i, j]
                kwargs[param2] = grid2[i, j]
                tensor_kwargs = {k: torch.tensor(v) for k, v in kwargs.items()}
                with torch.no_grad():
                    predictions_grid[i, j] = self.model(**tensor_kwargs).item()

        return grid1, grid2, predictions_grid

    def full_sensitivity_report(
        self,
        save_path: Optional[str] = None,
    ) -> Dict[str, SensitivityResult]:
        """
        生成完整的单因素敏感性报告（T、E、D三个参数），可选保存图表。
        """
        results = {}
        for pname in ["T", "E", "d"]:
            results[pname] = self.single_parameter_sensitivity(pname)

        if save_path:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            for idx, (pname, res) in enumerate(results.items()):
                ax = axes[idx]
                ax.plot(res.values, res.predictions, "b-", linewidth=2)
                ax.axvline(x=res.base_value, color="r", linestyle="--", label=f"Base={res.base_value:.1f}")
                ax.set_xlabel(self._param_label(pname))
                ax.set_ylabel("Yield (MPa)")
                ax.set_title(f"Sensitivity to {pname}")
                ax.legend()
                ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()

        return results

    @staticmethod
    def _param_label(name: str) -> str:
        labels = {"T": "Temperature T (K)", "E": "Young's Modulus E (GPa)", "d": "Grain Size d (μm)"}
        return labels.get(name, name)
