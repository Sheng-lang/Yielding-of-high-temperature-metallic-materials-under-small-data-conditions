"""
3_Eq.22物理模型演示 — 独立验证Eq.22耦合模型的预测能力

展示:
- Eq.22公式推导链
- 温度扫描预测曲线
- 参数敏感性分析
- 与实验数据对比
"""

import sys
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.physics.equation22 import Equation22, MaterialParameters, compute_eq22_prediction
from src.physics.sensitivity import SensitivityAnalyzer


def main():
    print("=" * 60)
    print("Eq.22 Physics Model Demonstration")
    print("=" * 60)

    # 主材料参数 (Fe41Mn25Ni24Co8Cr2)
    params = MaterialParameters(
        Tm_K=1553,
        T0_K=298,
        E0_GPa=80.9,
        sigma_y0_MPa=940,
        d0_um=0.50,
        nu=0.30,
    )

    model = Equation22(params)
    
    # 打印推导链
    print(model.get_derivation_chain())

    # 温度扫描
    print("\n--- Temperature Sweep ---")
    T_range = np.linspace(298, 1273, 20)
    E_values = np.array([80.9, 77.8, 75.3, 72.8, 70.3, 65.0, 50.0, 45.1, 40.2, 39.1,
                          39.1, 39.1, 39.1, 39.1, 39.1, 39.1, 39.1, 39.1, 39.1, 39.1])
    d_values = np.full_like(T_range, 0.50)
    d_values[-3:] = [2.623, 2.099, 1.851]  # 高温区晶粒长大
    
    predictions = compute_eq22_prediction(T_range, E=E_values[:len(T_range)], d=d_values)

    for T, pred in zip(T_range, predictions):
        marker = " *" if T > 873 else ""
        print(f"  T={T:7.1f}K → σ_y={pred:7.1f} MPa{marker}")
    
    # 敏感性分析
    print("\n--- Sensitivity Analysis ---")
    analyzer = SensitivityAnalyzer(params)
    
    # 单因素
    for pname in ["T", "E", "d"]:
        res = analyzer.single_parameter_sensitivity(pname, n_points=30)
        base_idx = int(len(res.values) // 2)
        sens_val = res.sensitivity_coefficients[base_idx] if len(res.sensitivity_coefficients) > base_idx else float('nan')
        print(f"  {pname}: dσ/d({pname}) sensitivity at base ≈ {sens_val:.4f}")

    # 完整报告（保存图表）
    report = analyzer.full_sensitivity_report(
        save_path=str(PROJECT_ROOT / "outputs" / "figures" / "eq22_sensitivity_demo.png"),
    )
    
    print(f"\nSensitivity plots saved to: outputs/figures/eq22_sensitivity_demo.png")


if __name__ == "__main__":
    main()
