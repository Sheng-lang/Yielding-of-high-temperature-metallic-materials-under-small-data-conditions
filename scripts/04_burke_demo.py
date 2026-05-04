"""
4_Burke插值演示 — 验证HEA晶粒长大插值逻辑

展示:
- 从有限温度点插值补全全温度范围的晶粒尺寸
- Burke方程拟合过程
- 插值结果可视化
"""

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.data.loader import DataLoader
from src.data.burke import BurkeGrainGrowthInterpolator, interpolate_hea_grain_size


def main():
    print("=" * 60)
    print("Burke Grain Growth Interpolation Demo")
    print("=" * 60)

    config = {
        "data": {
            "all_materials": "data/all_materials.csv",
            "materials_meta": "data/materials_meta.csv",
            "primary_material_id": 5,
        },
        "primary_material": {"d0_um": 0.50},
        "burke": {"n_exponent": 4},
    }

    loader = DataLoader(config)
    primary = loader.primary_df.copy()

    print(f"\nPrimary material: Fe41Mn25Ni24Co8Cr2 ({len(primary)} data points)")
    print(f"\nOriginal grain size data:")
    for _, row in primary.iterrows():
        d_str = f"{row['d_effective_um']:.3f}" if pd.notna(row["d_effective_um"]) else "NaN"
        note = row.get("note", "") or ""
        print(f"  T={row['T_K']:7.1f}K | d_eff={d_str:>8s} μm | {note}")

    # Burke插值
    all_T, interp_d = interpolate_hea_grain_size(
        primary,
        d0=0.50,
        n_exp=4,
        t_hours=1.0,
    )

    print(f"\nAfter Burke interpolation:")
    for T, d_int in zip(all_T, interp_d):
        print(f"  T={T:7.1f}K → d={d_int:.4f} μm")

    # 绘图
    fig, ax = plt.subplots(figsize=(9, 5))

    # 原始实测点
    has_d = primary["d_effective_um"].notna()
    ax.scatter(
        primary.loc[has_d, "T_K"],
        primary.loc[has_d, "d_effective_um"],
        s=100, c="red", marker="o", label="Measured", zorder=5,
        edgecolors="black", linewidths=1,
    )
    
    # 缺失点（原为NaN）
    ax.scatter(
        primary.loc[~has_d, "T_K"],
        primary.loc[~has_d, "d_effective_um"].fillna(0.5),
        s=60, c="gray", marker="x", label="Missing (original)", zorder=4,
    )

    # 插值曲线
    sort_idx = np.argsort(all_T)
    ax.plot(all_T[sort_idx], interp_d[sort_idx], "b-", linewidth=2.5, 
            label="Burke Interpolation")
    ax.scatter(all_T, interp_d, s=30, c="blue", alpha=0.5, zorder=3)

    ax.set_xlabel("Temperature T (K)", fontsize=12)
    ax.set_ylabel("Effective Grain Size d (μm)", fontsize=12)
    ax.set_title("Grain Size Interpolation via Burke Equation\nFe41Mn25Ni24Co8Cr2 HEA",
                 fontsize=13)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = PROJECT_ROOT / "outputs" / "figures" / "burke_interpolation_demo.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nPlot saved to: {save_path}")


if __name__ == "__main__":
    main()
