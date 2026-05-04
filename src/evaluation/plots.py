"""
可视化绘图管理器

包含所有项目所需的标准图表：
1. 奇偶图 (Parity Plot) — 预测 vs 实验
2. 残差分布图
3. 温度-屈服强度曲线对比图 (ANN vs Eq.22 vs 实验数据)
4. ANN训练loss曲线
5. GAN训练loss曲线
6. 符号回归公式可视化
7. 烧蚀实验对比柱状图
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # 非交互后端
plt.rcParams["font.size"] = 11
plt.rcParams["figure.dpi"] = 150


class PlotManager:
    """
    统一图表管理器，所有输出保存到指定目录。
    """

    def __init__(self, output_dir: str = "outputs/figures", dpi: int = 300):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi

    def _save(self, fig, filename: str):
        path = self.output_dir / filename
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    # ========== 核心图表 ==========

    def parity_plot(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "Parity Plot",
        label: str = "Prediction",
        filename: str = "parity_plot.png",
        eq22_pred: Optional[np.ndarray] = None,
    ) -> str:
        """
        奇偶图：预测值 vs 实验值
        
        可选叠加Eq.22理论预测作为参考线。
        """
        fig, ax = plt.subplots(figsize=(7, 6))

        ax.scatter(y_true, y_pred, alpha=0.7, s=50, label=label, edgecolors="k", linewidths=0.5)
        
        # 对角理想线
        lim_min = min(y_true.min(), y_pred.min()) * 0.9
        lim_max = max(y_true.max(), y_pred.max()) * 1.1
        ax.plot([lim_min, lim_max], [lim_min, lim_max], "r--", linewidth=1.5, label="Ideal (y=x)")

        # Eq.22参考（如果提供）
        if eq22_pred is not None:
            ax.scatter(y_true, eq22_pred, alpha=0.5, s=40, marker="^",
                       c="orange", label="Eq.22 Theory", edgecolors="none")

        ax.set_xlabel("Experimental σ_y (MPa)")
        ax.set_ylabel("Predicted σ_y (MPa)")
        ax.set_title(title)
        ax.legend(loc="upper left", framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(lim_min, lim_max)
        ax.set_ylim(lim_min, lim_max)

        return self._save(fig, filename)

    def residual_plot(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "Residual Distribution",
        filename: str = "residual_plot.png",
    ) -> str:
        """残差分析图（含直方图和Q-Q图）"""
        residuals = y_pred - y_true

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        # 左：残差 vs 预测值
        ax = axes[0]
        ax.scatter(y_pred, residuals, alpha=0.6, edgecolors="k", linewidths=0.3)
        ax.axhline(y=0, color="r", linestyle="--", linewidth=1)
        ax.set_xlabel("Predicted σ_y (MPa)")
        ax.set_ylabel("Residual (Pred - Exp) (MPa)")
        ax.set_title("Residuals vs Predicted")
        ax.grid(True, alpha=0.3)

        # 右：残差分布直方图
        ax = axes[1]
        ax.hist(residuals, bins=min(20, len(residuals)//2+1), 
                color="steelblue", edgecolor="white", alpha=0.75)
        ax.axvline(x=0, color="r", linestyle="--", linewidth=1)
        ax.set_xlabel("Residual (MPa)")
        ax.set_ylabel("Count")
        ax.set_title("Residual Distribution")
        ax.grid(True, alpha=0.3, axis="y")

        fig.suptitle(title, fontsize=13, fontweight="bold")
        plt.tight_layout()
        return self._save(fig, filename)

    def temperature_yield_curve(
        self,
        T_exp: np.ndarray,
        sigma_exp: np.ndarray,
        T_pred: Optional[np.ndarray] = None,
        sigma_pred: Optional[np.ndarray] = None,
        T_eq22: Optional[np.ndarray] = None,
        sigma_eq22: Optional[np.ndarray] = None,
        material_name: str = "",
        filename: str = "temp_yield_curve.png",
    ) -> str:
        """
        温度-屈服强度曲线对比图
        
        同时展示：实验点、ANN预测曲线、Eq.22理论曲线
        """
        fig, ax = plt.subplots(figsize=(9, 6))

        # 实验数据点
        ax.scatter(T_exp, sigma_exp, s=80, c="black", marker="o",
                   zorder=5, label="Experiment", edgecolors="white", linewidths=1)

        # ANN预测
        if T_pred is not None and sigma_pred is not None:
            sort_idx = np.argsort(T_pred)
            ax.plot(T_pred[sort_idx], sigma_pred[sort_idx], "b-",
                    linewidth=2.5, label="Physics-ANN Prediction")

        # Eq.22理论
        if T_eq22 is not None and sigma_eq22 is not None:
            sort_idx = np.argsort(T_eq22)
            ax.plot(T_eq22[sort_idx], sigma_eq22[sort_idx], "r--",
                    linewidth=2, alpha=0.7, label="Eq.22 Theory")

        ax.set_xlabel("Temperature T (K)", fontsize=12)
        ax.set_ylabel("Yield Strength σ_y (MPa)", fontsize=12)
        ax.set_title(f"Temperature-Dependent Yield Strength — {material_name}", fontsize=13)
        ax.legend(loc="upper right", framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        # 反转Y轴方向（高温强度低在下）
        ax.invert_yaxis()

        return self._save(fig, filename)

    def training_history_plot(
        self,
        history: Dict[str, List[float]],
        title: str = "Training History",
        filename: str = "training_history.png",
    ) -> str:
        """ANN训练loss曲线"""
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(history.get("train_loss", []), label="Training Loss", linewidth=1.5)
        ax.plot(history.get("val_loss", []), label="Validation Loss", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE)")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return self._save(fig, filename)

    def ablation_comparison_bar(
        self,
        results: Dict[str, Dict[str, float]],
        metric: str = "RMSE",
        filename: str = "ablation_comparison.png",
    ) -> str:
        """
        烧蚀实验对比柱状图
        
        展示不同配置变体的指定指标对比。
        """
        names = list(results.keys())
        values = [results[n].get(metric, 0) for n in names]

        fig, ax = plt.subplots(figsize=(10, 5))
        colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(names)))

        bars = ax.bar(range(len(names)), values, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_ylabel(f"{metric} ({'MPa' if metric in ['RMSE', 'MAE'] else ''})")
        ax.set_title(f"Ablation Study — {metric} Comparison")
        ax.grid(True, alpha=0.3, axis="y")

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01*max(values),
                    f"{val:.1f}", ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        return self._save(fig, filename)

    def sensitivity_heatmap(
        self,
        param1_name: str,
        param1_vals: np.ndarray,
        param2_name: str,
        param2_vals: np.ndarray,
        z_values: np.ndarray,
        filename: str = "sensitivity_heatmap.png",
    ) -> str:
        """双参数敏感性热力图"""
        fig, ax = plt.subplots(figsize=(8, 6.5))
        im = ax.contourf(param1_vals, param2_vals, z_values.T, levels=30, cmap="coolwarm")
        ax.set_xlabel(param1_name)
        ax.set_ylabel(param2_name)
        ax.set_title(f"Yield Sensitivity: {param1_name} x {param2_name}")
        plt.colorbar(im, ax=ax, label="Yield (MPa)")
        return self._save(fig, filename)

    def multi_model_comparison_plot(
        self,
        y_true: np.ndarray,
        predictions_dict: Dict[str, np.ndarray],
        filename: str = "multi_model_comparison.png",
    ) -> str:
        """多模型奇偶图对比（子图网格）"""
        n_models = len(predictions_dict)
        ncols = min(3, n_models)
        nrows = (n_models + ncols - 1) // ncols

        fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4.5*nrows))
        if n_models == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for idx, (name, pred) in enumerate(predictions_dict.items()):
            ax = axes[idx]
            ax.scatter(y_true, pred, alpha=0.65, s=35, edgecolors="k", linewidths=0.3)

            lo = min(y_true.min(), pred.min()) * 0.9
            hi = max(y_true.max(), pred.max()) * 1.1
            ax.plot([lo, hi], [lo, hi], "r--", linewidth=1)
            
            r2 = 1 - np.sum((y_true - pred)**2) / np.sum((y_true - np.mean(y_true))**2)
            ax.text(0.05, 0.95, f"R²={r2:.4f}", transform=ax.transAxes,
                    verticalalignment="top", fontsize=10,
                    bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
            
            ax.set_xlabel("Exp σ_y (MPa)" if idx >= n_models - ncols else "")
            ax.set_ylabel("Pred σ_y (MPa)" if idx % ncols == 0 else "")
            ax.set_title(name, fontweight="bold")
            ax.grid(True, alpha=0.3)

        # 隐藏多余子图
        for idx in range(n_models, len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        return self._save(fig, filename)
