"""
评估指标计算

支持的指标:
- RMSE (Root Mean Square Error)
- MAE (Mean Absolute Error)
- R2 (Coefficient of Determination)
- MAPE (Mean Absolute Percentage Error)
- 置信区间估计
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Optional, Tuple
from scipy import stats


class MetricsCalculator:
    """
    统一指标计算器
    """

    def compute_all(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        confidence: float = 0.95,
    ) -> Dict[str, float]:
        """
        计算所有指标。

        返回dict包含 RMSE, MAE, R2, MAPE, 以及可选置信区间信息。
        """
        y_true = np.asarray(y_true).flatten()
        y_pred = np.asarray(y_pred).flatten()

        result = {
            "RMSE": self.rmse(y_true, y_pred),
            "MAE": self.mae(y_true, y_pred),
            "R2": self.r2(y_true, y_pred),
            "MAPE": self.mape(y_true, y_pred),
            "n_samples": len(y_true),
            "mean_residual": float(np.mean(y_pred - y_true)),
            "std_residual": float(np.std(y_pred - y_true)),
        }

        # 置信区间（基于bootstrap）
        ci_low, ci_high = self.bootstrap_confidence_interval(y_true, y_pred, alpha=1-confidence)
        result["CI_lower"] = ci_low
        result["CI_upper"] = ci_high

        return result

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean(np.abs(y_true - y_pred)))

    @staticmethod
    def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot == 0:
            return 0.0
        return float(1.0 - ss_res / ss_tot)

    @staticmethod
    def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        nonzero = np.abs(y_true) > 1e-8
        if not nonzero.any():
            return float("inf")
        return float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100.0)

    @staticmethod
    def bootstrap_confidence_interval(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        n_bootstrap: int = 1000,
        alpha: float = 0.05,
    ) -> Tuple[float, float]:
        """Bootstrap法计算RMSE置信区间"""
        rng = np.random.RandomState(42)
        n = len(y_true)
        rmses = []

        for _ in range(n_bootstrap):
            idx = rng.randint(0, n, size=n)
            rmse = np.sqrt(np.mean((y_true[idx] - y_pred[idx]) ** 2))
            rmses.append(rmse)

        lower = float(np.percentile(rmses, 100 * alpha / 2))
        upper = float(np.percentile(rmses, 100 * (1 - alpha / 2)))
        return lower, upper


def compare_models(results_dict: Dict[str, Dict]) -> str:
    """生成多模型对比表格文本"""
    lines = ["\n" + "=" * 70]
    lines.append(f"{'Model':<25s} {'RMSE':>8s} {'MAE':>8s} {'R2':>8s} {'MAPE%':>8s}")
    lines.append("-" * 70)

    for name, res in results_dict.items():
        rmse = res.get("RMSE", float("nan"))
        mae = res.get("MAE", float("nan"))
        r2 = res.get("R2", float("nan"))
        mape = res.get("MAPE", float("nan"))
        lines.append(f"{name:<25s} {rmse:>8.2f} {mae:>8.2f} {r2:>8.4f} {mape:>8.2f}")

    lines.append("=" * 70 + "\n")
    return "\n".join(lines)
