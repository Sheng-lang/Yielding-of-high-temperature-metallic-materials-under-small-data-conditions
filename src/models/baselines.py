"""
基线对比模型

包含:
- Random Forest
- Support Vector Regression (SVR)
- Gradient Boosting
- Standard MLP (无物理约束)
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


class BaselineModels:
    """
    基线模型集合，统一接口训练和评估。
    """

    def __init__(self, config: dict):
        self.config = config
        baselines_cfg = config.get("baselines", {})
        ann_cfg = baselines_cfg.get("standard_ann", {})

        self.models: Dict[str, object] = {}

        # Random Forest
        rf_params = baselines_cfg.get("random_forest", {})
        self.models["RandomForest"] = Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestRegressor(**rf_params)),
        ])

        # SVR
        svr_params = baselines_cfg.get("svr", {})
        self.models["SVR"] = Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVR(**svr_params)),
        ])

        # Gradient Boosting
        gb_params = baselines_cfg.get("gradient_boosting", {})
        self.models["GradientBoosting"] = Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(**gb_params)),
        ])

        # Standard MLP
        mlp_hidden = ann_cfg.get("hidden_dims", [128, 64, 32])
        self.models["StandardMLP"] = Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(
                hidden_layer_sizes=tuple(mlp_hidden),
                max_iter=int(ann_cfg.get("epochs", 500)),
                learning_rate_init=float(ann_cfg.get("lr", 1e-3)),
                early_stopping=False,
                random_state=42,
            )),
        ])

        self.fitted_models: Dict[str, object] = {}
        self.results: Dict[str, Dict] = {}

    def fit_all(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        verbose: bool = True,
    ) -> Dict[str, Dict]:
        """
        训练所有基线模型并在测试集评估。
        """
        from ..evaluation.metrics import MetricsCalculator
        metrics_calc = MetricsCalculator()

        for name, pipeline in self.models.items():
            try:
                pipeline.fit(X_train, y_train)
                self.fitted_models[name] = pipeline
                y_pred = pipeline.predict(X_test)

                metrics = metrics_calc.compute_all(y_test, y_pred)
                metrics["predictions"] = y_pred
                self.results[name] = metrics

                if verbose:
                    print(f"  [{name}] RMSE={metrics['RMSE']:.2f}, "
                          f"MAE={metrics['MAE']:.2f}, R2={metrics['R2']:.4f}")
            except Exception as e:
                print(f"  [{name}] Error: {e}")
                self.results[name] = {"error": str(e)}

        return self.results

    def get_predictions(self, name: str) -> Optional[np.ndarray]:
        """获取指定模型的预测结果"""
        if name in self.results:
            return self.results[name].get("predictions")
        return None

    def summary_table(self) -> str:
        """返回结果汇总表格"""
        lines = ["Baseline Model Comparison", "=" * 60]
        lines.append(f"{'Model':<20s} {'RMSE':>8s} {'MAE':>8s} {'R2':>10s}")
        lines.append("-" * 60)

        for name, res in self.results.items():
            if "error" in res:
                lines.append(f"{name:<20s} ERROR: {res['error'][:30]}")
            else:
                lines.append(
                    f"{name:<20s} {res['RMSE']:>8.2f} "
                    f"{res['MAE']:>8.2f} {res['R2']:>10.4f}"
                )

        lines.append("=" * 60)
        return "\n".join(lines)
