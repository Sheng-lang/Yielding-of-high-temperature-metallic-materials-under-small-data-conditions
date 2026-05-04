"""
SHAP可解释性分析

对训练好的ANN进行SHAP (SHapley Additive exPlanations) 分析，
揭示各输入特征对屈服强度预测的贡献度。

支持:
- Summary plot (特征重要性排序)
- Dependence plot (单个特征的边际效应)
- Force plot (单样本解释)
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Dict

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class SHAPAnalyzer:
    """
    SHAP分析封装类
    """

    def __init__(
        self,
        model,
        feature_names: list = None,
        output_dir: str = "outputs/figures",
    ):
        """
        参数:
            model: 可调用对象，接受numpy数组输入并返回预测
            feature_names: 特征名列表 ["T", "E", "d"]
        """
        if not SHAP_AVAILABLE:
            raise ImportError("shap package is required. Install with: pip install shap")

        self.model = model
        self.feature_names = feature_names or ["T (K)", "E (GPa)", "d (μm)"]
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.explainer = None
        self.shap_values = None
        self.X_background = None

    def explain(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        method: str = "deep",       # deep / gradient / permutation
        nsamples: str = "auto",
        verbose: bool = True,
    ) -> Dict:
        """
        执行完整的SHAP分析流程。

        返回包含各种结果的字典
        """
        results = {}

        # 创建explainer
        if method == "deep":
            self.explainer = shap.DeepExplainer(self.model, X_train[:min(32, len(X_train))])
        elif method == "gradient":
            self.explainer = shap.GradientExplainer(self.model, X_train[:min(32, len(X_train))])
        elif method == "permutation":
            self.explainer = shap.PermutationExplainer(self.model.predict, X_train)
        else:
            self.explainer = shap.KernelExplainer(self.model.predict, X_train[:min(32, len(X_train))])

        # 计算SHAP值
        if verbose:
            print("  Computing SHAP values...")
        try:
            if isinstance(self.explainer, (shap.DeepExplainer, shap.GradientExplainer)):
                self.shap_values = self.explainer.shap_values(X_test)
            else:
                self.shap_values = self.explainer.shap_values(X_test)
        except Exception as e:
            print(f"  SHAP computation error: {e}, falling back to KernelExplainer")
            fallback = shap.KernelExplainer(
                lambda x: np.array([self.model(xi) for xi in x]),
                X_train[:min(16, len(X_train))]
            )
            self.shap_values = fallback.shap_values(X_test, nsamples=nsamples)

        self.X_test = X_test
        results["shap_values"] = self.shap_values
        results["feature_importance"] = self.compute_feature_importance()

        return results

    def compute_feature_importance(self) -> Dict[str, float]:
        """基于|SHAP value|均值计算全局特征重要性"""
        if self.shap_values is None:
            return {}
        
        # 处理不同的shap_values格式
        sv = np.array(self.shap_values)
        if sv.ndim == 3:
            sv = sv.squeeze()  # (N_samples, N_features)

        mean_abs = np.mean(np.abs(sv), axis=0)
        importance = {name: float(val) for name, val in zip(self.feature_names, mean_abs)}
        return importance

    def plot_summary(self, filename: str = "shap_summary.png") -> str:
        """绘制SHAP summary beeswarm图"""
        if self.shap_values is None:
            return ""

        fig = plt.figure(figsize=(8, 5))
        shap.summary_plot(self.shap_values, self.X_test,
                          feature_names=self.feature_names, show=False, max_display=len(self.feature_names))
        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def plot_dependence(
        self,
        feature_idx: int = 0,
        filename: str = "shap_dependence.png",
    ) -> str:
        """单特征依赖图"""
        if self.shap_values is None or self.X_test is None:
            return ""
        
        fig = plt.figure(figsize=(7, 5))
        shap.dependence_plot(feature_idx, self.shap_values, self.X_test,
                             feature_names=self.feature_names, show=False)
        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def plot_waterfall(
        self,
        sample_idx: int = 0,
        filename: str = "shap_waterfall.png",
    ) -> str:
        """单样本waterfall解释图"""
        if self.shap_values is None or self.X_test is None:
            return ""

        try:
            expected_value = self.explainer.expected_value
            if isinstance(expected_value, (list, np.ndarray)):
                expected_value = expected_value[0]
        except AttributeError:
            expected_value = np.mean([self.model(x) for x in self.X_test])

        fig = plt.figure(figsize=(8, 5))
        shap.waterfall_plot(
            shap.Explanation(
                values=self.shap_values[sample_idx],
                base_values=expected_value,
                data=self.X_test[sample_idx],
                feature_names=self.feature_names,
            ),
            show=False,
        )
        plt.title(f"Sample #{sample_idx} Explanation")
        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return str(path)
