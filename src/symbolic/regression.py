"""
符号回归 — 从ANN黑盒提取白盒公式

使用遗传规划 (Genetic Programming) 搜索最优封闭形式数学表达式，
使表达式拟合ANN的响应面。

工具: gplearn库
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

try:
    from gplearn.genetic import SymbolicRegressor as GPSymbolicRegressor
    GPLEARN_AVAILABLE = True
except ImportError:
    GPLEARN_AVAILABLE = False


@dataclass
class SymbolicResult:
    """符号回归结果"""
    expression: str           # 最优表达式字符串
    program: object           # gplearn程序对象（如可用）
    score: float              # R²分数
    depth: int                # 表达式深度
    predictions: np.ndarray   # 预测值
    coefficients: dict = None # 提取的系数（如有）


class SymbolicRegressor:
    """
    基于遗传规划的符号回归包装类

    工作流:
    1. 在ANN响应面上均匀采样大量点 (X_ann, y_ann)
    2. 用GP搜索最优解析表达式 y = f(T, E, d)
    3. 返回白盒公式和评估指标
    """

    def __init__(self, config: dict):
        self.config = config
        sr_cfg = config.get("symbolic_regression", {})
        
        self.population_size = sr_cfg.get("population_size", 5000)
        self.generations = sr_cfg.get("generations", 20)
        self.tournament_size = sr_cfg.get("tournament_size", 10)
        self.const_range = tuple(sr_cfg.get("const_range", [-10, 10]))
        self.p_crossover = sr_cfg.get("p_crossover", 0.8)
        self.p_subtree_mutation = sr_cfg.get("p_subtree_mutation", 0.05)
        self.p_point_mutation = sr_cfg.get("p_point_mutation", 0.05)
        self.p_hoist_mutation = sr_cfg.get("p_hoist_mutation", 0.01)
        self.max_depth = sr_cfg.get("max_depth", 6)
        self.parsimony_coefficient = sr_cfg.get("parsimony_coefficient", 0.001)

        # 解析函数集
        func_set_names = sr_cfg.get(
            "function_set",
            ["add", "sub", "mul", "div", "sqrt", "log", "abs", "neg"]
        )
        self.function_set = self._parse_function_set(func_set_names)

        self._fitted = False
        self._model = None
        self._feature_names = ["T_norm", "E_norm", "d_norm"]

    def _parse_function_set(self, names: List[str]) -> list:
        """gplearn accepts function names as strings directly."""
        # gplearn function_set accepts string names: 'add', 'sub', 'mul', 'div', etc.
        valid = {"add", "sub", "mul", "div", "sqrt", "log", "abs", "neg",
                 "sin", "cos", "tan", "exp", "inv", "max", "min"}
        return [n for n in names if n in valid]

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        verbose: int = 1,
    ) -> SymbolicResult:
        """
        执行符号回归，寻找最优解析表达式。
        
        参数:
            X: 特征矩阵 (N, 3)，归一化后的 [T, E, d]
            y: 目标值 (N,)，来自ANN预测或实验值
        """
        if not GPLEARN_AVAILABLE:
            raise ImportError(
                "gplearn is required for symbolic regression. "
                "Install with: pip install gplearn"
            )

        model = GPSymbolicRegressor(
            population_size=self.population_size,
            generations=self.generations,
            tournament_size=self.tournament_size,
            const_range=self.const_range,
            p_crossover=self.p_crossover,
            p_subtree_mutation=self.p_subtree_mutation,
            p_point_mutation=self.p_point_mutation,
            p_hoist_mutation=self.p_hoist_mutation,
            init_depth=(2, self.max_depth),
            parsimony_coefficient=self.parsimony_coefficient,
            function_set=self.function_set,
            metric="mse",
            verbose=verbose,
            random_state=42,
            n_jobs=1,
        )

        model.fit(X, y)

        self._model = model
        self._fitted = True

        predictions = model.predict(X)
        score = model.score_(X, y) if hasattr(model, 'score_') else float(model.score(X, y))

        expr_str = self._extract_expression(model)

        result = SymbolicResult(
            expression=expr_str,
            program=model,
            score=float(score),
            depth=len(str(model._program).split()) if hasattr(model, '_program') else 0,
            predictions=predictions,
        )

        return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        """用学到的公式做预测"""
        if not self._fitted:
            raise RuntimeError("Model not fitted yet.")
        return self._model.predict(X)

    def _extract_expression(self, model) -> str:
        """从gplearn模型中提取可读的表达式字符串"""
        try:
            if hasattr(model, "_program"):
                return str(model._program)
            elif hasattr(model, "__str__"):
                return str(model)
            else:
                return "y = f(T, E, d) [expression extraction failed]"
        except Exception:
            return "y = f(T, E, d) [expression extraction failed]"

    def get_formula_with_original_features(
        self,
        feature_stats: dict,
    ) -> str:
        """
        将归一化空间中的公式转换回原始特征空间的公式描述。
        
        这是一个近似映射说明，因为GP表达式的精确逆变换很复杂。
        """
        if not self._fitted:
            return ""

        base_expr = self._extract_expression(self._model)

        T_mean = feature_stats.get("T_K", {}).get("mean", 0)
        T_std = feature_stats.get("T_K", {}).get("std", 1)
        E_mean = feature_stats.get("E_GPa", {}).get("mean", 0)
        E_std = feature_stats.get("E_GPa", {}).get("std", 1)
        d_mean = feature_stats.get("d_effective_um", {}).get("mean", 0)
        d_std = feature_stats.get("d_effective_um", {}).get("std", 1)

        desc = f"""
=== 符号回归结果 ===

归一化空间公式:
  y_hat = {base_expr}

其中:
  T_norm = (T - {T_mean:.2f}) / {T_std:.2f}
  E_norm = (E - {E_mean:.2f}) / {E_std:.2f}
  d_norm = (d - {d_mean:.4f}) / {d_std:.4f}
  y_hat = σ_y_pred (MPa)

R² Score: {self.score if hasattr(self, 'score') else 'N/A'}
"""
        return desc
