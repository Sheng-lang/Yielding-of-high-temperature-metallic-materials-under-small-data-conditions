"""
数据预处理管道

功能:
- 缺失值处理（晶粒尺寸Burke插值补全）
- 特征归一化/标准化
- 异常值检测与处理
- 数据集划分（支持分层抽样）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, List
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from .burke import BurkeGrainGrowthInterpolator, interpolate_hea_grain_size


class DataPreprocessor:
    """
    数据预处理管道，串联缺失值填补、归一化和划分步骤。
    """

    def __init__(self, config: dict):
        self.config = config
        self.burke_config = config.get("burke", {})
        self.primary_cfg = config.get("primary_material", {})

        self._scaler: Optional[StandardScaler] = None
        self._is_fitted: bool = False

    def preprocess_primary(
        self,
        df: pd.DataFrame,
        fit_scaler: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        完整预处理主材料数据。

        步骤:
        1. Burke插值补全缺失晶格尺寸
        2. 特征标准化
        3. 提取目标值

        返回:
            X_normalized (n, 3): [T_norm, E_norm, d_norm]
            y (n,): 实验屈服强度
            metadata: 包含插值信息等
        """
        d0 = self.primary_cfg.get("d0_um", 0.50)
        n_exp = self.burke_config.get("n_exponent", 4)
        t_hrs = self.burke_config.get("time_hours", 1.0)

        # Step 1: Burke插值
        df_processed = df.copy()
        all_T, interp_d = interpolate_hea_grain_size(df, d0=d0, n_exp=n_exp, t_hours=t_hrs)
        df_processed["d_interpolated"] = interp_d

        # 优先使用实测d_effective，否则使用插值值
        mask_missing = df_processed["d_effective_um"].isna()
        df_processed.loc[mask_missing, "d_effective_um"] = interp_d[mask_missing]

        # 最终回退：如果还有NaN，用d_ref或d0
        still_nan = df_processed["d_effective_um"].isna()
        if still_nan.any():
            df_processed.loc[still_nan, "d_effective_um"] = df_processed.loc[
                still_nan, "d_ref_um"
            ].fillna(d0)

        # Step 2: 提取特征和目标
        X = df_processed[["T_K", "E_GPa", "d_effective_um"]].values.astype(np.float64)
        y = df_processed["yield_exp_MPa"].values.astype(np.float64)

        # Step 3: 标准化
        if fit_scaler:
            self._scaler = StandardScaler()
            X_scaled = self._scaler.fit_transform(X)
            self._is_fitted = True
        elif self._scaler is not None:
            X_scaled = self._scaler.transform(X)
        else:
            X_scaled = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

        metadata = {
            "n_interpolated": int(mask_missing.sum()),
            "interpolated_indices": np.where(mask_missing)[0].tolist(),
            "scaler_mean": self._scaler.mean_.tolist() if self._scaler else None,
            "scaler_scale": self._scaler.scale_.tolist() if self._scaler else None,
            "original_T": all_T.tolist(),
            "interpolated_d": interp_d.tolist(),
        }

        return X_scaled, y, metadata

    def transform_new(self, X_raw: np.ndarray) -> np.ndarray:
        """对新数据应用相同的标准化变换"""
        if not self._is_fitted:
            raise RuntimeError("Preprocessor not fitted yet. Call preprocess_primary first.")
        return self._scaler.transform(X_raw)

    def inverse_transform_features(self, X_scaled: np.ndarray) -> np.ndarray:
        """反标准化特征"""
        if not self._is_fitted:
            raise RuntimeError("Preprocessor not fitted.")
        return self._scaler.inverse_transform(X_scaled)

    @property
    def scaler(self):
        return self._scaler
