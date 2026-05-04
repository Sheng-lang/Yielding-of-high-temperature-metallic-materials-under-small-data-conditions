"""
数据加载器 — 加载和管理多材料文献实验数据

数据来源:
  - all_materials.csv: 各材料的温度-模量-晶粒-屈服强度实验数据
  - materials_meta.csv: 材料元信息（熔点、参考温度等）

主材料: Fe41Mn25Ni24Co8Cr2 (material_id=5)
辅助材料: Al, Ni, Sn, Ti600, 14YWT, Al6061_Al2O3, Mg_Al2O3
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, List, Tuple, Dict

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader as TorchDataLoader


class MaterialDataset(Dataset):
    """
    PyTorch Dataset封装，用于ANN/GAN训练。

    特征: [T_norm, E_norm, d_norm]  (归一化后)
    目标: yield_MPa (原始尺度或归一化)
    """

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        material_ids: Optional[np.ndarray] = None,
        normalize_targets: bool = False,
    ):
        self.features = torch.FloatTensor(features)
        self.material_ids = material_ids

        if normalize_targets:
            self.target_mean = targets.mean()
            self.target_std = targets.std() + 1e-8
            self.targets = torch.FloatTensor((targets - self.target_mean) / self.target_std)
            self._normalized = True
        else:
            self.target_mean = 0.0
            self.target_std = 1.0
            self.targets = torch.FloatTensor(targets)
            self._normalized = False

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        item = {"features": self.features[idx], "target": self.targets[idx]}
        if self.material_ids is not None:
            item["material_id"] = self.material_ids[idx]
        return item

    def denormalize(self, normalized_preds: np.ndarray) -> np.ndarray:
        """将归一化预测还原为原始尺度"""
        return normalized_preds * self.target_std + self.target_mean


class DataLoader:
    """
    统一数据加载与管理类。

    功能:
    - 从CSV加载数据
    - 按材料筛选/分组
    - 提供训练/验证/测试分割
    - 输出归一化后的特征矩阵
    """

    def __init__(self, config: dict):
        self.config = config
        data_cfg = config["data"]
        meta_cfg = config.get("primary_material", {})

        self.all_materials_path = Path(data_cfg["all_materials"])
        self.meta_path = Path(data_cfg["materials_meta"])
        self.primary_id = data_cfg.get("primary_material_id", 5)

        # 加载原始数据
        self.df_all = pd.read_csv(self.all_materials_path)
        self.df_meta = pd.read_csv(self.meta_path)

        # 归一化参数（将在fit时计算）
        self.feature_stats: Dict[str, Dict[str, float]] = {}

    @property
    def primary_df(self) -> pd.DataFrame:
        """获取主材料的数据子集"""
        return self.df_all[self.df_all["material_id"] == self.primary_id].copy()

    @property
    def auxiliary_dfs(self) -> Dict[int, pd.DataFrame]:
        """获取辅助材料数据字典"""
        aux_ids = self.df_all[self.df_all["material_id"] != self.primary_id]["material_id"].unique()
        return {int(mid): self.df_all[self.df_all["material_id"] == mid] for mid in aux_ids}

    def get_primary_params(self) -> Dict:
        """获取主材料的物理参数（来自meta表）"""
        row = self.df_meta[self.df_meta["material_id"] == self.primary_id].iloc[0]
        return {
            "name": row["material_name"],
            "Tm_K": float(row["Tm_K"]),
            "T0_K": float(row["T0_K"]),
        }

    def extract_features_and_target(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[List[str]] = None,
        target_col: str = "yield_exp_MPa",
        use_effective_d: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        从DataFrame提取特征X和目标y。

        特征默认: [T_K, E_GPa, d_effective_um]
        目标默认: yield_exp_MPa (实验屈服强度)
        """
        if feature_cols is None:
            d_col = "d_effective_um" if use_effective_d else "d_um"
            feature_cols = ["T_K", "E_GPa", d_col]

        X = df[feature_cols].values.astype(np.float64)
        y = df[target_col].values.astype(np.float64)

        # 处理NaN值：对于d列，用d_ref填充
        for i, col in enumerate(feature_cols):
            nan_mask = np.isnan(X[:, i])
            if nan_mask.any():
                ref_col = col.replace("effective_", "ref_") if "effective_" in col else col + "_ref"
                if ref_col in df.columns:
                    ref_vals = df[ref_col].values.astype(np.float64)
                    X[nan_mask, i] = ref_vals[nan_mask]

        return X, y

    def fit_normalizer(self, df: Optional[pd.DataFrame] = None):
        """基于指定数据集计算归一化统计量（mean/std）"""
        if df is None:
            df = self.primary_df

        X, _ = self.extract_features_and_target(df)
        feature_names = ["T_K", "E_GPa", "d_effective_um"]

        for i, name in enumerate(feature_names):
            col_data = X[:, i]
            self.feature_stats[name] = {
                "mean": float(col_data.mean()),
                "std": float(col_data.std()) + 1e-8,
                "min": float(col_data.min()),
                "max": float(col_data.max()),
            }

    def normalize(self, X: np.ndarray, method: str = "standard") -> np.ndarray:
        """归一化特征矩阵"""
        if method == "standard":
            names = ["T_K", "E_GPa", "d_effective_um"]
            X_norm = X.copy()
            for i, name in enumerate(names):
                if name in self.feature_stats:
                    s = self.feature_stats[name]
                    X_norm[:, i] = (X[:, i] - s["mean"]) / s["std"]
            return X_norm
        elif method == "minmax":
            names = ["T_K", "E_GPa", "d_effective_um"]
            X_norm = X.copy()
            for i, name in enumerate(names):
                if name in self.feature_stats:
                    s = self.feature_stats[name]
                    X_norm[:, i] = (X[:, i] - s["min"]) / (s["max"] - s["min"] + 1e-8)
            return X_norm
        else:
            raise ValueError(f"Unknown normalization method: {method}")

    def create_dataloaders(
        self,
        test_ratio: float = 0.2,
        val_ratio: float = 0.15,
        batch_size: int = 16,
        seed: int = 42,
        augment_with_gan: bool = False,
        augmented_X: Optional[np.ndarray] = None,
        augmented_y: Optional[np.ndarray] = None,
    ) -> Tuple[TorchDataLoader, TorchDataLoader, TorchDataLoader, dict]:
        """
        创建train/val/test DataLoader。

        支持GAN增强数据的注入。

        返回:
            train_loader, val_loader, test_loader, info_dict
        """
        rng = np.random.RandomState(seed)

        primary = self.primary_df.copy()
        X_raw, y_raw = self.extract_features_and_target(primary)

        # 首次调用时拟合归一化器
        if not self.feature_stats:
            self.fit_normalizer(primary)

        X_norm = self.normalize(X_raw)

        # 如果有GAN增强数据，拼接
        if augment_with_gan and augmented_X is not None:
            X_norm = np.vstack([X_norm, augmented_X])
            y_raw = np.vstack([y_raw.reshape(-1, 1), augmented_y.reshape(-1, 1)]).flatten()

        n_total = len(X_norm)
        n_test = int(n_total * test_ratio)
        n_val = int(n_total * val_ratio)
        n_train = n_total - n_test - n_val

        indices = rng.permutation(n_total)
        train_idx, val_idx, test_idx = (
            indices[:n_train],
            indices[n_train:n_train + n_val],
            indices[n_train + n_val:],
        )

        train_ds = MaterialDataset(X_norm[train_idx], y_raw[train_idx])
        val_ds = MaterialDataset(X_norm[val_idx], y_raw[val_idx])
        test_ds = MaterialDataset(X_norm[test_idx], y_raw[test_idx])

        train_loader = TorchDataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = TorchDataLoader(val_ds, batch_size=batch_size, shuffle=False)
        test_loader = TorchDataLoader(test_ds, batch_size=batch_size, shuffle=False)

        info = {
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
            "n_augmented": len(augmented_X) if augmented_X is not None else 0,
            "feature_stats": self.feature_stats,
        }

        return train_loader, val_loader, test_loader, info

    def get_temperature_bins(self, n_bins: int = 5) -> np.ndarray:
        """获取主材料温度区间的分位数边界（用于分层采样）"""
        T = self.primary_df["T_K"].values
        return np.percentile(T, np.linspace(0, 100, n_bins + 1))

    def summary(self) -> str:
        """返回数据摘要信息"""
        lines = ["=" * 60, "Data Summary", "=" * 60]
        lines.append(f"Total materials: {self.df_all['material_id'].nunique()}")
        lines.append(f"Primary material (id={self.primary_id}): {self.get_primary_params()['name']}")
        lines.append(f"Primary data points: {len(self.primary_df)}")

        primary = self.primary_df
        lines.append(f"\nPrimary material details:")
        lines.append(f"  Temperature range: {primary['T_K'].min():.0f} - {primary['T_K'].max():.0f} K")
        lines.append(f"  Yield strength range: {primary['yield_exp_MPa'].min():.0f} - {primary['yield_exp_MPa'].max():.0f} MPa")
        lines.append(f"  Missing grain size entries: {primary['d_um'].isna().sum()}")

        lines.append(f"\nAll materials:")
        for _, row in self.df_meta.iterrows():
            mid = row["material_id"]
            count = len(self.df_all[self.df_all["material_id"] == mid])
            lines.append(f"  id={mid}: {row['material_name']:20s} ({count:2d} points, Tm={row['Tm_K']:.0f}K)")

        lines.append("=" * 60)
        return "\n".join(lines)
