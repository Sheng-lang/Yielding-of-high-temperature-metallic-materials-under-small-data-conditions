"""
Training Pipeline - unified training flow

Steps: data loading -> preprocessing -> [GAN augmentation] -> ANN training -> evaluation -> visualization
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional, Dict, Tuple

import numpy as np
import torch
import yaml

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.physics.equation22 import Equation22, MaterialParameters
from src.physics.sensitivity import SensitivityAnalyzer
from src.models.gan import ConditionalGAN, GANTrainingConfig
from src.models.physics_ann import PhysicsInformedANN
from src.models.baselines import BaselineModels
from src.symbolic.regression import SymbolicRegressor
from src.evaluation.metrics import MetricsCalculator, compare_models
from src.evaluation.plots import PlotManager


class TrainingPipeline:
    """
    完整的训练流程管理器
    
    支持配置驱动，可灵活启用/禁用各组件：
    - GAN数据增强（可选）
    - 物理约束ANN（可选）
    - 符号回归蒸馏（可选）
    - 基线对比（可选）
    """

    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        
        # 设备选择
        device_cfg = self.config.get("device", "auto")
        if device_cfg == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device_cfg

        print(f"Using device: {self.device}")

        # 初始化组件
        self._init_data()
        self._init_physics()
        self._init_output()

        self.plot_manager = PlotManager(
            output_dir=self.config["output"]["dir"] + "/figures",
            dpi=self.config["output"].get("figure_dpi", 300),
        )
        self.metrics_calc = MetricsCalculator()

        # 结果存储
        self.results: Dict = {}

    def _load_config(self, path: str) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _init_data(self):
        """初始化数据加载器和预处理器"""
        self.data_loader = DataLoader(self.config)
        self.preprocessor = DataPreprocessor(self.config)

        print(self.data_loader.summary())

    def _init_physics(self):
        """初始化Eq.22物理模型"""
        primary_params = self.data_loader.get_primary_params()
        mat_cfg = self.config["primary_material"]

        self.material_params = MaterialParameters(
            Tm_K=float(primary_params["Tm_K"]),
            T0_K=float(primary_params["T0_K"]),
            E0_GPa=float(mat_cfg["E0_GPa"]),
            sigma_y0_MPa=float(mat_cfg["sigma_y0_MPa"]),
            d0_um=float(mat_cfg["d0_um"]),
            nu=float(mat_cfg["nu"]),
        )

        self.eq22_model = Equation22(self.material_params)
        print(f"\nPhysics model initialized:")
        print(f"  {self.eq22_model.get_derivation_chain()}")

    def _init_output(self):
        """创建输出目录"""
        out_dir = Path(self.config["output"]["dir"])
        for subdir in ["checkpoints", "results", "figures"]:
            (out_dir / subdir).mkdir(parents=True, exist_ok=True)

    # ========== 核心流程 ==========

    def prepare_data(self, use_gan_augment: bool = False):
        """
        数据准备：预处理 + 分割 + 可选GAN增强
        """
        print("\n--- Data Preparation ---")
        primary_df = self.data_loader.primary_df.copy()

        X_norm, y, metadata = self.preprocessor.preprocess_primary(primary_df)
        
        print(f"  Preprocessed data shape: {X_norm.shape}")
        print(f"  Interpolated grain size points: {metadata['n_interpolated']}")

        # 存储原始尺度的T、E、d供物理损失使用
        raw_X, _ = self.data_loader.extract_features_and_target(primary_df)
        self.raw_T = raw_X[:, 0]  # T in K
        self.raw_E = raw_X[:, 1]  # E in GPa
        self.raw_d_raw = raw_X[:, 2]  # d in um (with NaNs)

        # 用Burke插值补全raw_d
        from src.data.burke import interpolate_hea_grain_size
        _, interp_d = interpolate_hea_grain_size(primary_df, d0=self.material_params.d0_um)
        self.raw_d = interp_d

        self.X_all_norm = X_norm
        self.y_all = y

        # 创建DataLoader
        split_cfg = self.config["split"]
        aug_X, aug_y = None, None
        
        if use_gan_augment:
            aug_X, aug_y = self._run_gan_augmentation(X_norm, y)

        (
            self.train_loader,
            self.val_loader,
            self.test_loader,
            info,
        ) = self.data_loader.create_dataloaders(
            test_ratio=float(split_cfg["test_ratio"]),
            val_ratio=float(split_cfg["val_ratio"]),
            batch_size=int(self.config["ann"]["batch_size"]),
            augment_with_gan=(aug_X is not None),
            augmented_X=aug_X,
            augmented_y=aug_y,
        )

        print(f"  Train/Val/Test: {info['n_train']}/{info['n_val']}/{info['n_test']} "
              f"(+{info['n_augmented']} GAN)")

        return info

    def _run_gan_augmentation(self, X_norm, y) -> Tuple[np.ndarray, np.ndarray]:
        """执行cGAN增强"""
        gan_cfg = self.config.get("gan", {})
        if not gan_cfg.get("enabled", False):
            return None, None

        print("\n  Running cGAN augmentation...")
        gan_train_cfg = GANTrainingConfig(
            noise_dim=int(gan_cfg["noise_dim"]),
            condition_dim=3,
            output_dim=4,
            gen_hidden=[128, 64],
            disc_hidden=[128, 64],
            dropout=float(gan_cfg.get("dropout", 0.2)),
            lr_g=float(gan_cfg["lr_g"]),
            lr_d=float(gan_cfg["lr_d"]),
            epochs=int(gan_cfg["epochs"]),
            batch_size=int(gan_cfg["batch_size"]),
            device=self.device,
        )

        gan = ConditionalGAN(gan_train_cfg)
        history = gan.train(X_norm, y, verbose=True)

        # 生成合成数据
        n_synthetic = len(X_norm) * gan_cfg.get("augment_ratio", 3)
        conditions = X_norm
        X_syn, y_syn = gan.generate_synthetic(conditions, n_per_condition=gan_cfg.get("augment_ratio", 3))

        # 物理过滤
        filter_cfg = gan_cfg.get("physics_filter", {})
        if filter_cfg.get("enabled", True):
            X_syn, y_syn = gan.filter_by_physics(
                X_syn, y_syn, max_deviation_pct=filter_cfg.get("max_deviation_percent", 50.0)
            )
            print(f"  After physics filtering: {len(X_syn)} samples retained")

        # 保存GAN训练曲线
        gan.plot_training_history(str(Path(self.config["output"]["dir"]) / "figures" / "gan_training.png"))

        return X_syn[:n_synthetic], y_syn[:n_synthetic]

    def train_ann(self, use_physics: bool = True) -> Dict:
        """训练ANN"""
        print("\n--- ANN Training ---")
        print(f"  Physics-informed: {use_physics}")

        eq22 = self.eq22_model if use_physics else None

        ann_trainer = PhysicsInformedANN(
            config=self.config,
            eq22_model=eq22,
            device=self.device,
        )

        result = ann_trainer.train(
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            verbose=True,
        )

        self.ann_model = ann_trainer.model
        self.ann_trainer = ann_trainer

        print(f"  Best val loss: {result.best_val_loss:.4f} @ epoch {result.best_epoch+1}")
        print(f"  Training time: {result.training_time_sec:.1f}s")

        # 测试集评估
        test_preds, test_targets = ann_trainer.predict_loader(self.test_loader)
        metrics = self.metrics_calc.compute_all(test_targets, test_preds)
        print(f"  Test RMSE={metrics['RMSE']:.2f}, MAE={metrics['MAE']:.2f}, R2={metrics['R2']:.4f}")

        # 存储结果
        self.results["ann_metrics"] = metrics
        self.results["ann_predictions"] = test_preds
        self.results["ann_targets"] = test_targets

        return result

    def run_baselines(self) -> Dict:
        """训练基线模型对比"""
        print("\n--- Baseline Models ---")

        baselines = BaselineModels(self.config)

        # 获取测试集的原始特征（非归一化）
        primary_df = self.data_loader.primary_df.copy()
        X_raw, y_raw = self.data_loader.extract_features_and_target(primary_df)

        # 使用与主流程相同的分割索引（近似）
        n_total = len(y_raw)
        n_test = int(n_total * self.config["split"]["test_ratio"])
        n_val = int(n_total * self.config["split"]["val_ratio"])
        rng = np.random.RandomState(42)
        indices = rng.permutation(n_total)
        test_idx = indices[n_total - n_test:]

        X_test_raw = X_raw[test_idx]
        y_test_raw = y_raw[test_idx]
        
        # 训练集
        train_idx = indices[:n_total - n_test]
        X_train_raw = X_raw[train_idx]
        y_train_raw = y_raw[train_idx]

        results = baselines.fit_all(X_train_raw, y_train_raw, X_test_raw, y_test_raw)
        self.results["baselines"] = results
        print(baselines.summary_table())

        return results

    def run_symbolic_regression(self) -> Dict:
        """符号回归白盒公式提取"""
        sr_cfg = self.config.get("symbolic_regression", {})
        if not sr_cfg.get("enabled", True):
            print("\nSymbolic regression disabled.")
            return {}

        print("\n--- Symbolic Regression ---")

        try:
            sr = SymbolicRegressor(self.config)

            # 在ANN响应面密集采样
            n_samples = 200
            T_linspace = np.linspace(self.X_all_norm[:, 0].min(), self.X_all_norm[:, 0].max(), n_samples)
            E_linspace = np.full_like(T_linspace, self.X_all_norm[:, 1].mean())
            d_linspace = np.full_like(T_linspace, self.X_all_norm[:, 2].mean())
            
            # 同时变化T和d
            X_sample = np.column_stack([T_linspace, 
                                         np.linspace(self.X_all_norm[:, 1].min(), self.X_all_norm[:, 1].max(), n_samples),
                                         np.linspace(self.X_all_norm[:, 2].min(), self.X_all_norm[:, 2].max(), n_samples)])

            y_ann = self.ann_trainer.predict(X_sample)

            sr_result = sr.fit(X_sample, y_ann, verbose=1)

            print(f"  Expression: {sr_result.expression}")
            print(f"  R2 score:   {sr_result.score:.4f}")
            print(f"  Depth:      {sr_result.depth}")

            self.results["symbolic"] = {
                "expression": sr_result.expression,
                "score": sr_result.score,
                "depth": sr_result.depth,
                "formula_text": sr.get_formula_with_original_features(
                    self.data_loader.feature_stats
                ),
            }

            return self.results["symbolic"]
        except ImportError as e:
            print(f"  Symbolic regression skipped: {e}")
            return {}

    def run_sensitivity_analysis(self):
        """运行Eq.22敏感性分析并保存图表"""
        print("\n--- Sensitivity Analysis ---")
        analyzer = SensitivityAnalyzer(self.material_params)

        report = analyzer.full_sensitivity_report(
            save_path=str(Path(self.config["output"]["dir"]) / "figures" / "sensitivity_report.png"),
        )

        for name, res in report.items():
            sens_at_base = res.sensitivity_coefficients[
                np.argmin(np.abs(res.values - res.base_value))
            ] if len(res.sensitivity_coefficients) > 0 else float('nan')
            print(f"  {name}: sensitivity at base ≈ {sens_at_base:.4f}")

        self.sensitivity_results = report
        return report

    def generate_all_plots(self):
        """生成所有可视化图表"""
        print("\n--- Generating Plots ---")
        pm = self.plot_manager

        if "ann_predictions" in self.results and "ann_targets" in self.results:
            pm.parity_plot(
                self.results["ann_targets"], self.results["ann_predictions"],
                title="Physics-ANN Parity Plot",
                filename="ann_parity.png",
            )
            pm.residual_plot(
                self.results["ann_targets"], self.results["ann_predictions"],
                filename="ann_residual.png",
            )

        # 温度-强度曲线
        if hasattr(self, 'y_all') and hasattr(self, 'raw_T'):
            T_sorted_idx = np.argsort(self.raw_T)
            T_curve = self.raw_T[T_sorted_idx]
            sigma_exp = self.y_all[T_sorted_idx]

            sigma_pred = None
            if hasattr(self.ann_trainer, 'predict'):
                sigma_pred = self.ann_trainer.predict(self.X_all_norm)[T_sorted_idx]

            # Eq.22理论曲线
            T_fine = np.linspace(min(self.raw_T), max(self.raw_T), 100)
            from src.physics.equation22 import compute_eq22_prediction
            sigma_eq22 = compute_eq22_prediction(T_fine, params=self.material_params)

            pm.temperature_yield_curve(
                T_exp=self.raw_T, sigma_exp=self.y_all,
                T_pred=T_curve, sigma_pred=sigma_pred,
                T_eq22=T_fine, sigma_eq22=sigma_eq22,
                material_name=self.config["primary_material"]["name"],
                filename="temp_yield_comparison.png",
            )

        # 训练历史
        if hasattr(self.ann_trainer, 'history'):
            pm.training_history_plot(
                self.ann_trainer.history,
                filename="ann_training_history.png",
            )

        print(f"  Plots saved to: {pm.output_dir}")

    def save_results(self):
        """保存结果到文件"""
        out_dir = Path(self.config["output"]["dir"])
        results_path = out_dir / "results" / "training_results.yaml"

        serializable_results = {}
        for k, v in self.results.items():
            if isinstance(v, dict):
                serializable_results[k] = {}
                for kk, vv in v.items():
                    if isinstance(vv, np.ndarray):
                        serializable_results[k][kk] = vv.tolist()
                    elif isinstance(vv, (np.floating, np.integer)):
                        serializable_results[k][kk] = float(vv)
                    else:
                        serializable_results[k][kk] = vv
            else:
                serializable_results[k] = str(v)

        with open(results_path, "w", encoding="utf-8") as f:
            yaml.dump(serializable_results, f, default_flow_style=False, allow_unicode=True)

        # 保存ANN模型
        if hasattr(self, 'ann_trainer'):
            model_path = out_dir / "checkpoints" / "physics_ann.pt"
            self.ann_trainer.save(str(model_path))
            print(f"  Model saved to: {model_path}")

        print(f"  Results saved to: {results_path}")

    def run_full_pipeline(
        self,
        use_gan: bool = True,
        use_physics: bool = True,
        use_symbolic: bool = True,
        run_baselines: bool = True,
        run_sensitivity: bool = True,
    ) -> Dict:
        """
        执行完整pipeline。
        
        参数:
            use_gan: 是否使用cGAN增强
            use_physics: 是否使用物理约束
            use_symbolic: 是否执行符号回归
            run_baselines: 是否运行基线对比
            run_sensitivity: 是否运行敏感性分析
        """
        total_start = time.time()

        # 1. 数据准备
        self.prepare_data(use_gan_augment=use_gan)

        # 2. 训练ANN
        self.train_ann(use_physics=use_physics)

        # 3. 基线对比
        if run_baselines:
            self.run_baselines()

        # 4. 符号回归
        if use_symbolic:
            self.run_symbolic_regression()

        # 5. 敏感性分析
        if run_sensitivity:
            self.run_sensitivity_analysis()

        # 6. 可视化
        self.generate_all_plots()

        # 7. 保存
        self.save_results()

        total_time = time.time() - total_start
        print(f"\n{'='*60}")
        print(f"Pipeline completed in {total_time:.1f}s")
        print(f"{'='*60}")

        return self.results
