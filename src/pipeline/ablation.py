"""
烧蚀实验 — 系统性评估各模块贡献

5种变体配置:
1. ann_only       — 无GAN、无物理约束
2. gan_ann        — 有GAN、无物理约束
3. physics_ann    — 有物理约束、无GAN
4. full           — GAN + 物理约束（完整模型）
5. full_sr        — 完整 + 符号回归蒸馏

输出:
- 各变体的测试集RMSE/MAE/R²对比表
- 对比柱状图
- 详细分析报告
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Optional
from pathlib import Path

import numpy as np
import yaml

from .train import TrainingPipeline


class AblationExperiment:
    """
    烧融实验管理器
    """

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.ablation_variants = self.config.get("ablation", {}).get("variants", [])
        self.results: Dict[str, Dict] = {}

    def run_all(self) -> Dict[str, Dict]:
        """依次运行所有烧蚀变体"""
        print("=" * 70)
        print("ABLATION STUDY — Systematic Component Evaluation")
        print("=" * 70)

        total_start = time.time()
        
        for variant in self.ablation_variants:
            name = variant["name"]
            desc = variant["description"]
            use_gan = variant["use_gan"]
            use_physics = variant["use_physics"]
            use_symbolic = variant.get("use_symbolic", False)

            print(f"\n{'-'*60}")
            print(f"Variant [{name.upper()}]: {desc}")
            print(f"  GAN={'Y' if use_gan else 'N'} | "
                  f"Physics={'Y' if use_physics else 'N'} | "
                  f"Symbolic={'Y' if use_symbolic else 'N'}")
            print(f"{'-'*60}")

            try:
                pipeline = TrainingPipeline(self.config_path)
                result = pipeline.run_full_pipeline(
                    use_gan=use_gan,
                    use_physics=use_physics,
                    use_symbolic=use_symbolic,
                    run_baselines=(name == "full"),  # 只在full变体跑基线
                    run_sensitivity=(name == "full"),  # 只在full变体跑敏感性
                )

                self.results[name] = {
                    **variant,
                    "metrics": result.get("ann_metrics", {}),
                    "status": "success",
                }
                
                metrics = result.get("ann_metrics", {})
                print(f"  Result: RMSE={metrics.get('RMSE', 'N/A')}, "
                      f"R2={metrics.get('R2', 'N/A')}")

            except Exception as e:
                print(f"  ERROR in variant [{name}]: {e}")
                import traceback
                traceback.print_exc()
                self.results[name] = {**variant, "error": str(e), "status": "failed"}

        total_time = time.time() - total_start

        # 汇总报告
        self._print_summary(total_time)
        self._save_summary()

        return self.results

    def _print_summary(self, total_time: float):
        """打印烧蚀实验汇总表格"""
        print(f"\n{'='*75}")
        print("ABLATION SUMMARY")
        print(f"{'='*75}")
        print(f"{'Variant':<16s} {'GAN':>4s} {'Phys':>5s} {'SR':>4s} | "
              f"{'RMSE':>8s} {'MAE':>8s} {'R2':>8s} {'Status':>10s}")
        print("-"*75)

        for var in self.ablation_variants:
            name = var["name"]
            r = self.results.get(name, {})
            m = r.get("metrics", {})
            status = r.get("status", "unknown")

            rmse = f"{m.get('RMSE', 0):>8.2f}" if m else "N/A"
            mae = f"{m.get('MAE', 0):>8.2f}" if m else "N/A"
            r2 = f"{m.get('R2', 0):>8.4f}" if m else "N/A"

            print(f"{name:<16s} {'Y' if var['use_gan'] else 'N':>4s} "
                  f"{'Y' if var['use_physics'] else 'N':>5s} "
                  f"{'Y' if var.get('use_symbolic', False) else 'N':>4s} | "
                  f"{rmse} {mae} {r2} {status:>10s}")

        print("-"*75)
        print(f"Total time: {total_time:.1f}s")
        print("=" * 75)

    def _save_summary(self):
        """保存汇总结果"""
        output_dir = Path(self.config["output"]["dir"])

        # YAML格式详细结果
        serializable = {}
        for k, v in self.results.items():
            entry = dict(v)
            if "metrics" in entry and isinstance(entry["metrics"], dict):
                for mk, mv in entry["metrics"].items():
                    if isinstance(mv, np.ndarray):
                        entry["metrics"][mk] = mv.tolist()
                    elif isinstance(mv, (np.floating, np.integer)):
                        entry["metrics"][mk] = float(mv)
            serializable[k] = entry

        summary_path = output_dir / "results" / "ablation_results.yaml"
        with open(summary_path, "w") as f:
            yaml.dump(serializable, f, default_flow_style=False, allow_unicode=True)

        # JSON格式（便于其他工具读取）
        json_path = output_dir / "results" / "ablation_results.json"
        with open(json_path, "w") as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False, default=str)

        print(f"Ablation results saved to: {summary_path}")

        # 生成对比柱状图
        try:
            from ..evaluation.plots import PlotManager
            pm = PlotManager(output_dir=str(output_dir / "figures"))
            metrics_only = {k: v.get("metrics", {}) for k, v in self.results.items()
                         	if v.get("status") == "success"}
            if metrics_only:
                pm.ablation_comparison_bar(metrics_only, metric="RMSE",
                                           filename="ablation_rmse.png")
                pm.ablation_comparison_bar(metrics_only, metric="R2",
                                           filename="ablation_r2.png")
        except Exception as e:
            print(f"Warning: Could not generate ablation plot: {e}")
