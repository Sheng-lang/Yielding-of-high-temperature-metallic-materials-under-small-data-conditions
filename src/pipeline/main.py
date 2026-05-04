"""
主入口 — 一键运行完整框架

用法:
    python -m src.pipeline.main [--config config.yaml] [--mode full|train|ablation|quick]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 确保项目根目录在路径中
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from .train import TrainingPipeline
from .ablation import AblationExperiment


def main():
    parser = argparse.ArgumentParser(
        description="Physics-Informed GAN-ANN Framework — HEA High-Temperature Yield Strength Prediction"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--mode", type=str, default="full",
        choices=["full", "train", "ablation", "quick", "demo"],
        help=(
            "Running mode:\n"
            "  full     — Complete pipeline with all components\n"
            "  train    — Train only (no ablation)\n"
            "  ablation — Run ablation study\n"
            "  quick    — Fast demo with reduced epochs\n"
            "  demo     — Minimal demonstration\n"
        ),
    )
    parser.add_argument(
        "--no-gan", action="store_true", help="Disable GAN augmentation"
    )
    parser.add_argument(
        "--no-physics", action="store_true", help="Disable physics constraints"
    )
    parser.add_argument(
        "--no-symbolic", action="store_true", help="Disable symbolic regression"
    )
    args = parser.parse_args()

    print("*" * 70)
    print("  Physics-Informed GAN-ANN Framework")
    print("  High-Entropy Alloy High-Temperature Yield Strength Prediction")
    print("*" * 70)

    # Quick/Demo模式：减少迭代次数加速验证
    if args.mode in ("quick", "demo"):
        import yaml
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        
        if args.mode == "demo":
            cfg["ann"]["epochs"] = 30
            cfg["gan"]["epochs"] = 100
            cfg["symbolic_regression"]["generations"] = 5
            cfg["symbolic_regression"]["population_size"] = 500
        else:  # quick
            cfg["ann"]["epochs"] = 100
            cfg["gan"]["epochs"] = 500
            cfg["symbolic_regression"]["generations"] = 10
            cfg["symbolic_regression"]["population_size"] = 1000
        
        quick_config_path = PROJECT_ROOT / "config_quick.yaml"
        with open(quick_config_path, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, allow_unicode=True)
        args.config = str(quick_config_path)
        print(f"  Mode: {args.mode} (reduced iterations)")

    try:
        if args.mode == "ablation":
            experiment = AblationExperiment(args.config)
            results = experiment.run_all()
        else:
            pipeline = TrainingPipeline(args.config)
            results = pipeline.run_full_pipeline(
                use_gan=not args.no_gan,
                use_physics=not args.no_physics,
                use_symbolic=not args.no_symbolic,
            )
        
        print("\nDone! Check outputs/ directory for results.")
        return 0

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130
    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
