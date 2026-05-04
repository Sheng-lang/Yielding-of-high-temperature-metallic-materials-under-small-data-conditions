"""
2_烧蚀实验 — 运行5种配置变体的系统性对比评估

输出:
- outputs/results/ablation_results.yaml/json
- outputs/figures/ablation_rmse.png, ablation_r2.png

用法:
    python scripts/02_run_ablation.py
    python scripts/02_run_ablation.py --config config.yaml
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__":
    from src.pipeline.ablation import AblationExperiment
    import yaml

    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    
    experiment = AblationExperiment(str(config_path))
    results = experiment.run_all()
    
    print("\nAblation study complete!")
