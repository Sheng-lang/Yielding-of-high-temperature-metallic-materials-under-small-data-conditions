"""
1_完整训练Pipeline — 一键运行完整框架（GAN + 物理约束ANN + 评估 + 可视化）

用法:
    python scripts/01_run_full_pipeline.py
    python scripts/01_run_full_pipeline.py --mode quick   # 快速验证模式
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__":
    from src.pipeline.main import main
    sys.exit(main())
