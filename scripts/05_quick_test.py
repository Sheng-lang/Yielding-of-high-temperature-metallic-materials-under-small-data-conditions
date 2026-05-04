"""
5_Quick validation script - end-to-end smoke test

Purpose: Validate that the entire framework can start, train, and produce output
         (not pursuing accuracy, only checking code correctness)
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_quick_test():
    print("*" * 65)
    print("  Quick Validation Test - End-to-End Smoke Test")
    print("*" * 65)

    start = time.time()

    try:
        # Step 1: Test data loading
        print("\n[1/5] Testing data loading...")
        from src.data.loader import DataLoader
        config = _get_minimal_config()
        dl = DataLoader(config)
        assert dl.primary_df is not None and len(dl.primary_df) > 0
        print(f"  [OK] Loaded {len(dl.primary_df)} primary samples")

        # Step 2: Test preprocessing
        print("[2/5] Testing preprocessing...")
        from src.data.preprocessing import DataPreprocessor
        prep = DataPreprocessor(config)
        X, y, meta = prep.preprocess_primary(dl.primary_df)
        assert X.shape[0] > 0 and X.shape[1] == 3
        print(f"  [OK] Preprocessed shape: {X.shape}")

        # Step 3: Test Eq.22
        print("[3/5] Testing Eq.22 physics model...")
        from src.physics.equation22 import Equation22, MaterialParameters
        params = MaterialParameters(Tm_K=1553, E0_GPa=80.9, sigma_y0_MPa=940, d0_um=0.5)
        model = Equation22(params)
        import torch
        test_pred = model(torch.tensor([298.0, 573.0]), torch.tensor([80.9, 72.8]))
        assert test_pred.shape == (2,)
        print(f"  [OK] Eq.22 prediction OK: shape={test_pred.shape}")

        # Step 4: Test ANN forward pass
        print("[4/5] Testing ANN forward pass...")
        from src.models.physics_ann import YieldStrengthNet
        net = YieldStrengthNet(input_dim=3, hidden_dims=[32, 16], output_dim=1)
        dummy_x = torch.randn(10, 3)
        out = net(dummy_x)
        assert out.shape == (10, 1)
        print(f"  [OK] ANN forward pass OK: shape={out.shape}")

        # Step 5: Run minimal pipeline
        print("[5/5] Running minimal pipeline (demo mode)...")
        from src.pipeline.train import TrainingPipeline
        pipeline = TrainingPipeline(str(PROJECT_ROOT / "config.yaml"))

        result = pipeline.run_full_pipeline(
            use_gan=False,
            use_physics=True,
            use_symbolic=False,
            run_baselines=False,
            run_sensitivity=False,
        )

        elapsed = time.time() - start

        if "ann_metrics" in result:
            m = result["ann_metrics"]
            rmse_val = m.get('RMSE', 'N/A')
            r2_val = m.get('R2', 'N/A')
            print(f"\n  Test RMSE={rmse_val}, R2={r2_val}")

        print(f"\n{'='*65}")
        print(f"  ALL TESTS PASSED in {elapsed:.1f}s [OK]")
        print(f"{'='*65}")
        return True

    except Exception as e:
        print(f"\n  [FAILED]: {e}")
        import traceback
        traceback.print_exc()
        return False


def _get_minimal_config():
    """Return minimal config for quick testing"""
    return {
        "data": {
            "all_materials": str(PROJECT_ROOT / "data" / "all_materials.csv"),
            "materials_meta": str(PROJECT_ROOT / "data" / "materials_meta.csv"),
            "primary_material_id": 5,
        },
        "primary_material": {
            "name": "Fe41Mn25Ni24Co8Cr2",
            "Tm_K": 1553, "T0_K": 298,
            "E0_GPa": 80.9, "sigma_y0_MPa": 940, "d0_um": 0.50, "nu": 0.30,
        },
        "physics": {"equation22": {"T_threshold_K": 873}},
        "burke": {"n_exponent": 4},
        "gan": {"enabled": False, "epochs": 50},
        "ann": {
            "input_dim": 3, "hidden_dims": [64, 32], "output_dim": 1,
            "epochs": 30, "batch_size": 8, "lr": 1e-3,
            "early_stopping_patience": 10,
        },
        "split": {"test_ratio": 0.2, "val_ratio": 0.15},
        "symbolic_regression": {"enabled": False, "generations": 3},
        "baselines": {},
        "output": {"dir": "outputs"},
        "device": "cpu",
    }


if __name__ == "__main__":
    success = run_quick_test()
    sys.exit(0 if success else 1)
