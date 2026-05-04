# 物理信息GAN-ANN框架 — 高熵合金高温屈服强度预测

## 项目简介

本项目基于He et al.提出的**无拟合参数温度-晶粒尺寸-杨氏模量-屈服强度耦合模型(Eq.22)**，构建**物理信息GAN-ANN混合框架**，解决小数据条件下高熵合金(HEAs)高温屈服强度的精准预测问题。

### 核心创新

| 模块 | 功能 |
|------|------|
| **Eq.22物理约束** | 将理论耦合模型作为可微分损失项嵌入ANN训练，提供先验物理知识 |
| **cGAN数据增强** | 条件GAN生成合成数据扩充稀疏温度分布，经Eq.22过滤保证物理合理性 |
| **温度自适应λ策略** | 低温区Eq.22准确→强约束；高温区Eq.22高估→弱约束让ANN自由修正 |
| **符号回归蒸馏** | 从ANN黑盒提取白盒封闭形式公式，增强可解释性 |

## 项目结构

```
ann/
├── config.yaml                  # 主配置文件
├── requirements.txt             # Python依赖
├── data/
│   ├── all_materials.csv        # 8种材料实验数据
│   └── materials_meta.csv       # 材料元信息
├── src/
│   ├── physics/                 # 物理模型模块
│   │   ├── equation22.py        # Eq.22可微分PyTorch实现
│   │   └── sensitivity.py       # 参数敏感性分析
│   ├── data/                    # 数据处理模块
│   │   ├── loader.py            # 数据加载与分割
│   │   ├── preprocessing.py     # 预处理管道
│   │   └── burke.py             # Burke晶粒生长插值器
│   ├── models/                  # 模型模块
│   │   ├── gan.py               # 条件GAN数据增强
│   │   ├── physics_ann.py       # 物理信息ANN
│   │   ├── loss.py              # 混合损失函数
│   │   └── baselines.py         # 基线对比模型
│   ├── symbolic/                # 符号回归
│   │   └── regression.py        # GP-based白盒公式提取
│   ├── evaluation/              # 评估可视化
│   │   ├── metrics.py           # RMSE/MAE/R²指标
│   │   ├── plots.py             # 图表管理器
│   │   └── shap_analysis.py     # SHAP解释性分析
│   └── pipeline/                # 流程编排
│       ├── train.py             # 训练Pipeline
│       ├── ablation.py          # 烧蚀实验
│       └── main.py              # 主入口
├── scripts/                     # 独立运行脚本
│   ├── 01_run_full_pipeline.py  # 完整训练
│   ├── 02_run_ablation.py       # 烧蚀实验
│   ├── 03_eq22_demo.py          # Eq.22演示
│   ├── 04_burke_demo.py         # Burke插值演示
│   └── 05_quick_test.py         # 快速验证
├── notebooks/                   # Jupyter笔记本
├── outputs/                     # 输出目录
│   ├── checkpoints/             # 模型权重
│   ├── results/                 # 数值结果(YAML/JSON)
│   └── figures/                 # 图表(PNG)
└── README.md
```

## 安装

```bash
# 推荐使用虚拟环境
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

## 快速开始

### 1. 快速验证（推荐首次运行）

```bash
python scripts/05_quick_test.py
```

### 2. 完整Pipeline

```bash
# 默认完整模式
python -m src.pipeline.main --mode full

# 或使用脚本
python scripts/01_run_full_pipeline.py

# 快速模式（减少迭代次数）
python -m src.pipeline.main --mode quick
```

### 3. 烧蚀实验

```bash
python scripts/02_run_ablation.py
```

### 4. 独立组件演示

```bash
python scripts/03_eq22_demo.py      # Eq.22物理模型
python scripts/04_burke_demo.py     # Burke晶粒插值
```

## 配置说明

所有参数通过 `config.yaml` 控制：

```yaml
# 关键配置项示例
physics:
  equation22:
    lambda_strategy: piecewise   # 温度自适应策略
    T_threshold_K: 873          # 分界温度
    lambda_low_T: 1.0           # 低温区权重
    lambda_high_T: 0.1          # 高温区权重

ann:
  hidden_dims: [128, 64, 32]
  epochs: 500
  
gan:
  enabled: true
  epochs: 2000
  augment_ratio: 3              # 增强3倍数据
```

## 核心算法

### Eq.22耦合模型

$$\\sigma_y(T) = \\sqrt{ \\frac{1+\\nu_0}{1+\\nu} \\cdot \\frac{E(T)}{E_0} \\cdot \\frac{d_0}{d(T)} \\cdot \\left(1 - \\frac{T-T_0}{T_m-T_0}\\right) } \\cdot \\sigma_y(T_0)$$

### 混合损失函数

$$L_{total} = L_{MSE} + \\lambda(T) \\cdot L_{physics} + \\beta_{HP} \\cdot L_{HP} + \\beta_{Temp} \\cdot L_{Temp}$$

其中 $\\lambda(T)$ 为分段函数：
- $T \\leq 873$ K: $\\lambda = 1.0$ (强约束)
- $T > 873$ K: $\\lambda = 0.1$ (弱约束)

### 烧蚀实验变体

| 变体 | GAN | 物理 | 符号回归 | 说明 |
|------|-----|------|---------|------|
| ann_only | ✗ | ✗ | ✗ | 纯ANN基线 |
| gan_ann | ✓ | ✗ | ✗ | 仅GAN增强 |
| physics_ann | ✗ | ✓ | ✗ | 仅物理约束 |
| **full** | **✓** | **✓** | ✗ | **完整模型** |
| full_sr | ✓ | ✓ | ✓ | +符号回归蒸馏 |

## 输出产物

训练完成后在 `outputs/` 目录下生成：

- `checkpoints/physics_ann.pt` — 最佳ANN模型权重
- `results/training_results.yaml` — 详细数值结果
- `results/ablation_results.json` — 烧蚀实验对比
- `figures/` — 所有图表（奇偶图、残差图、温度曲线、敏感性热力图等）

## 技术栈

Python 3.10+ · PyTorch 2.0+ · scikit-learn · gplearn · SHAP · matplotlib/seaborn · pandas/numpy/scipy · PyYAML

## 参考文献

1. He et al., "Construction, validation, and analysis of a temperature-grain size-yield strength coupled model without fitting parameters"
2. 相关GAN与符号回归文献（详见论文原文）
