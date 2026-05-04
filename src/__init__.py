# 物理信息GAN-ANN框架 - 高熵合金高温屈服强度预测
"""
Physics-informed GAN-ANN Framework for High-Temperature Yield Strength Prediction of High-Entropy Alloys.

核心模块：
- physics: Eq.22物理模型及敏感性分析
- data: 数据加载、预处理、Burke插值
- models: cGAN、物理信息ANN、基线模型
- symbolic: 符号回归白盒公式提取
- evaluation: 指标计算、可视化、SHAP分析
- pipeline: 训练流程编排、烧蚀实验
"""

__version__ = "1.0.0"
__author__ = "Physics-GAN-ANN Team"
