"""
中文字体工具 — 解决 matplotlib 中文显示方块问题
支持自动检测系统字体 + 从项目 fonts/ 目录加载字体文件
"""

import os
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

# 项目根目录（src 的上级）
ROOT = Path(__file__).parent.parent

# 候选中文字体列表（按优先级排序）
FONT_CANDIDATES = [
    "Microsoft YaHei",   # 微软雅黑 (Windows)
    "SimHei",             # 黑体 (Windows)
    "PingFang SC",        # 苹方 (macOS)
    "Heiti SC",           # 黑体 (macOS)
    "WenQuanYi Micro Hei", # 文泉驿微米黑 (Linux)
    "Noto Sans CJK SC",   # 思源黑体 (Linux/跨平台)
    "Source Han Sans CN", # 思源黑体 (另一名称)
]

# 项目内字体目录
FONTS_DIR = ROOT / "fonts"


def _find_system_chinese_font():
    """在系统已安装字体中查找可用的中文字体"""
    system_fonts = {f.name for f in fm.fontManager.ttflist}

    for font_name in FONT_CANDIDATES:
        if font_name in system_fonts:
            return font_name

    # 模糊匹配：检查是否包含 CJK / Chinese 关键词
    for f in fm.fontManager.ttflist:
        fname_lower = f.name.lower()
        if any(kw in fname_lower for kw in ["cjk", "chinese", "hei", "song", "ming", "yuan", "kai", "fang", "noto sans sc"]):
            return f.name

    return None


def _load_project_font():
    """从项目的 fonts/ 目录加载字体文件"""
    if not FONTS_DIR.exists():
        return None

    # 支持 .ttf 和 .otf
    font_files = list(FONTS_DIR.glob("*.ttf")) + list(FONTS_DIR.glob("*.otf"))
    if not font_files:
        return None

    try:
        for font_file in font_files:
            fm.fontManager.addfont(str(font_file))
            font_prop = fm.FontProperties(fname=str(font_file))
            font_name = font_prop.get_name()
            print(f"[font_utils] 已加载项目字体: {font_name} ({font_file.name})")
            return font_name
    except Exception as e:
        print(f"[font_utils] 加载项目字体失败: {e}")

    return None


def setup_chinese_font():
    """
    配置 matplotlib 中文字体。
    
    查找顺序:
      1. 系统已安装的中文字体 (SimHei, Microsoft YaHei 等)
      2. 项目 fonts/ 目录下的字体文件
      3. 兜底: 给出警告和使用说明
    
    Returns:
        str | None: 使用的字体名称，None 表示未找到
    """
    # 1. 尝试系统字体
    font_name = _find_system_chinese_font()
    if font_name:
        plt.rcParams["font.sans-serif"] = [font_name] + plt.rcParams.get("font.sans-serif", ["DejaVu Sans"])
        plt.rcParams["axes.unicode_minus"] = False
        print(f"[font_utils] 使用系统中文字体: {font_name}")
        return font_name

    # 2. 尝试项目字体目录
    font_name = _load_project_font()
    if font_name:
        plt.rcParams["font.sans-serif"] = [font_name] + plt.rcParams.get("font.sans-serif", ["DejaVu Sans"])
        plt.rcParams["axes.unicode_minus"] = False
        return font_name

    # 3. 都没找到 — 给出详细提示
    import warnings
    warn_msg = """
╔══════════════════════════════════════════════════════════════╗
║  ⚠️  未检测到中文字体！图表中的中文将显示为方框 □□         ║
║                                                              ║
║  解决方法（任选其一）:                                       ║
║  A) Windows: 安装 "微软雅黑" 字体（通常系统自带）            ║
║  B) 下载字体放到项目 fonts/ 目录:                            ║
║     https://github.com/googlefonts/noto-cjk/releases        ║
║     下载 "NotoSansSC-Regular.otf" 放入 fonts/ 文件夹        ║
║  C) Linux: sudo apt install fonts-noto-cjk                  ║
╚══════════════════════════════════════════════════════════════╝
"""
    warnings.warn(warn_msg, UserWarning)
    return None


# 模块导入时自动执行（可选）
# setup_chinese_font()

if __name__ == "__main__":
    # 测试用
    result = setup_chinese_font()
    if result:
        print(f"✅ 字体配置成功: {result}")
        
        # 测试绘图
        import matplotlib
        matplotlib.use("Agg")
        import numpy as np
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.set_title("中文标题测试 - 温度-屈服强度曲线")
        ax.set_xlabel("温度 (K)")
        ax.set_ylabel("屈服强度 (MPa)")
        ax.plot([300, 600, 900], [500, 400, 200], 'o-')
        fig.savefig(ROOT / "outputs" / "font_test.png", dpi=100, bbox_inches='tight')
        print("测试图片已保存到 outputs/font_test.png")
    else:
        print("❌ 未找到中文字体")
