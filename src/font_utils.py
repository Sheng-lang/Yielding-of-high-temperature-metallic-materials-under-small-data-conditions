"""
中文字体工具 — 解决 matplotlib 中文显示方块问题
策略: 按名称检测 → 扫描系统字体目录 → 加载项目 fonts/ → 兜底警告
"""

import os
import sys
import shutil
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

# ── 路径配置 ──
ROOT = Path(__file__).parent.parent
FONTS_DIR = ROOT / "fonts"

# 常见系统字体目录
SYSTEM_FONT_DIRS = []
if sys.platform == "win32":
    SYSTEM_FONT_DIRS = [
        Path(os.environ.get("WINDIR", "C:\\Windows")) / "Fonts",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts",
    ]
elif sys.platform == "darwin":
    SYSTEM_FONT_DIRS = [
        Path("/System/Library/Fonts"),
        Path("/Library/Fonts"),
        Path.home() / "Library" / "Fonts",
    ]
else:  # Linux
    SYSTEM_FONT_DIRS = [
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".local" / "share" / "fonts",
        Path.home() / ".fonts",
    ]

# 已知中文字体文件名（用于文件名模糊匹配）
CHINESE_FONT_FILENAMES = [
    "msyh", "msyhbd", "simhei", "simsun", "simkai", "simfang",
    "notosansc", "notoserifc", "sourcehans", "wqy-microhei",
    "wqy-zenhei", "pingfang", "stheiti", "stsong", "stkaiti",
    "fangsong", "kaiti", "yahei", "heiti",
]


def _scan_font_dir_for_chinese(font_dir: Path):
    """扫描一个字体目录，返回第一个可用的中文字体文件路径"""
    if not font_dir.exists():
        return None

    extensions = [".ttf", ".ttc", ".otf"]
    font_files = []
    for ext in extensions:
        font_files.extend(font_dir.glob(f"*{ext}"))

    for font_file in font_files:
        name_lower = font_file.name.lower()
        # 检查是否包含已知中文字体的关键词
        if any(kw in name_lower for kw in CHINESE_FONT_FILENAMES):
            return font_file

    # 模糊匹配没找到，尝试逐个检查字体是否支持中文
    for font_file in font_files:
        try:
            fp = fm.FontProperties(fname=str(font_file))
            font_name = fp.get_name()
            # 尝试用这个字体渲染中文来测试
            from matplotlib.font_manager import FontProperties
            import matplotlib
            # 简单检查：字体名是否包含中文相关关键词
            name_lower = font_name.lower()
            if any(kw in name_lower for kw in [
                "hei", "song", "ming", "yuan", "kai", "fang",
                "noto", "cjk", "chinese", "sans sc", "serif sc",
                "yahei", "gothic", "mincho", "uigothic",
            ]):
                return font_file
        except Exception:
            continue

    return None


def _load_font_file(font_path: Path):
    """
    加载单个字体文件到 matplotlib 并设置为默认字体。
    返回字体名称或 None。
    """
    try:
        # 清除 matplotlib 缓存，确保新字体被识别
        fm._rebuild()

        # 添加字体
        fm.fontManager.addfont(str(font_path))

        # 创建 FontProperties 并获取字体名
        fp = fm.FontProperties(fname=str(font_path))
        font_name = fp.get_name()

        # 设置为 rcParams
        plt.rcParams["font.sans-serif"] = [font_name] + list(plt.rcParams.get("font.sans-serif", []))
        plt.rcParams["axes.unicode_minus"] = False

        print(f"[font_utils] ✅ 成功加载字体: {font_name} ({font_path.name})")
        return font_name
    except Exception as e:
        print(f"[font_utils] ⚠️ 加载字体 {font_path.name} 失败: {e}")
        return None


def setup_chinese_font():
    """
    配置 matplotlib 中文字体 — 四级策略，确保在任何环境下都能工作。

    策略优先级:
      1. 按名称检测系统已安装的中文字体
      2. 扫描系统字体目录，找到中文字体文件并加载
      3. 从项目 fonts/ 目录加载字体
      4. 全部失败 → 给出详细解决步骤

    Returns:
        str | None: 成功时返回字体名称，失败返回 None
    """

    # ════════════ 策略 1: 按名称检测 ═══════════
    print("[font_utils] 策略1: 按名称检测系统中文字体...")
    system_fonts = {f.name for f in fm.fontManager.ttflist}
    font_candidates = [
        "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC",
        "WenQuanYi Micro Hei", "Noto Sans CJK SC", "Source Han Sans CN",
    ]
    for font_name in font_candidates:
        if font_name in system_fonts:
            plt.rcParams["font.sans-serif"] = [font_name] + list(plt.rcParams.get("font.sans-serif", []))
            plt.rcParams["axes.unicode_minus"] = False
            print(f"[font_utils] ✅ 使用系统字体: {font_name}")
            return font_name

    # ════════════ 策略 2: 扫描系统字体目录 ═══════════
    print("[font_utils] 策略2: 扫描系统字体目录...")
    for font_dir in SYSTEM_FONT_DIRS:
        chinese_font = _scan_font_dir_for_chinese(font_dir)
        if chinese_font:
            result = _load_font_file(chinese_font)
            if result:
                return result

    # ════════════ 策略 3: 项目 fonts/ 目录 ═══════════
    print("[font_utils] 策略3: 检查项目 fonts/ 目录...")
    if FONTS_DIR.exists():
        extensions = [".ttf", ".ttc", ".otf"]
        for ext in extensions:
            for font_file in sorted(FONTS_DIR.glob(f"*{ext}")):
                result = _load_font_file(font_file)
                if result:
                    return result

    # ════════════ 策略 4: 失败 → 详细提示 ═══════════
    warn_msg = """
╔══════════════════════════════════════════════════════════════╗
║  ⚠️  未检测到中文字体！图表中文将显示为方框 □□             ║
║                                                              ║
║  解决方法（推荐方法 A，最简单）：                              ║
║                                                              ║
║  【A】Windows 用户：                                         ║
║     ① 打开此电脑 → 进入 C:\\Windows\\Fonts\\                  ║
║     ② 搜索 msyh.ttc 或 SimHei.ttf                           ║
║     ③ 复制到本项目 fonts/ 文件夹（没有则新建）               ║
║     ④ 重启程序                                               ║
║                                                              ║
║  【B】Linux 用户：                                           ║
║     sudo apt install fonts-noto-cjk                         ║
║     （安装后重启程序即可）                                    ║
║                                                              ║
║  【C】macOS 用户：                                          ║
║     macOS 通常自带 PingFang / Heiti 字体                     ║
║     如仍出问题请运行: pip install matplotlib --upgrade       ║
╚══════════════════════════════════════════════════════════════╝
"""
    import warnings
    warnings.warn(warn_msg, UserWarning, stacklevel=2)

    # 列出扫描过的目录方便排查
    scanned = [str(d) for d in SYSTEM_FONT_DIRS if d.exists()]
    print(f"[font_utils] ❌ 所有策略均失败")
    print(f"[font_utils] 已扫描的系统字体目录: {scanned}")
    print(f"[font_utils] 项目 fonts/ 目录存在: {FONTS_DIR.exists()}")

    return None


def download_and_setup_noto_font():
    """
    一键下载思源黑体到项目 fonts/ 目录。
    需要网络连接。
    """
    import urllib.request
    import tempfile

    FONTS_DIR.mkdir(exist_ok=True)

    # NotoSansSC-Regular.otf (Google's open source Chinese font)
    url = (
        "https://github.com/googlefonts/noto-cjk/raw/main/"
        "OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf"
    )
    target = FONTS_DIR / "NotoSansSC-Regular.otf"

    if target.exists():
        print(f"[font_utils] 字体已存在: {target}")
        return str(target)

    print(f"[font_utils] 正在下载思源黑体... (约 10-17MB)")
    try:
        urllib.request.urlretrieve(url, str(target))
        print(f"[font_utils] ✅ 下载完成: {target}")
        return str(target)
    except Exception as e:
        print(f"[font_utils] ❌ 下载失败: {e}")
        print(f"[font_utils] 请手动下载: {url}")
        print(f"[font_utils] 保存到: {target}")
        return None


if __name__ == "__main__":
    result = setup_chinese_font()
    if result:
        print(f"\n✅ 字体配置成功: {result}")

        # 测试绘图
        import numpy as np
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.set_title("中文标题测试 - 温度-屈服强度曲线")
        ax.set_xlabel("温度 (K)")
        ax.set_ylabel("屈服强度 (MPa)")
        ax.plot([300, 600, 900], [500, 400, 200], 'o-')
        fig.savefig(ROOT / "outputs" / "font_test.png", dpi=100, bbox_inches='tight')
        print("测试图片已保存到 outputs/font_test.png")
    else:
        print("\n❌ 未找到中文字体")
        print("\n💡 提示: 运行 python -m src.font_utils.download_and_setup_noto_font 可自动下载字体")
