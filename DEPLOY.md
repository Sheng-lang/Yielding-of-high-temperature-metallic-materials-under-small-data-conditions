# Physics-Informed ANN Dashboard — 部署文档

> **项目**: 物理信息 GAN-ANN 高熵合金高温屈服强度预测系统  
> **版本**: v1.0 | **最后更新**: 2026-05-03

---

## 一、环境要求

| 项目 | 要求 |
|------|------|
| **操作系统** | Windows 10/11 (64位) / Linux (Ubuntu 20.04+) / macOS 12+ |
| **Python** | >= 3.10, < 3.13 |
| **内存** | >= 4 GB（训练时建议 8 GB）|
| **磁盘** | >= 2 GB 可用空间 |
| **GPU** | 可选，有 CUDA 则训练更快；CPU 也可正常运行 |

---

## 二、快速部署（Windows）

### 方案 A：双击启动（推荐）

```bash
1. 双击 start.bat
2. 浏览器自动打开 http://localhost:8501
```

### 方案 B：命令行启动

```bash
# 进入项目目录
cd e:\DATA\project\27306

# 安装依赖（首次运行）
pip install -r requirements.txt

# 启动 Dashboard
streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
```

---

## 三、快速部署（Linux / macOS）

```bash
# 1. 克隆或解压项目到目标目录
cd /path/to/project

# 2. 创建虚拟环境（强烈推荐）
python -m venv venv
source venv/bin/activate          # Linux/macOS
# 或: venv\Scripts\activate       # Windows

# 3. 安装依赖
pip install -r requirements.txt

# 4. 运行完整训练流程（首次必须执行）
python -m src.pipeline.main --mode full

# 5. 启动 Dashboard
streamlit run app.py --server.port 8501
```

---

## 四、依赖清单

文件：`requirements.txt`

```
torch>=2.0.0              # PyTorch 深度学习框架
numpy>=1.24.0             # 数值计算
pandas>=2.0.0             # 数据处理
scipy>=1.10.0             # 科学计算
scikit-learn>=1.2.0       # 基线模型
pyyaml>=6.0               # YAML 配置解析
torchvision>=0.15.0       # 数据增强支持
gplearn>=0.4.2            # 符号回归（遗传编程）
shap>=0.41.0              # SHAP 可解释性分析
matplotlib>=3.7.0         # 绑图引擎
seaborn>=0.12.0           # 统计图表美化
jupyter>=1.0.0            # Notebook 支持
ipykernel>=6.0.0          # Jupyter 内核
streamlit>=1.30.0         # Web Dashboard 框架
```

**一键安装：**
```bash
pip install -r requirements.txt
```

**注意**：如果需要 GPU 加速：
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## 五、项目结构

```
project/
├── start.bat                    # Windows 一键启动脚本
├── app.py                       # Streamlit Web Dashboard（主界面）
│
├── config.yaml                  # 主配置文件（159行）
├── config_quick.yaml            # 快速验证配置（减少迭代次数）
├── requirements.txt             # Python 依赖列表
├── README.md                    # 项目说明文档
│
├── data/                        # 实验数据
│   ├── all_materials.csv        # 8种材料 × 37条实验记录
│   └── materials_meta.csv       # 材料元信息（熔点/类型/文献）
│
├── src/                         # 核心源代码
│   ├── physics/                 # Eq.22 物理模型 + 敏感性分析
│   │   └── equation22.py        # 耦合模型的 PyTorch 实现
│   ├── data/                    # 数据加载 + 预处理 + Burke插值
│   ├── models/                  # ANN / cGAN / 损失函数 / 基线模型
│   │   ├── physics_ann.py       # 核心物理信息神经网络
│   │   ├── gan.py               # 条件 GAN 数据增强
│   │   └── baselines.py         # RF/SVR/GB/MLP 对比基线
│   ├── symbolic/                # 符号回归蒸馏
│   ├── evaluation/              # 指标计算 / 绑图 / SHAP分析
│   └── pipeline/                # 训练编排 / 烧蚀实验 / CLI入口
│       └── main.py              # 命令行入口
│
├── scripts/                     # 独立运行脚本
│   ├── 01_run_full_pipeline.py  # 完整训练
│   ├── 02_run_ablation.py       # 烧蚀实验
│   ├── 03_eq22_demo.py          # Eq.22 独立演示
│   ├── 04_burke_demo.py         # Burke 插值演示
│   └── 05_quick_test.py         # 快速验证（推荐首次使用）
│
├── outputs/                     # 训练产物（自动生成）
│   ├── checkpoints/
│   │   └── physics_ann.pt       # 已训练的 ANN 模型权重
│   ├── results/
│   │   └── training_results.yaml  # 详细数值结果
│   └── figures/                 # 分析图表（6张 PNG）
│
└── notebooks/                   # Jupyter 预留目录
```

---

## 六、运行模式说明

### 6.1 训练 Pipeline

```bash
# 完整训练（推荐生产环境）
python -m src.pipeline.main --mode full

# 仅训练（跳过烧蚀）
python -m src.pipeline.main --mode train

# 烧蚀实验（对比各模块贡献）
python -m src.pipeline.main --mode ablation

# 快速验证（减少迭代，适合调试）
python -m src.pipeline.main --mode quick

# 最小演示（最快完成）
python -m src.pipeline.main --mode demo
```

**各模式参数对比：**

| 模式 | ANN epochs | GAN epochs | SR generations | 适用场景 |
|------|-----------|-----------|---------------|---------|
| `full` | 500 | 2000 | 20 | 生产部署 |
| `train` | 500 | 2000 | — | 仅重训模型 |
| `ablation` | 500 | 2000 | 20 | 学术对比实验 |
| **`quick`** | **100** | **500** | **10** | **开发调试** |
| **`demo`** | **30** | **100** | **5** | **快速演示** |

### 6.2 可选参数

```bash
python -m src.pipeline.main [选项]

--config config.yaml            # 配置文件路径
--mode full                     # 运行模式
--no-gan                        # 禁用 GAN 增强
--no-physics                    # 禁用物理约束
--no-symbolic                   # 禁用符号回归
```

### 6.3 使用自定义配置

```bash
# 快速测试用精简配置
python -m src.pipeline.main --config config_quick.yaml --mode quick
```

---

## 七、Dashboard 功能页

启动后访问 `http://localhost:8501`，包含以下页面：

| 页面 | 功能 | 说明 |
|------|------|------|
| **数据总览** | 材料统计、温度-强度散点、晶粒分布、原始数据表 | 入口概览页 |
| **物理模型** | Eq.22 公式展示、因子分解、3D 曲面图 | 理论基础可视化 |
| **敏感性分析** | T/E/d 参数扰动响应、等高线热力图 | 输入敏感度量化 |
| **模型对比** | 5 种模型指标柱状图、残差分布、雷达图 | 性能全面对比 |
| **在线预测** | 双模型实时预测、一致性检验、Bland-Altman 图 | 交互式推理 |
| **符号回归** | 白盒公式提取结果、公式文本展示 | 可解释性输出 |

**当前最佳模型性能（已训练）：**

| 模型 | RMSE (MPa) | MAE (MPa) | R² |
|------|-----------|----------|-----|
| **Physics-Informed ANN** | **28.96** | **23.42** | **0.982** |
| RandomForest | 30.41 | 30.16 | 0.979 |
| SVR | 68.00 | 65.25 | 0.895 |
| Standard MLP | 113.64 | 108.37 | 0.707 |
| GradientBoosting | 142.10 | 111.61 | 0.542 |

---

## 八、常见问题排查

### Q1: 端口被占用
```bash
# Windows
netstat -ano | findstr :8501
taskkill /PID <PID号> /F

# Linux/macOS
lsof -i :8501
kill -9 <PID>
```

### Q2: ModuleNotFoundError
```bash
# 重新安装依赖
pip install -r requirements.txt

# 如果是 torch 版本问题
pip install --upgrade torch torchvision
```

### Q3: 训练失败 "validation set is too small"
- 这是小数据集正常现象，已修复（关闭 early_stopping）
- 如遇此问题请确保使用最新代码

### Q4: Dashboard 显示空白或报错
1. 检查 `outputs/checkpoints/physics_ann.pt` 是否存在
2. 如不存在，先运行训练：`python -m src.pipeline.main --mode full`
3. 检查 `data/all_materials.csv` 和 `config.yaml` 是否存在

### Q5: 页面加载慢
- 首次加载会触发模型推理缓存，后续访问秒开
- 如持续卡顿，可尝试：`streamlit run app.py --server.maxMessageSize 512`

### Q6: 图表中文显示为方框 □□（字体缺失）
**原因**：目标电脑没有安装中文字体（SimHei / 微软雅黑等），matplotlib 无法渲染中文。

**解决方案（任选一种）**：

| 方法 | 操作 | 适用场景 |
|------|------|---------|
| **A. 安装系统字体** | Windows 通常自带微软雅黑；Linux: `sudo apt install fonts-noto-cjk` | 有管理员权限 |
| **B. 项目内嵌字体** | ① 下载 [NotoSansSC-Regular.otf](https://github.com/googlefonts/noto-cjk/releases) <br> ② 放入项目 `fonts/` 目录 | 推荐，最稳妥 |
| **C. Windows 手动安装** | 下载 SimHei.ttf → 双击 → "安装" | Windows 快速修复 |

**方法 B 详细步骤**：
```bash
# 1. 创建 fonts 目录
mkdir fonts

# 2. 下载思源黑体（或从 Windows C:\Windows\Fonts\ 复制 simsun.ttc / msyh.ttc）
#    推荐下载地址: https://github.com/googlefonts/noto-cjk/releases
#    文件: NotoSansSC-Regular.otf (约 6-17MB)

# 3. 放入后重启 Dashboard 即可自动识别
```

程序启动时会自动检测可用字体并给出提示。

---

## 九、远程部署（可选）

### 9.1 局域网访问

```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
# 其他设备通过 http://<本机IP>:8501 访问
```

### 9.2 云服务器部署（以 CloudBase 为例）

```bash
# 1. 安装 CloudBase CLI
npm install -g @cloudbase/cli

# 2. 登录并初始化
cloudbase login
cloudbase init

# 3. 部署 Streamlit 应用
# 需要配置 serverless 函数或 Docker 环境
# 推荐使用 Dockerfile 方式（见下方）
```

### 9.3 Docker 部署

创建 `Dockerfile`：

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", \
     "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]
```

构建与运行：

```bash
# 构建
docker build -t physics-ann-dashboard .

# 运行
docker run -d -p 8501:8501 --name dashboard physics-ann-dashboard

# 浏览器打开 http://localhost:8501
```

### 9.4 Nginx 反向代理（生产环境推荐）

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;

        # WebSocket 支持（Streamlit 需要）
        proxy_read_timeout 86400s;
        proxy_send_timeout 86400s;
    }
}
```

---

## 十、安全注意事项

| 项目 | 建议 |
|------|------|
| **生产部署** | 务必设置 `--server.headless true`，禁用菜单栏 |
| **认证** | 使用 Streamlit Authenticator 或 Nginx Basic Auth |
| **HTTPS** | 配置 SSL 证书（Let's Encrypt 免费方案）|
| **防火墙** | 默认仅开放必要端口 |
| **数据隐私** | `all_materials.csv` 包含公开学术数据，无敏感信息 |

---

## 十一、技术支持

如遇到问题，请按以下顺序排查：

1. 查看 `streamlit.log` 日志文件
2. 确认 Python 版本 >= 3.10
3. 确认所有依赖正确安装：`pip check`
4. 确认训练已完成且 `outputs/checkpoints/physics_ann.pt` 存在
5. 尝试清除缓存重启：删除 `__pycache__/` 目录后重新启动

---

*本文档随项目同步更新。如有疑问请参考 README.md 或查看源码注释。*
