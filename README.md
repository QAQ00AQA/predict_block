# 🧬 PredictBlock - 分子属性预测与聚类浏览平台

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-0.100+-green.svg" alt="FastAPI">
  <img src="https://img.shields.io/badge/RDKit-2023+-orange.svg" alt="RDKit">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-red.svg" alt="PyTorch">
</p>

基于 ESA (Equivariant Spherical Attention) 模型的分子属性预测系统，支持多种物理化学性质的预测，并提供交互式的分子聚类浏览功能。

## ✨ 功能特性

### 🔬 分子属性预测
- **支持 8 种属性预测**：
  - `ALPHA` - 极化率
  - `MU` - 偶极矩  
  - `GAP` - HOMO-LUMO 能隙
  - `HOMO` - 最高占据分子轨道能量
  - `LUMO` - 最低未占分子轨道能量
  - `BP` - 沸点
  - `FP` - 闪点
  - `MP` - 熔点

- **智能数据源识别**：自动区分实测值与预测值
- **分子结构可视化**：使用 RDKit 生成分子 2D 结构图
- **批量预测**：支持同时预测多个分子

### 🔍 聚类浏览
- **模板分子库**：预置模板分子，快速开始探索
- **近邻搜索**：基于分子特征向量的相似性搜索
- **两种搜索模式**：
  - 簇内搜索：在同一聚类内搜索相似分子
  - 全局搜索：在整个数据库中搜索
- **交互式可视化**：星系图展示分子间的距离关系

## 🛠️ 环境要求

- Python 3.8+
- CUDA（可选，用于 GPU 加速）

## 📦 安装部署

### 1. 克隆仓库

```bash
git clone https://github.com/your-username/predict_block.git
cd predict_block
```

### 2. 创建虚拟环境（推荐）

```bash
# 使用 conda
conda create -n predictblock python=3.10
conda activate predictblock

# 或使用 venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

**注意**：PyTorch 和 PyTorch Geometric 需要根据您的 CUDA 版本安装对应版本：

```bash
# CPU 版本
pip install torch torchvision torchaudio
pip install torch-geometric

# CUDA 11.8 版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric
```

### 4. 准备数据文件

确保以下文件存在于 `dm/` 目录下：
- `kmeans_clusters_with_template2_plus_generated.csv` - 聚类数据文件
- `measured_values_cache.pkl` - 实测值缓存（可选）

确保模型文件存在于 `runs_ori_clean/` 目录下。

### 5. 启动服务

```bash
# 启动后端服务（默认端口 8000）
python -m uvicorn webapp.backend.main:app --host 0.0.0.0 --port 8000

# 或使用热重载模式（开发时推荐）
python -m uvicorn webapp.backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 6. 访问前端

打开浏览器访问：
```
file:///path/to/predict_block/webapp/frontend/index.html
```

或使用简单的 HTTP 服务器：
```bash
cd webapp/frontend
python -m http.server 3000
# 然后访问 http://localhost:3000
```

## 📁 项目结构

```
predict_block/
├── configs/                 # 模型配置文件
├── data_loading/           # 数据加载模块
├── datasets/               # 数据集目录
│   ├── QM9/               # QM9 量子化学数据集
│   └── bp_mp_fp/          # 沸点/熔点/闪点数据集
├── dm/                     # 数据管理与预测模块
│   ├── kmeans_clusters*.csv    # 聚类数据
│   ├── predict_missing_properties.py  # 属性预测脚本
│   └── measured_values_cache.pkl      # 实测值缓存
├── esa/                    # ESA 模型实现
│   ├── models.py          # 模型定义
│   └── train.py           # 训练脚本
├── runs_ori_clean/         # 预训练模型权重
├── utils/                  # 工具函数
├── webapp/                 # Web 应用
│   ├── backend/           # FastAPI 后端
│   │   ├── main.py        # API 入口
│   │   ├── schemas.py     # 数据模型
│   │   └── services/      # 业务逻辑
│   └── frontend/          # 前端页面
│       └── index.html     # 单页应用
├── requirements.txt        # Python 依赖
└── README.md              # 本文件
```

## 🚀 快速开始

### 分子属性预测

1. 打开网页，默认进入「分子预测」页面
2. 在输入框中输入 SMILES 字符串（每行一个，最多 100 个）
3. 点击「开始预测」按钮
4. 查看预测结果，包含分子结构图和各属性值

**示例 SMILES：**
```
CCO
c1ccccc1
CC(=O)O
C1CCCCC1
```

### 聚类浏览

1. 切换到「聚类浏览」页面
2. 从模板列表中选择一个中心分子，或搜索特定分子
3. 选择搜索范围（簇内/全局）
4. 点击「开始探索」查看相似分子
5. 点击任意分子可以以它为中心继续探索

## 🔌 API 接口

### 健康检查
```http
GET /health
```

### 分子属性预测
```http
POST /api/predict
Content-Type: application/json

{
  "smiles": ["CCO", "c1ccccc1"],
  "properties": ["ALPHA", "MU", "GAP", "HOMO", "LUMO", "BP", "FP", "MP"]
}
```

### 获取模板列表
```http
GET /api/templates?limit=50&search=benzene
```

### 聚类近邻搜索
```http
POST /api/clusters
Content-Type: application/json

{
  "centers": ["c1ccccc1"],
  "top_k": 100,
  "scope": "global",
  "include_center": false
}
```

### 获取分子图像
```http
GET /api/molecule/image?smiles=CCO&size=300
```

## ⚙️ 配置说明

### 后端配置

后端 API 地址可在前端页面右上角的设置中修改，默认为 `http://localhost:8000`。

### 模型配置

模型配置文件位于 `configs/` 目录，支持以下属性的预测模型：

| 属性 | 配置文件 | 数据集 |
|------|---------|--------|
| ALPHA | `qm9_alpha.yaml` | QM9 |
| MU | `qm9_mu.yaml` | QM9 |
| GAP | `qm9_gap.yaml` | QM9 |
| BP | `bp_prediction.yaml` | bp_mp_fp |
| FP | `fp_prediction.yaml` | bp_mp_fp |
| MP | `mp_prediction.yaml` | bp_mp_fp |

## 🐛 常见问题

### Q: 启动后端时报错 "Module not found"
A: 请确保在项目根目录下运行命令，并已激活正确的虚拟环境。

### Q: 预测时显示 "Failed to fetch"
A: 请检查后端服务是否正常运行，可以访问 `http://localhost:8000/health` 确认。

### Q: 分子图像无法显示
A: 请确保已安装 RDKit：`pip install rdkit-pypi`

### Q: 聚类浏览时提示 "未找到近邻分子"
A: 该分子可能不在数据库中，请尝试切换到「全局搜索」模式。

### Q: GPU 内存不足
A: 可以尝试减少批量预测的分子数量，或使用 CPU 模式运行。

## 📊 性能说明

- 首次预测时需要加载模型，可能需要 10-30 秒
- 后续预测会使用缓存，速度更快
- 聚类数据在首次访问时加载，约需 5-10 秒

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

1. Fork 本仓库
2. 创建特性分支：`git checkout -b feature/AmazingFeature`
3. 提交更改：`git commit -m 'Add some AmazingFeature'`
4. 推送分支：`git push origin feature/AmazingFeature`
5. 提交 Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 🙏 致谢

- [RDKit](https://www.rdkit.org/) - 化学信息学工具包
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) - 图神经网络库
- [FastAPI](https://fastapi.tiangolo.com/) - 现代 Web 框架

---

<p align="center">
  Made with ❤️ by PredictBlock Team
</p>

