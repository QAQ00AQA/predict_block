# 统一配置使用说明（baseline & MoE 通用）

本目录提供 YAML/JSON 配置，既可用于 baseline 训练，也可用于 MoE 训练。两脚本的参数优先级一致：

默认值 < 配置文件(config) < 命令行(CLI)

也就是说：
- 没写在配置里的项，使用脚本内置默认
- 配置里写了的项，会覆盖默认
- 命令行再传入，会覆盖配置

---

## 顶层结构

```yaml
# 数据集相关
dataset:
  name: QM9 | BP_MP_FP        # 必填：数据集名称。QM9 或自定义 BP/MP/FP 数据集
  root: ./datasets/QM9       # 必填：数据根目录
  target: gap | alpha | mu | MP | BP | FP  # 必填：回归目标名
  one_hot: true               # 可选：是否对原子元素做 one-hot
  pe_types: []                # 可选：位置编码类型列表

# 模型结构（ESA/NSA）
model:
  apply_attention_on: edge|node    # 可选，默认 edge（ESA）
  layer_types: [M, M, M, P, S]     # 可选：M=MAB, S=SAB, P=PMA
  hidden_dims: [128,128,128,128,128]
  num_heads: [8,8,8,8,8]
  graph_dim: 256
  mlp_type: standard|gated_mlp
  mlp_hidden_size: 128
  mlp_layers: 2
  mlp_dropout: 0.0
  use_mlps: true
  norm_type: LN|BN
  pre_or_post: pre|post
  xformers_or_torch_attn: torch|xformers
  sab_dropout: 0.0
  mab_dropout: 0.0
  pma_dropout: 0.0
  attn_residual_dropout: 0.0
  pma_residual_dropout: 0.0

# 训练相关
training:
  seed: 42
  batch_size: 128
  max_epochs: 200
  patience: 30
  precision: bf16|32
  grad_clip: 0.5
  monitor: "Validation MAE"
  lr: 0.001
  weight_decay: 0.001
  regression_loss: mae|mse
  out_path: ./runs/xxx

# MoE 相关（仅在 MoE 训练脚本里使用；填了即可被读到）
moe:
  baseline_ckpt: ./runs/xxx/epochYYY.ckpt          # 必填：MoE 以 baseline 权重启动
  baseline_config_json: ./runs/xxx/hyperparameters.json # 推荐：提供 baseline 的结构快照
  num_experts: 12
  top_k: 3
  aux_weight: 0.01
  freeze_attention: true
  train_output_head: true
```

---

## 运行示例

- Baseline（QM9 gap）
```
python train_esa_qm9_baseline.py --config configs/qm9_gap.yaml
```

- Baseline（自有 MP 数据）
```
python train_esa_qm9_baseline.py --config configs/mp_prediction.yaml
```

- MoE（在上面的 baseline 基础上）
```
# 方法一：把 ckpt 路径写进配置文件 moe: 段
python train_esa_qm9_moe.py --config configs/qm9_gap.yaml

# 方法二：命令行覆盖（优先级最高）
python train_esa_qm9_moe.py --config configs/qm9_gap.yaml \
  --baseline-ckpt "./runs/qm9_gap_baseline/epoch200.ckpt" \
  --baseline-config-json "./runs/qm9_gap_baseline/hyperparameters.json"
```

- 覆盖配置：
```
python train_esa_qm9_baseline.py --config configs/qm9_gap.yaml --lr 5e-4 --batch-size 64
```

---

## 数据加载说明

- QM9：目标名 target 取 {gap, alpha, mu, ...}，脚本自动选择相应一列作为回归目标
- BP_MP_FP：从 datasets/bp_mp_fp 下读取
  - MP -> MP_clean.csv 的列 MeltingPoint
  - BP -> BP_clean.csv 的列 BoilingPoint
  - FP -> FP_clean.csv 的列 FlashPoint
- 所有数据集会按 8:1:1 划分 train/val/test，并对 y 使用 StandardScaler（训练集拟合）

---

## 兼容性

- 无配置文件时，命令行参数行为与原脚本一致
- 有配置文件时：
  - 默认值 < 配置 < 命令行
  - MoE 若未提供 baseline_config_json，也可直接用配置/命令行给出的结构参数进行构建；但仍需 baseline_ckpt 来加载权重

如需新增数据集或字段，请告诉我，我会把映射补齐。

