# SAGDFN: Scalable Adaptive Graph Diffusion Forecasting Network

基于可扩展自适应图扩散网络的交通流量预测算法

## 项目简介

本项目实现了SAGDFN模型用于交通流量预测。核心改进：将原模型的MLP解码器替换为GRU，增强对交通流量周期性与突变性的时序建模能力；同时通过自适应图结构学习 + 稀疏注意力机制降低计算复杂度。

## 项目结构

```
SAGDFN/
├── train.py                    # 训练入口
├── configs/
│   ├── metr-la.yaml            # METR-LA数据集配置
│   └── carpark.yaml            # Carpark1918数据集配置
├── src/
│   ├── models/
│   │   ├── sagdfn.py           # SAGDFN模型（自适应图学习+DCGRU编码器-解码器）
│   │   ├── lstm.py             # LSTM基线模型
│   │   ├── cell.py             # DCGRU Cell（扩散卷积GRU单元）
│   │   └── loss.py             # 损失函数（MAE/MAPE/RMSE/MSE + mask）
│   ├── data.py                 # 数据加载与预处理
│   ├── train.py                # 训练器（训练循环、评估、checkpoint）
│   ├── evaluate.py             # 统一评估框架
│   └── utils.py                # 工具函数（DataLoader、图矩阵、日志）
├── scripts/
│   ├── generate_training_data.py  # 数据预处理（HDF5 → .npz）
│   └── gen_adj_mx.py           # 邻接矩阵生成
├── data/                       # 数据集目录（需自行准备）
└── outputs/
    ├── models/                 # 模型checkpoint
    ├── results/                # 预测结果
    └── logs/                   # 训练日志 + TensorBoard
```

## 快速开始

### 环境安装

```bash
pip install -r requirements.txt
```

### 数据准备

METR-LA和Carpark1918数据集需放入`data/`目录，运行预处理脚本：

```bash
python scripts/generate_training_data.py --output_dir=data/METR-LA --traffic_df_filename=data/metr-la.h5
python scripts/generate_training_data.py --output_dir=data/CARPARK --traffic_df_filename=data/carpark_05_06.h5
```

### 训练

```bash
# METR-LA (207 nodes, GRU decoder)
python train.py --config_filename configs/metr-la.yaml

# Carpark1918 (1918 nodes, MLP decoder, sparse graph mode)
python train.py --config_filename configs/carpark.yaml

# CPU训练
python train.py --config_filename configs/metr-la.yaml --use_cpu_only
```

### 评估

训练完成后模型保存在`outputs/models/`，评估指标包括：
- MAE / RMSE / MAPE（总体）
- 15min / 30min / 60min 分步长MAE

## 模型架构

```
输入: (T, B, N*input_dim)
  │
  ├─→ Node Embedding → MLP → BatchNorm
  │         │
  │         ├─→ [Significant Neighbor Sampling] (N≥1600时)
  │         │
  │         └─→ Multi-Head Attention → Learned Adjacency
  │                    │
  ├─→ Encoder (Stacked DCGRU) ──→ Hidden State
  │                                    │
  └─→ Decoder ─────────────────────────┘
       │  (DCGRU + GRU/MLP Projection)
       ▼
  输出: (H, B, N*output_dim)
```

## 关键改进

1. **解码器重构**：MLP → GRU，增强时序建模（对周期性和突变性）
2. **超参数优化**：嵌入维度200→500，RNN层数1→3
3. **稀疏注意力**：显著邻居采样 + α-entmax稀疏激活，支持大规模路网

## Baseline对比

| 模型 | 类型 | 说明 |
|------|------|------|
| SAGDFN-GRU | 本文模型 | 自适应图学习 + GRU解码器 |
| SAGDFN-MLP | 消融 | 自适应图学习 + MLP解码器（原版） |
| LSTM | 深度学习 | 标准编码器-解码器LSTM（无图结构） |

## 论文引用

本工作基于中山大学2025届毕业论文《基于可扩展自适应图扩散网络的交通流量预测算法》。
