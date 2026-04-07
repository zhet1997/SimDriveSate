# augment_h5_simple.py 使用说明

## 功能概述

`augment_h5_simple.py` 是一个生成 Buckingham π 定理增强参数的脚本。它基于原始数据集和配置文件，为每个样本生成 K 组增强系数（alpha向量），输出为 `.npy` 格式文件，可用于后续的数据增强。

## 主要特性

- **仅生成参数**：只生成增强参数（alpha向量），不生成增强样本
- **输出格式**：`alpha.npy` 文件，形状为 `[N, K, 4]`
  - N = 原始样本数
  - K = 每个样本生成的系数组数
  - 4 = 量纲数 [质量M, 长度L, 时间t, 温度T]
- **物理约束**：通过拒绝采样确保参数满足物理边界

## 使用方法

### 基本命令

```bash
python scripts/augment_h5_simple.py \
    --input dataset.h5 \
    --output alpha.npy \
    --config configs/aug_config_simple.yaml \
    --n_coefficients 8
```

### 命令行参数

| 参数 | 简写 | 必需 | 说明 |
|------|------|------|------|
| `--input` | `-i` | 是 | 输入 H5 文件路径 |
| `--output` | `-o` | 是 | 输出 alpha.npy 文件路径 |
| `--config` | `-c` | 是 | 配置文件路径（YAML格式） |
| `--n_coefficients` | `-n` | 是 | 每个样本要生成的系数组数 |
| `--seed` | - | 否 | 随机种子（可选，用于可重复性） |

### 配置文件格式

配置文件需要包含以下字段：

```yaml
version: 2

# 通道映射（通道名称 -> 通道索引）
channel_mapping:
  power_density: 0
  temp_boundary: 1
  sdf_comp1: 2
  # ...

# 量纲指数 [M, L, t, T]
dim_exponents:
  power_density: [1, -1, -3, 0]    # W/m² = kg·m⁻¹·s⁻³
  temp_boundary: [0, 0, 0, 1]      # K
  sdf_comp1: [0, 1, 0, 0]          # m
  # ...

# q0 提取方法
q0_extraction:
  power_density: mean
  temp_boundary: mean
  sdf_comp1: mean_abs
  # ...

# 物理边界
bounds:
  power_density: [1.0, 1000.0]     # W/m²
  temp_boundary: [200.0, 400.0]    # K
  sdf_comp1: [0.001, 0.1]          # m
  # ...

# 数据格式
data_format: NCHW  # 或 NHWC

# 采样配置
sampling:
  method: uniform           # uniform 或 trunc_norm
  box_range: 0.2           # eta 的盒约束范围 [-r, r]
  max_trials: 10           # 拒绝采样最大尝试次数
  oversample_factor: 3     # 过采样因子
  trunc_norm_std: 0.1      # 截断正态分布标准差（仅当 method=trunc_norm）
```

## 输出说明

### Alpha 参数文件

输出的 `alpha.npy` 文件可以用 NumPy 加载：

```python
import numpy as np

# 加载 alpha 参数
alphas = np.load('alpha.npy')  # shape: [N, K, 4]

# 示例：获取第 i 个样本的第 j 组系数
sample_idx = 0
coeff_idx = 0
alpha = alphas[sample_idx, coeff_idx]  # shape: [4]

# alpha 的四个分量对应：[M, L, t, T]
# 物理量的缩放因子可以通过 alpha 计算：
# - 质量尺度: exp(alpha[0])
# - 长度尺度: exp(alpha[1])
# - 时间尺度: exp(alpha[2])
# - 温度尺度: exp(alpha[3])
```

## 工作流程

脚本执行以下步骤：

1. **加载配置**：读取 YAML 配置文件
2. **构建量纲矩阵**：根据配置构建量纲矩阵 S (4×m)
3. **计算正交基**：计算量纲变换的正交基 B (3×4)
4. **读取数据集**：打开 H5 文件，获取样本数 N
5. **生成参数**：
   - 对每个样本：
     - 提取特征向量 q0
     - 采样 K 组 eta 系数（满足物理约束）
     - 转换为 alpha: α = η @ B
6. **保存结果**：将 alpha 数组保存为 `.npy` 文件

## 示例

### 生成 8 组系数

```bash
python scripts/augment_h5_simple.py \
    --input packaged_data/dataset.h5 \
    --output packaged_data/dataset.alphas.npy \
    --config configs/aug_config_simple.yaml \
    --n_coefficients 8 \
    --seed 42
```

### 验证输出

```python
import numpy as np

# 加载并检查
alphas = np.load('packaged_data/dataset.alphas.npy')
print(f"Alpha 形状: {alphas.shape}")
# 输出: Alpha 形状: (1000, 8, 4)
# 表示 1000 个样本，每个样本 8 组系数，每组 4 个量纲分量

# 统计信息
print(f"Alpha 范围: [{alphas.min():.3f}, {alphas.max():.3f}]")
print(f"Alpha 均值: {alphas.mean():.3f}")
print(f"Alpha 标准差: {alphas.std():.3f}")
```

## 注意事项

1. **内存占用**：所有 alpha 参数会一次性加载到内存中，对于大数据集请注意内存使用
2. **采样失败**：如果物理约束过于严格，部分样本可能无法采样到足够的有效系数，会触发 fallback 机制并输出警告
3. **随机性**：如需可重复结果，请使用 `--seed` 参数
4. **配置验证**：脚本会检查配置文件的必需字段，确保配置正确

## 后续使用

生成的 `alpha.npy` 文件可以配合 `scripts/augment_h5.py` 的 `apply` 命令使用：

```bash
# 应用 alpha 参数生成增强数据集
python scripts/augment_h5.py apply \
    --input-h5 dataset.h5 \
    --alpha-npy dataset.alphas.npy \
    --output-h5 dataset_augmented.h5
```

## 相关文件

- `scripts/augment_h5.py`: 完整的增强工具（生成+应用）
- `configs/augmentation_satellite.yml`: 标准配置文件模板
- `simdrivesate/augmentation/h5_augmentation.py`: 底层采样函数
- `simdrivesate/augmentation/dimensional_analysis.py`: 量纲分析模块

