# 简化版数据增强使用指南

## 概述

新的简化版数据增强脚本提供了更直观、易用的配置方式，适用于标准化的热传导数据集。

## 快速开始

### 1. 准备配置文件

使用 `configs/aug_config_simple.yaml`，直接编辑即可：

```yaml
# 通道映射（对应 inputs 的通道索引）
channel_mapping:
  component_power: 0
  component_sdf: 1
  cooling_temp: 2
  coord_x: 3
  coord_y: 4
  cooling_sdf: 5

# 量纲指数 [M, L, t, T]
dim_exponents:
  component_power: [1, 0, -3, 0]  # W/m²
  component_sdf: [0, 1, 0, 0]     # m
  cooling_temp: [0, 0, 0, 1]      # K
  # ... 其他通道

# 特征提取方式
q0_extraction:
  component_power: mean  # 功率密度场取平均
  component_sdf: max     # SDF场取最大值
  # ... 其他通道

# 物理边界
bounds:
  component_power: [100.0, 1500.0]
  component_sdf: [0.01, 0.20]
  # ... 其他通道
```

### 2. 运行增强

```bash
python scripts/augment_h5_simple.py \
    --input local_data/my_dataset.h5 \
    --output local_data/my_dataset_augmented.h5 \
    --config configs/aug_config_simple.yaml \
    --n_samples 1000
```

### 3. 查看结果

```python
import h5py

with h5py.File('local_data/my_dataset_augmented.h5', 'r') as f:
    print(f"原始样本数: {f.attrs['n_original_samples']}")
    print(f"增强样本数: {f.attrs['n_augmented_samples']}")
    print(f"总样本数: {f['inputs'].shape[0]}")
```

---

## 新旧版本对比

### 配置文件对比

| 特性 | 旧版 (aug_satellite_template.yaml) | 新版 (aug_config_simple.yaml) |
|------|-----------------------------------|------------------------------|
| **嵌套层级** | 3-4层 | 1-2层 |
| **可读性** | 需要理解 h5/source/indices 结构 | 直接映射，一目了然 |
| **修改难度** | 中等 | 简单 |
| **配置行数** | ~65行 | ~130行（含详细注释） |
| **纯配置** | ~40行 | ~50行 |

#### 旧版示例（复杂）
```yaml
channels:
  - name: component_power
    dim_exponents: [1, 0, -3, 0]
    h5:
      source: inputs        # ← 需要理解这一层
      indices: 0
      reduce_spatial: mean
    bounds: [100, 1500]
```

#### 新版示例（简洁）
```yaml
channel_mapping:
  component_power: 0        # ← 直接映射

dim_exponents:
  component_power: [1, 0, -3, 0]

q0_extraction:
  component_power: mean

bounds:
  component_power: [100, 1500]
```

---

### 代码对比

| 特性 | 旧版 (augment_h5.py) | 新版 (augment_h5_simple.py) |
|------|----------------------|----------------------------|
| **代码行数** | ~400行 | ~440行 |
| **核心逻辑** | ~200行 | ~150行 |
| **配置解析** | 复杂（需处理嵌套） | 简单（直接读取） |
| **依赖** | h5py, yaml, numpy | h5py, yaml, numpy |
| **灵活性** | 高（支持metadata等） | 中（仅支持inputs通道） |

---

## 适用场景

### 使用新版（简化版）

✅ **适合**：
- 标准化的热传导数据集
- 所有特征都在 `inputs` 中
- 通道顺序固定
- 配置需要频繁修改

❌ **不适合**：
- 需要从 `metadata` 提取特征（如边界温度是每个样本不同）
- 需要多通道聚合（如 indices: [5,6,7]）
- 数据格式不规范

### 使用旧版（通用版）

✅ **适合**：
- 复杂的数据结构
- 需要从 `metadata` 提取
- 需要多通道聚合
- 需要更灵活的配置

---

## 迁移指南

### 从旧版迁移到新版

1. **识别通道映射**
   ```yaml
   # 旧版
   - name: component_power
     h5:
       indices: 0
   
   # 新版
   channel_mapping:
     component_power: 0
   ```

2. **提取量纲指数**
   ```yaml
   # 旧版
   - name: component_power
     dim_exponents: [1, 0, -3, 0]
   
   # 新版
   dim_exponents:
     component_power: [1, 0, -3, 0]
   ```

3. **提取归约方式**
   ```yaml
   # 旧版
   h5:
     reduce_spatial: mean
   
   # 新版
   q0_extraction:
     component_power: mean
   ```

4. **提取边界**
   ```yaml
   # 旧版
   bounds: [100, 1500]
   
   # 新版
   bounds:
     component_power: [100.0, 1500.0]
   ```

---

## 配置参数详解

### 1. channel_mapping
**作用**：定义通道名称到 inputs 索引的映射

**格式**：
```yaml
channel_mapping:
  channel_name: index
```

**示例**：
```yaml
channel_mapping:
  component_power: 0    # inputs[:, :, :, 0] (NHWC)
  component_sdf: 1      # inputs[:, :, :, 1]
```

---

### 2. dim_exponents
**作用**：定义每个通道的量纲指数

**格式**：`[M, L, t, T]` - 质量、长度、时间、温度

**常见量纲**：
```yaml
dim_exponents:
  component_power: [1, 0, -3, 0]   # W/m² = kg/s³
  component_sdf: [0, 1, 0, 0]      # m
  cooling_temp: [0, 0, 0, 1]       # K
  coord_x: [0, 1, 0, 0]            # m
```

---

### 3. q0_extraction
**作用**：定义如何从2D场提取标量特征值

**可选方式**：
- `mean`: 空间平均值
- `max`: 空间最大值
- `min`: 空间最小值
- `mean_abs`: 绝对值的空间平均值

**示例**：
```yaml
q0_extraction:
  component_power: mean      # 功率密度场的平均值
  component_sdf: max         # SDF场的最大距离
  coord_x: mean_abs          # X坐标的绝对值平均
```

---

### 4. bounds
**作用**：定义物理量的合理范围，用于采样约束

**如何设置**：
1. 基于数据集统计：`mean ± 2~3*std`
2. 基于物理常识：温度 > 0 K
3. 适当放宽：增加数据多样性

**示例**：
```yaml
bounds:
  component_power: [100.0, 1500.0]   # 功率密度 [W/m²]
  component_sdf: [0.01, 0.20]        # SDF [m]（1cm ~ 20cm）
  cooling_temp: [250.0, 300.0]       # 温度 [K]
```

---

### 5. data_format
**作用**：指定 inputs 的通道顺序

**选项**：
- `NHWC`: (batch, height, width, channels) - TensorFlow 默认
- `NCHW`: (batch, channels, height, width) - PyTorch 默认

**示例**：
```yaml
data_format: NHWC
```

---

### 6. sampling
**作用**：控制增强采样的行为

**参数说明**：
```yaml
sampling:
  method: uniform              # uniform | trunc_norm
  box_range: 0.2               # η ∈ [-0.2, 0.2]
  trunc_norm_std: 0.1          # 仅 trunc_norm 使用
  max_trials: 10               # 最大采样尝试次数
  oversample_factor: 3         # 过采样因子（未实现）
  seed: null                   # 随机种子
```

**method 选择**：
- `uniform`: 均匀分布，数据多样性最大
- `trunc_norm`: 截断正态分布，更接近原始分布

---

## 常见问题

### Q1: 如何确定 channel_mapping？

**答**：查看 H5 文件的通道顺序
```python
import h5py
with h5py.File('dataset.h5', 'r') as f:
    print(f['inputs'].shape)  # (N, H, W, C) 或 (N, C, H, W)
    # 假设输出: (1000, 256, 256, 6)
    # 则有 6 个通道，索引为 0-5
```

### Q2: 如何确定 dim_exponents？

**答**：根据物理量的量纲
- 长度 [L] → `[0, 1, 0, 0]`
- 温度 [Θ] → `[0, 0, 0, 1]`
- 功率密度 [M T⁻³] → `[1, 0, -3, 0]`

参考：https://en.wikipedia.org/wiki/Dimensional_analysis

### Q3: 如何确定 bounds？

**答**：使用数据集统计
```python
import h5py
import numpy as np

with h5py.File('dataset.h5', 'r') as f:
    inputs = f['inputs'][:, :, :, 0]  # 第0通道
    
    print(f"均值: {np.mean(inputs):.2f}")
    print(f"标准差: {np.std(inputs):.2f}")
    print(f"最小值: {np.min(inputs):.2f}")
    print(f"最大值: {np.max(inputs):.2f}")
    
    # 建议边界: [mean - 2*std, mean + 2*std]
```

### Q4: 增强样本数量如何选择？

**答**：根据原始样本数量
- 原始 < 1000：增强 2-5 倍
- 原始 1000-5000：增强 1-2 倍
- 原始 > 5000：增强 0.5-1 倍

---

## 总结

新的简化版数据增强脚本：

✅ **优势**：
- 配置简洁直观
- 易于修改和维护
- 代码逻辑清晰
- 适合标准化数据集

⚠️ **限制**：
- 仅支持从 inputs 提取特征
- 不支持多通道聚合
- 输出缩放简化（仅温度场）

📚 **推荐用法**：
- 日常使用：新版（简化版）
- 复杂场景：旧版（通用版）
- 两者可以共存，根据需求选择

