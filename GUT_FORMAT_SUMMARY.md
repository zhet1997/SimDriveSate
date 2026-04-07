# G-U-T 数据打包格式说明

## 概述

数据集打包已重构为新的 G-U-T 格式，将数据分为三个独立的数据块存储在单个 H5 文件中。

## 数据结构

### H5 文件结构

```
dataset.h5
├── G: (N, H, W, 4) - float32      # 通用全场参数
├── U: (N, H, W, k) - float32      # 功率调制SDF
├── T: (N, H, W, 1) - float32      # 温度场（可选）
├── sample_ids: (N,) - int32       # 样本ID
└── attrs:                          # 元数据
    ├── num_samples: int
    ├── grid_size: "HxW"
    ├── G_channels: 4
    ├── U_channels: k
    └── T_channels: 1 or 0
```

### 数据块详细说明

#### G 数据 - 通用全场参数 (N, H, W, 4)

4个通道的固定顺序：

1. **cooling_sdf** - 散热窗符号距离场
   - 来源：`cooling_sdf.npy`
   - 类型：float32

2. **cooling_temp** - 散热窗边界温度场
   - 来源：从 `sample_definition.json` 读取 `boundary_temperature` 常数，填充全场
   - 类型：float32

3. **coord_x** - X坐标场
   - 来源：`coord_x.npy`
   - 类型：float32

4. **coord_y** - Y坐标场
   - 来源：`coord_y.npy`
   - 类型：float32

#### U 数据 - 功率调制SDF (N, H, W, k)

- **pmsdf** - 功率调制符号距离场
  - 来源：`pmsdf.npy` (k=1) 或 `pmsdf_Nc.npy` (k=N)
  - 类型：float32
  - 通道数 k：由文件决定，所有样本必须一致

#### T 数据 - 温度场 (N, H, W, 1)

- **temperature** - 温度分布
  - 来源：`temperature.npy`
  - 类型：float32
  - 可选：使用 `--no-temperature` 参数时不包含此数据块

## 使用方法

### 1. 打包数据集

```bash
# 基本用法
python scripts/dataset_packaging_split.py \
    --input_dir ./my_dataset/samples \
    --output_dir ./packaged_data

# 完整参数
python scripts/dataset_packaging_split.py \
    --input_dir ./my_dataset/samples \
    --output_dir ./packaged_data \
    --dataset_name my_heat_dataset \
    --verbose

# 不包含温度场
python scripts/dataset_packaging_split.py \
    --input_dir ./my_dataset/samples \
    --output_dir ./packaged_data \
    --no-temperature
```

### 2. 加载数据集

```python
from simdrivesate.utils import load_h5_dataset

# 加载数据集
dataset = load_h5_dataset('packaged_data/heat_dataset.h5')

# 访问数据
G_data = dataset['G']  # (N, H, W, 4)
U_data = dataset['U']  # (N, H, W, k)
T_data = dataset['T']  # (N, H, W, 1) or None
sample_ids = dataset['sample_ids']  # (N,)

# 访问元信息
num_samples = dataset['num_samples']
grid_size = dataset['grid_size']
channels = dataset['channels']  # {'G': 4, 'U': k, 'T': 1}

# 访问单个样本
sample_0_G = G_data[0]  # (H, W, 4)
sample_0_U = U_data[0]  # (H, W, k)
sample_0_T = T_data[0] if T_data is not None else None  # (H, W, 1)
```

### 3. 处理单个样本

```python
from pathlib import Path
from simdrivesate.utils import process_single_sample

sample_dir = Path("./my_dataset/samples/sample_0000")

# 处理样本
G_data, U_data, T_data, success, message = process_single_sample(
    sample_dir, 
    require_temperature=True
)

if success:
    print(f"G: {G_data.shape}")  # (H, W, 4)
    print(f"U: {U_data.shape}")  # (H, W, k)
    print(f"T: {T_data.shape}")  # (H, W, 1)
else:
    print(f"处理失败: {message}")
```

## 修改的文件

### 1. `simdrivesate/utils/dataset_packaging.py`

**修改内容：**
- 重写 `process_single_sample()` - 返回G-U-T三个数据块
- 重写 `collect_and_package_dataset()` - 创建G-U-T格式的H5文件
- 重写 `load_h5_dataset()` - 加载G-U-T格式
- 删除 `validate_sample_data()` - 在处理时直接验证
- 简化代码结构和日志输出

**关键改变：**
- 函数签名简化，移除复杂的通道配置参数
- 直接硬编码G-U-T数据结构
- 移除冗余的元数据和日志文件

### 2. `scripts/dataset_packaging_split.py`

**修改内容：**
- 完全重写为G-U-T格式
- 简化命令行参数
- 添加 `check_pmsdf_consistency()` 函数检查通道一致性
- 简化主流程和输出

**参数变化：**
- 保留：`--input_dir`, `--output_dir`, `--dataset_name`, `--verbose`
- 新增：`--no-temperature` (替代 `--inputs-only`)
- 移除：`--save_h5` (总是保存H5)

## 验证

运行测试脚本验证功能：

```bash
python test_gut_packaging.py
```

测试包括：
1. 单个样本处理功能
2. H5文件加载和数据访问
3. 数据类型和形状验证

## 注意事项

1. **PMSDF通道一致性**：所有样本的PMSDF通道数必须一致，否则打包会失败
2. **数据类型**：所有数据统一为 float32
3. **维度顺序**：统一为 (N, H, W, C) 格式
4. **必需文件**：每个样本目录必须包含：
   - `sample_definition.json`
   - `cooling_sdf.npy`
   - `coord_x.npy`
   - `coord_y.npy`
   - `pmsdf*.npy`
   - `temperature.npy` (可选，取决于 `--no-temperature` 参数)

## 与旧格式的区别

| 特性 | 旧格式 | 新格式 (G-U-T) |
|------|--------|----------------|
| 数据组织 | inputs/outputs | G/U/T三数据块 |
| 通道配置 | 灵活可配置 | 固定结构 |
| 元数据 | 详细复杂 | 简化精简 |
| 日志 | 详细日志文件 | 简洁控制台输出 |
| cooling_temp | 作为input通道之一 | G数据第2通道 |
| component_sdf | 与其他通道混合 | 独立为U数据(pmsdf) |

## 优势

1. **结构清晰**：G（全局参数）、U（元件信息）、T（输出）分离
2. **代码简洁**：移除冗余功能，专注核心打包
3. **易于使用**：固定结构，无需复杂配置
4. **灵活性**：支持可变的pmsdf通道数
5. **兼容性**：保持与现有样本目录结构兼容

