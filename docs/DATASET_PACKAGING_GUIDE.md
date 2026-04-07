# 数据集后处理与打包指南

本指南介绍如何使用新增的数据集后处理和打包功能。

## 概述

数据集处理流程分为两个主要阶段：

1. **后处理阶段** (`postprocessing.py`) - 对单个样本进行预处理
2. **打包阶段** (`dataset_packaging.py`) - 批量收集并打包所有样本

## 功能模块

### 1. 后处理模块 (`simdrivesate.utils.postprocessing`)

提供单个样本的数据预处理功能。

#### 主要功能

- **`convert_cooling_mask_to_sdf`** - 将冷却掩模转换为符号距离场
- **`generate_coordinate_grids`** - 生成物理坐标网格
- **`preprocess_sample_data`** - 预处理单个样本
- **`validate_sample_data`** - 验证样本数据有效性
- **`batch_preprocess_samples`** - 批量预处理所有样本

#### 使用示例

```python
from pathlib import Path
from simdrivesate.utils import preprocess_sample_data, batch_preprocess_samples

# 预处理单个样本
sample_dir = Path("./heat_dataset/samples/sample_0001")
success, message, data = preprocess_sample_data(
    sample_dir,
    generate_sdf=True,      # 生成cooling_sdf
    generate_coords=True,   # 生成坐标网格
    grid_size=(256, 256),
    coord_origin="center"   # 中心为原点
)

if success:
    print(f"预处理成功: {message}")
    print(f"生成的文件: {data}")

# 批量预处理所有样本
stats = batch_preprocess_samples(
    root_dir=Path("./heat_dataset/samples"),
    sample_pattern="sample_*"
)

print(f"预处理完成: {stats['success']}/{stats['total']}")
```

### 2. 打包模块 (`simdrivesate.utils.dataset_packaging`)

提供数据集批量收集和打包功能。

#### 主要功能

- **`get_existing_sample_ids`** - 扫描并返回所有样本ID
- **`analyze_boundary_temperatures`** - 分析边界温度分布
- **`process_single_sample_for_ml`** - 处理单个样本为机器学习格式
- **`collect_and_package_dataset`** - 批量打包数据集
- **`load_h5_dataset`** - 加载H5格式数据集

#### 使用示例

```python
from pathlib import Path
from simdrivesate.utils import collect_and_package_dataset, load_h5_dataset

# 批量打包数据集
stats = collect_and_package_dataset(
    root_dir=Path("./heat_dataset/samples"),
    output_dir=Path("./packaged_data"),
    dataset_name="heat_dataset_v1",
    validate_samples=True,
    save_h5=True,
    save_mat=True,
    use_uniform_cooling_temp=True  # 使用统一边界温度（推荐）
)

print(f"打包完成: {stats['successful_saves']}/{stats['total_samples']}")

# 加载已打包的数据集
dataset = load_h5_dataset(
    h5_file=Path("./packaged_data/heat_dataset_v1.h5"),
    load_metadata=True
)

print(f"数据集大小: {dataset['inputs'].shape}")
print(f"样本数: {len(dataset['sample_ids'])}")
print(f"元数据: {dataset['metadata']}")
```

## 命令行工具

### `package_dataset.py` - 数据集打包脚本

提供命令行接口用于批量打包数据集。

#### 基本用法

```bash
# 基本打包
python scripts/package_dataset.py \
    --input ./heat_dataset/samples \
    --output ./packaged_data

# 指定数据集名称
python scripts/package_dataset.py \
    --input ./heat_dataset/samples \
    --output ./packaged_data \
    --name my_dataset

# 指定样本范围（样本ID: 0-99）
python scripts/package_dataset.py \
    --input ./heat_dataset/samples \
    --output ./packaged_data \
    --start 0 \
    --end 100

# 在打包前先预处理
python scripts/package_dataset.py \
    --input ./heat_dataset/samples \
    --output ./packaged_data \
    --preprocess

# 跳过数据验证
python scripts/package_dataset.py \
    --input ./heat_dataset/samples \
    --output ./packaged_data \
    --no-validate

# 仅保存h5格式
python scripts/package_dataset.py \
    --input ./heat_dataset/samples \
    --output ./packaged_data \
    --format h5

# 显示详细日志
python scripts/package_dataset.py \
    --input ./heat_dataset/samples \
    --output ./packaged_data \
    --verbose
```

#### 完整参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input`, `-i` | 样本数据根目录（必需） | - |
| `--output`, `-o` | 输出目录（必需） | - |
| `--name` | 数据集名称 | `heat_dataset` |
| `--start` | 起始样本ID（包含） | None（全部） |
| `--end` | 结束样本ID（不包含） | None（全部） |
| `--preprocess` | 在打包前先预处理样本 | False |
| `--no-validate` | 跳过数据验证 | False（默认验证） |
| `--format` | 输出格式（all/h5/mat） | `all` |
| `--uniform-cooling-temp` | 使用统一边界温度 | True（推荐） |
| `--verbose`, `-v` | 显示详细日志 | False |

## 数据格式说明

### 输入数据结构

每个样本目录应包含以下文件：

```
sample_XXXX/
├── sample_info.json      # 样本配置信息（必需）
├── temperature.npy       # 温度场数据（必需）
├── heat_source.npy       # 热源矩阵（必需）
├── sdf.npy              # 元件SDF（可选，用于ML）
├── cooling_sdf.npy      # 散热窗SDF（可选，预处理生成）
├── cooling_mask.npy     # 散热窗掩模（可选，用于生成SDF）
├── coord_x.npy          # X坐标网格（可选，预处理生成）
└── coord_y.npy          # Y坐标网格（可选，预处理生成）
```

### 输出数据格式

#### H5格式 (`*.h5`)

```python
dataset.h5
├── inputs              # shape: (N, 256, 256, 6)
│   ├── Channel 0: component_sdf
│   ├── Channel 1: component_power
│   ├── Channel 2: cooling_sdf
│   ├── Channel 3: cooling_temp
│   ├── Channel 4: coord_x
│   └── Channel 5: coord_y
├── outputs             # shape: (N, 256, 256, 1)
│   └── Channel 0: temperature
├── sample_ids          # shape: (N,)
├── boundary_temperatures  # shape: (N,)
└── attributes (metadata)
    ├── description
    ├── input_channels
    ├── output_channels
    ├── total_samples
    ├── grid_size
    ├── boundary_temp_mean
    ├── boundary_temp_std
    └── ...
```

#### MAT格式 (`*.mat`)

兼容MATLAB的数据格式，包含相同的数据字段。

## 数据处理策略

### Cooling Temperature 策略

项目支持两种处理策略：

1. **统一边界温度（推荐）** - `use_uniform_cooling_temp=True`
   - cooling_temp通道填充统一的`boundary_temperature`值
   - 消除稀疏数据问题（旧版99.9%为0）
   - 更符合物理意义和机器学习需求

2. **掩模填充（旧版）** - `use_uniform_cooling_temp=False`
   - 仅在`cooling_mask==1`的区域填充温度
   - 其他区域为0
   - 可能导致数据稀疏

### 坐标系统

- **中心原点** (`coord_origin="center"`)：推荐，中心点为(0, 0)
- **角点原点** (`coord_origin="corner"`)：左下角为(0, 0)

## 数据验证

自动验证包括：

- ✓ 文件完整性检查
- ✓ 数据形状验证（256×256）
- ✓ 温度范围检查（<420K）
- ✓ NaN/Inf检测
- ✓ SDF值范围检查

## 完整工作流示例

```bash
# 1. 生成数据集（假设已完成）
python scripts/generate_data.py --samples 100 --output ./heat_dataset

# 2. 预处理样本（可选，如果需要SDF和坐标网格）
python scripts/package_dataset.py \
    --input ./heat_dataset/samples \
    --output ./packaged_data \
    --name heat_dataset_100 \
    --preprocess \
    --verbose

# 3. 打包数据集
python scripts/package_dataset.py \
    --input ./heat_dataset/samples \
    --output ./packaged_data \
    --name heat_dataset_100 \
    --format all

# 4. 使用数据集（Python）
from simdrivesate.utils import load_h5_dataset

dataset = load_h5_dataset("./packaged_data/heat_dataset_100.h5")
X = dataset['inputs']   # shape: (100, 256, 256, 6)
y = dataset['outputs']  # shape: (100, 256, 256, 1)
```

## 注意事项

1. **内存占用**：打包大规模数据集（>1000样本）时注意内存占用
2. **文件大小**：256×256×6通道的数据集约为1.5MB/样本
3. **数据验证**：首次打包建议启用验证，后续可跳过以加速
4. **预处理缓存**：预处理结果会保存到样本目录，避免重复计算

## 故障排查

### 常见问题

**Q: 提示"缺少文件: cooling_sdf.npy"**

A: 使用`--preprocess`选项先预处理样本，或手动生成SDF文件

**Q: 打包后数据集为空**

A: 检查样本目录结构和文件完整性，使用`--verbose`查看详细日志

**Q: 内存不足错误**

A: 分批打包，使用`--start`和`--end`参数限制样本范围

## 与旧版本的差异

| 特性 | 旧版本 (`dataset_collection.py`) | 新版本 |
|------|----------------------------------|--------|
| 模块化 | 单文件 | 分离为`postprocessing`和`packaging` |
| 接口 | 函数调用 | 函数 + 命令行工具 |
| Cooling temp | 仅支持掩模填充 | 支持统一填充（推荐） |
| 数据验证 | 基本检查 | 完整验证 + 范围检查 |
| 日志记录 | print语句 | logging模块 |
| 可扩展性 | 固定通道 | 可配置通道 |

## 参考资料

- [数据生成指南](./DATA_GENERATION_GUIDE.md)
- [API文档](./API_REFERENCE.md)
- [示例代码](../examples/)

