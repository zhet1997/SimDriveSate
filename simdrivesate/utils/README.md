# Utils 模块说明

本模块提供SimDriveSate项目的通用工具功能。

## 模块结构

```
utils/
├── __init__.py              # 模块导出
├── visualization.py         # 可视化工具
├── file_utils.py            # 文件操作工具
├── postprocessing.py        # 数据后处理工具（新增）
├── dataset_packaging.py     # 数据集打包工具（新增）
└── README.md               # 本文件
```

## 功能模块

### 1. 可视化工具 (`visualization.py`)

布局结果可视化功能。

**主要函数:**
- `visualize_layout()` - 可视化布局结果
- `visualize_layout_from_json()` - 从JSON文件加载并可视化

### 2. 文件操作 (`file_utils.py`)

JSON文件读写功能。

**主要函数:**
- `save_json()` - 保存JSON文件
- `load_json()` - 加载JSON文件

### 3. 数据后处理 (`postprocessing.py`) 🆕

单个样本的数据预处理功能。

**主要函数:**
- `convert_cooling_mask_to_sdf()` - 冷却掩模转符号距离场
- `generate_coordinate_grids()` - 生成物理坐标网格
- `preprocess_sample_data()` - 预处理单个样本
- `validate_sample_files()` - 验证样本文件完整性
- `validate_sample_data()` - 验证样本数据有效性
- `batch_preprocess_samples()` - 批量预处理样本

**使用场景:**
- 为样本生成SDF和坐标网格
- 数据验证和质量检查
- 批量预处理大规模数据集

### 4. 数据集打包 (`dataset_packaging.py`) 🆕

批量收集并打包数据集为机器学习格式。

**主要函数:**
- `get_existing_sample_ids()` - 扫描样本ID
- `analyze_boundary_temperatures()` - 分析温度分布
- `process_single_sample_for_ml()` - 处理为ML格式
- `collect_and_package_dataset()` - 批量打包数据集
- `load_h5_dataset()` - 加载H5数据集

**支持的格式:**
- HDF5 (`.h5`) - 推荐用于Python/深度学习
- MAT (`.mat`) - 兼容MATLAB

**使用场景:**
- 将生成的样本批量打包为训练集
- 数据集分割（训练/验证/测试）
- 数据集统计分析

## 快速开始

### 后处理单个样本

```python
from simdrivesate.utils import preprocess_sample_data

success, message, data = preprocess_sample_data(
    sample_dir="./samples/sample_0001",
    generate_sdf=True,
    generate_coords=True
)
```

### 批量打包数据集

```python
from simdrivesate.utils import collect_and_package_dataset

stats = collect_and_package_dataset(
    root_dir="./samples",
    output_dir="./packaged_data",
    dataset_name="heat_dataset",
    save_h5=True,
    save_mat=True
)
```

### 使用命令行工具

```bash
# 打包数据集
python scripts/package_dataset.py \
    --input ./samples \
    --output ./packaged_data \
    --name my_dataset \
    --preprocess

# 查看帮助
python scripts/package_dataset.py --help
```

## 数据格式

### 输入样本结构

```
sample_XXXX/
├── sample_info.json      # 配置信息
├── temperature.npy       # 温度场
├── heat_source.npy       # 热源矩阵
├── sdf.npy              # 元件SDF
├── cooling_sdf.npy      # 散热窗SDF (预处理生成)
├── coord_x.npy          # X坐标 (预处理生成)
└── coord_y.npy          # Y坐标 (预处理生成)
```

### 输出数据集格式

**H5格式:**
```
dataset.h5
├── inputs: (N, 256, 256, 6)
├── outputs: (N, 256, 256, 1)
├── sample_ids: (N,)
├── boundary_temperatures: (N,)
└── attributes (元数据)
```

## 设计改进

相比原始的 `backup/dataset_collection.py`，新版本具有以下改进：

### ✅ 模块化设计

- **后处理** 和 **打包** 功能分离
- 职责单一，易于维护和测试

### ✅ 可配置性

- 支持自定义输入/输出通道
- 可选的数据验证和预处理
- 灵活的输出格式选择

### ✅ 数据策略改进

- **统一边界温度策略** - 消除cooling_temp稀疏数据问题
- 支持中心原点和角点原点坐标系
- 可扩展的通道配置

### ✅ 工程实践

- 使用 `logging` 替代 `print`
- 完整的类型注解
- 详细的文档字符串
- 单元测试覆盖

### ✅ 用户体验

- 命令行工具支持
- 进度条显示（tqdm）
- 详细的日志文件
- 示例代码和文档

## 兼容性

**Python版本:** 3.8+

**依赖库:**
- numpy
- h5py
- scipy
- tqdm
- matplotlib (用于可视化)

## 更多文档

- [数据集打包完整指南](../../../docs/DATASET_PACKAGING_GUIDE.md)
- [示例代码](../../../examples/dataset_packaging_example.py)
- [测试用例](../../../tests/test_utils/)

## 贡献

本模块从 `backup/dataset_collection.py` 重构而来，保留了核心功能并进行了现代化改进。

**重构日期:** 2025-10

**主要改进:**
- 模块化架构
- 可配置的数据处理流程
- 统一边界温度策略
- 完整的测试和文档

