# 样本定义格式规范 (Sample Definition Format Specification)

**版本**: 1.0  
**日期**: 2025-10-10

## 概述

`sample_definition.json` 是 SimDriveSate 项目的标准中间格式文件，完整定义了一个热传导仿真样本。该文件包含布局信息和求解器参数，仅凭此文件即可重新运行所有计算流程。

### 设计原则

1. **单一真相源（Single Source of Truth）**: 样本的所有定义信息都在此文件中
2. **自包含（Self-contained）**: 包含重现计算所需的所有参数
3. **确定性（Deterministic）**: 所有随机参数在生成时就已确定
4. **可追溯（Traceable）**: 包含版本号、创建时间等元数据
5. **清晰职责（Clear Separation）**: 
   - JSON = 样本定义（输入）
   - .npy 文件 = 计算结果（输出）

## 文件结构

### 顶层字段

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `version` | string | 是 | 格式版本号（当前为 "1.0"） |
| `sample_id` | integer | 是 | 样本ID（非负整数） |
| `created_at` | string | 是 | 创建时间（ISO 8601格式） |
| `layout_domain` | object | 是 | 布局域尺寸 |
| `components` | array | 是 | 元件列表 |
| `cooling_lines` | array | 是 | 散热线列表 |
| `solver_config` | object | 是 | 求解器配置 |
| `units` | object | 是 | 单位信息 |

### layout_domain（布局域）

布局域定义物理空间的尺寸。

```json
"layout_domain": {
  "width": 1.5,   // 宽度（米）
  "height": 1.2   // 高度（米）
}
```

**字段说明**：
- `width`: 布局域宽度（单位：米），必须 > 0
- `height`: 布局域高度（单位：米），必须 > 0

### components（元件列表）

元件列表定义所有发热元件的几何形状、位置和功率。

#### 通用字段

每个元件必须包含以下字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | integer | 元件ID（唯一标识） |
| `shape` | string | 形状类型："rect"、"circle" 或 "capsule" |
| `center` | array[2] | 中心坐标 [x, y]（米） |
| `power` | number | 总功率（瓦特） |

#### 矩形元件 (shape: "rect")

```json
{
  "id": 0,
  "shape": "rect",
  "center": [0.3, 0.4],
  "width": 0.2,
  "height": 0.15,
  "power": 45.5
}
```

额外字段：
- `width`: 矩形宽度（米）
- `height`: 矩形高度（米）

#### 圆形元件 (shape: "circle")

```json
{
  "id": 1,
  "shape": "circle",
  "center": [0.8, 0.6],
  "radius": 0.1,
  "power": 32.0
}
```

额外字段：
- `radius`: 圆半径（米）

#### 胶囊形元件 (shape: "capsule")

```json
{
  "id": 2,
  "shape": "capsule",
  "center": [0.5, 0.8],
  "length": 0.25,
  "width": 0.08,
  "rotation": 0,
  "power": 38.7
}
```

额外字段：
- `length`: 胶囊长度（米）
- `width`: 胶囊宽度（米）
- `rotation`: 旋转角度（0=横向，90=纵向）

### cooling_lines（散热线列表）

散热线定义边界冷却条件。

```json
{
  "id": 0,
  "edge": "bottom",
  "endpoints": [[0.2, 0.0], [0.5, 0.0]],
  "temperature": 285.0
}
```

**字段说明**：
- `id`: 散热线ID
- `edge`: 所在边缘（"top"、"bottom"、"left"、"right"）
- `endpoints`: 端点坐标 [[x1, y1], [x2, y2]]（米）
- `temperature`: 边界温度（开尔文）

### solver_config（求解器配置）

求解器配置定义数值计算的所有参数。

```json
"solver_config": {
  "mesh_size": [256, 256],
  "boundary_temperature": 285.0,
  "thermal_conductivity": 2.5,
  "numerical_tolerance": 1e-8
}
```

**字段说明**：
- `mesh_size`: 网格尺寸 [nx, ny]，必须是正整数
- `boundary_temperature`: 边界温度（开尔文），必须 > 0
- `thermal_conductivity`: 导热系数（W/(m·K)），必须 > 0
- `numerical_tolerance`: 数值容差，用于求解器收敛判断

### units（单位信息）

单位信息明确所有物理量的单位。

```json
"units": {
  "length": "m",
  "temperature": "K",
  "power": "W",
  "thermal_conductivity": "W/(m·K)"
}
```

## 完整示例

```json
{
  "version": "1.0",
  "sample_id": 1,
  "created_at": "2025-10-10T14:30:00.123456",
  "layout_domain": {
    "width": 1.5,
    "height": 1.2
  },
  "components": [
    {
      "id": 0,
      "shape": "rect",
      "center": [0.3, 0.4],
      "width": 0.2,
      "height": 0.15,
      "power": 45.5
    },
    {
      "id": 1,
      "shape": "circle",
      "center": [0.8, 0.6],
      "radius": 0.1,
      "power": 32.0
    },
    {
      "id": 2,
      "shape": "capsule",
      "center": [0.5, 0.8],
      "length": 0.25,
      "width": 0.08,
      "rotation": 0,
      "power": 38.7
    }
  ],
  "cooling_lines": [
    {
      "id": 0,
      "edge": "bottom",
      "endpoints": [[0.2, 0.0], [0.5, 0.0]],
      "temperature": 285.0
    },
    {
      "id": 1,
      "edge": "top",
      "endpoints": [[0.3, 1.2], [0.7, 1.2]],
      "temperature": 280.0
    }
  ],
  "solver_config": {
    "mesh_size": [256, 256],
    "boundary_temperature": 285.0,
    "thermal_conductivity": 2.5,
    "numerical_tolerance": 1e-8
  },
  "units": {
    "length": "m",
    "temperature": "K",
    "power": "W",
    "thermal_conductivity": "W/(m·K)"
  }
}
```

## 使用场景

### 1. 数据生成

在数据生成过程中，`sample_definition.json` 在布局阶段就完整生成：

```python
from simdrivesate.data_generation import DataGenerator, DataGenerationConfig

config = DataGenerationConfig(num_samples=100, output_dir="./data")
generator = DataGenerator(config)
results = generator.generate_all()

# 每个样本目录都会包含 sample_definition.json
```

### 2. 独立运行求解器

仅凭 JSON 文件即可重新计算温度场：

```python
from simdrivesate.solver import solve_from_definition_file

result = solve_from_definition_file(
    "sample_0001/sample_definition.json",
    output_dir="output/"
)

print(f"Max temperature: {result.max_temperature:.2f} K")
```

### 3. 数据预处理

从 JSON 读取配置进行预处理：

```python
from simdrivesate.utils import preprocess_sample_data

success, message, data = preprocess_sample_data(
    sample_dir="sample_0001",
    generate_sdf=True,
    generate_coords=True
)
```

### 4. 数据打包

打包工具自动识别 JSON 格式：

```python
from simdrivesate.utils import collect_and_package_dataset

stats = collect_and_package_dataset(
    root_dir="samples/",
    output_dir="packaged/",
    dataset_name="train_set"
)
```

## Python API

### 加载样本定义

```python
from simdrivesate.data_generation import SampleDefinition

# 从JSON加载
sample_def = SampleDefinition.from_json("sample_0001/sample_definition.json")

# 访问字段
print(f"Sample ID: {sample_def.sample_id}")
print(f"Layout domain: {sample_def.layout_domain}")
print(f"Number of components: {len(sample_def.components)}")
print(f"Boundary temperature: {sample_def.solver_config['boundary_temperature']} K")
```

### 创建样本定义

```python
from simdrivesate.data_generation import SampleDefinition

sample_def = SampleDefinition(
    sample_id=1,
    layout_domain=(1.5, 1.2),
    components=[
        {
            "id": 0,
            "shape": "rect",
            "center": [0.3, 0.4],
            "width": 0.2,
            "height": 0.15,
            "power": 45.5
        }
    ],
    cooling_lines=[
        {
            "id": 0,
            "edge": "bottom",
            "endpoints": [[0.2, 0.0], [0.5, 0.0]],
            "temperature": 285.0
        }
    ],
    solver_config={
        "mesh_size": [256, 256],
        "boundary_temperature": 285.0,
        "thermal_conductivity": 2.5,
        "numerical_tolerance": 1e-8
    }
)

# 保存
sample_def.to_json("output/sample_definition.json")
```

### 验证样本定义

```python
from simdrivesate.data_generation import SampleDefinition

sample_def = SampleDefinition.from_json("sample_0001/sample_definition.json")

is_valid, message = sample_def.validate()
if is_valid:
    print("✓ 样本定义有效")
else:
    print(f"✗ 验证失败: {message}")
```

## 文件关系

在一个完整的样本目录中，文件关系如下：

```
sample_0001/
├── sample_definition.json    # 样本定义（输入，唯一真相源）
├── temperature.npy            # 温度场（输出，用于训练）
├── heat_source.npy            # 热源矩阵（输出，用于训练）
├── cooling_sdf.npy            # 散热SDF（预处理生成，用于训练）
├── coord_x.npy                # X坐标（预处理生成，用于训练）
├── coord_y.npy                # Y坐标（预处理生成，用于训练）
└── visualization.png          # 可视化（可选）
```

**关键理解**：
- `sample_definition.json`: 定义样本是什么
- `.npy` 文件: 基于定义计算出的结果
- 仅凭 JSON 即可重新生成所有 .npy 文件

## 版本兼容性

### 当前版本：1.0

这是第一个正式版本。

### 未来版本规划

当格式需要演进时，版本号会递增：
- 向后兼容的小改动：1.1, 1.2, ...
- 不兼容的大改动：2.0, 3.0, ...

所有读取工具都会检查版本号并相应处理。

## 常见问题

### Q1: 为什么不把温度场也存在 JSON 里？

**A**: 温度场是大型数组（256×256），存在 JSON 中会导致文件过大且读写效率低。JSON 只存储定义信息（标量、小列表），计算结果用高效的 .npy 格式存储。

### Q2: 旧的 sample_info.json 还能用吗？

**A**: 可以。所有工具都做了向后兼容处理，如果找不到 `sample_definition.json`，会自动回退到读取 `sample_info.json`。但建议使用迁移工具转换为新格式。

### Q3: 如何迁移旧格式样本？

**A**: 使用迁移工具：

```python
from simdrivesate.utils import migrate_old_format

success, message = migrate_old_format("sample_0001/", verbose=True)
print(message)
```

### Q4: 如何批量迁移？

**A**: 

```python
from simdrivesate.utils import scan_samples_with_definition
from pathlib import Path

root_dir = Path("samples/")
for sample_dir in root_dir.glob("sample_*"):
    if not (sample_dir / "sample_definition.json").exists():
        success, msg = migrate_old_format(sample_dir)
        if success:
            print(f"✓ Migrated {sample_dir.name}")
        else:
            print(f"✗ Failed {sample_dir.name}: {msg}")
```

## 相关文档

- [快速开始](../QUICK_START_PACKAGING.md)
- [数据集打包指南](./DATASET_PACKAGING_GUIDE.md)
- [API文档](../README.md)

## 更新历史

| 版本 | 日期 | 变更 |
|------|------|------|
| 1.0 | 2025-10-10 | 初始版本 |
