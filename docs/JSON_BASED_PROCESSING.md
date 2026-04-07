# 基于 JSON 文件的后处理和可视化

本文档说明如何使用 `sample_definition.json` 进行各种后处理和可视化操作。

## 目录

1. [后处理模块](#1-后处理模块)
2. [可视化模块](#2-可视化模块)
3. [求解器模块](#3-求解器模块)
4. [完整工作流示例](#4-完整工作流示例)

---

## 1. 后处理模块

**位置**: `simdrivesate/utils/postprocessing.py`

### 核心功能

#### 1.1 生成 SDF（符号距离场）

**函数**: `convert_cooling_mask_to_sdf(cooling_mask, domain_size)`

```python
from simdrivesate.utils import convert_cooling_mask_to_sdf
import numpy as np

# 假设已有 cooling_mask.npy
cooling_mask = np.load("sample_0001/cooling_mask.npy")
domain_size = (1.5, 1.2)  # 从 JSON 读取

cooling_sdf = convert_cooling_mask_to_sdf(cooling_mask, domain_size)
np.save("sample_0001/cooling_sdf.npy", cooling_sdf)
```

#### 1.2 生成坐标网格

**函数**: `generate_coordinate_grids(domain_size, grid_size, origin)`

```python
from simdrivesate.utils import generate_coordinate_grids

domain_size = (1.5, 1.2)  # 从 JSON 读取
grid_size = (256, 256)     # 从 JSON 读取

coord_x, coord_y = generate_coordinate_grids(
    domain_size=domain_size,
    grid_size=grid_size,
    origin="center"  # 或 "corner"
)

np.save("sample_0001/coord_x.npy", coord_x)
np.save("sample_0001/coord_y.npy", coord_y)
```

#### 1.3 预处理单个样本（从 JSON）

**函数**: `preprocess_sample_data(sample_dir, ...)`

这是**主要的从 JSON 读取并生成所有预处理数据的函数**：

```python
from simdrivesate.utils import preprocess_sample_data
from pathlib import Path

# 自动从 sample_definition.json 读取配置
success, message, generated_data = preprocess_sample_data(
    sample_dir=Path("sample_0001"),
    generate_sdf=True,      # 生成 cooling_sdf.npy
    generate_coords=True,   # 生成 coord_x.npy, coord_y.npy
    grid_size=(256, 256),   # 可选，会从 JSON 的 solver_config 读取
    coord_origin="center"   # 坐标原点位置
)

if success:
    print(f"预处理成功: {message}")
    print(f"生成的文件: {generated_data}")
else:
    print(f"预处理失败: {message}")
```

**自动读取 JSON 的逻辑**：
1. 优先读取 `sample_definition.json`（新格式）
2. 如果不存在，回退到 `sample_info.json`（旧格式）
3. 从 JSON 提取：
   - `layout_domain` → 域尺寸
   - `solver_config.mesh_size` → 网格尺寸

**生成的文件**：
- `cooling_sdf.npy`: 散热区域的符号距离场
- `coord_x.npy`: X 坐标网格
- `coord_y.npy`: Y 坐标网格

#### 1.4 批量预处理

**函数**: `batch_preprocess_samples(root_dir, ...)`

```python
from simdrivesate.utils import batch_preprocess_samples

stats = batch_preprocess_samples(
    root_dir="./samples",
    generate_sdf=True,
    generate_coords=True,
    grid_size=(256, 256),
    coord_origin="center"
)

print(f"成功: {stats['success']}/{stats['total']}")
print(f"失败: {stats['failed']}")
```

---

## 2. 可视化模块

**位置**: `simdrivesate/utils/visualization.py`

### 核心功能

#### 2.1 基础布局可视化

**函数**: `visualize_layout(components, layout_domain, ...)`

```python
from simdrivesate.utils import visualize_layout

# 手动传递数据
visualize_layout(
    components=[...],
    layout_domain=(1.5, 1.2),
    save_path="layout.png",
    show_grid=True,
    mesh_size=(256, 256),
    cooling_lines=[...]
)
```

#### 2.2 从 JSON 直接可视化（推荐）

**函数**: `visualize_layout_from_json(layout_json, ...)`

这是**主要的从 JSON 可视化布局的函数**：

```python
from simdrivesate.utils import visualize_layout_from_json

# 直接从 JSON 读取并可视化
visualize_layout_from_json(
    layout_json="sample_0001/sample_definition.json",
    save_path="sample_0001/layout_visualization.png",
    show_grid=True
)
```

**自动读取的字段**：
- `components`: 元件列表
- `layout_domain`: 布局域尺寸
- `mesh_size`: 网格尺寸（如果有）
- `cooling_lines`: 散热线列表

### 2.3 高级可视化

**位置**: `simdrivesate/utils/advanced_visualization.py`

提供更复杂的对比可视化功能：
- `plot_dimensional_comparison()`: 维度对比
- `plot_layout_comparison()`: 布局对比
- `plot_temperature_comparison()`: 温度场对比
- `plot_heat_source_comparison()`: 热源对比

```python
from simdrivesate.utils import plot_temperature_comparison

plot_temperature_comparison(
    temp_data1, temp_data2,
    title1="Original", title2="Modified",
    save_path="comparison.png"
)
```

---

## 3. 求解器模块

**位置**: `simdrivesate/solver/temperature_solver.py`

### 从 JSON 独立运行求解器

**函数**: `solve_from_definition_file(json_path, output_dir)`

这是**核心的从 JSON 运行完整求解的函数**：

```python
from simdrivesate.solver import solve_from_definition_file

# 仅凭 JSON 文件运行求解器
result = solve_from_definition_file(
    json_path="sample_0001/sample_definition.json",
    output_dir="output/"  # 可选，默认为 JSON 所在目录
)

if result.success:
    print(f"最高温度: {result.max_temperature:.2f} K")
    print(f"最低温度: {result.min_temperature:.2f} K")
    print(f"平均温度: {result.average_temperature:.2f} K")
```

**自动读取的配置**：
- `layout_domain`: 域尺寸
- `components`: 元件信息（转换为热源）
- `cooling_lines`: 边界条件（转换为冷却边界）
- `solver_config`: 
  - `mesh_size`: 网格尺寸
  - `boundary_temperature`: 边界温度
  - `thermal_conductivity`: 导热系数
  - `numerical_tolerance`: 数值容差

**生成的文件**：
- `temperature.npy`: 温度场
- `heat_source.npy`: 热源矩阵

**命令行使用**：
```bash
python scripts/solve_from_definition.py sample_0001/sample_definition.json
python scripts/solve_from_definition.py sample_0001/sample_definition.json -o output_dir/
```

---

## 4. 完整工作流示例

### 场景1：从 JSON 生成所有预处理数据

```python
from simdrivesate.layout import SampleDefinition
from simdrivesate.utils import preprocess_sample_data
from pathlib import Path

# 1. 加载样本定义
sample_def = SampleDefinition.from_json("sample_0001/sample_definition.json")

# 2. 验证
is_valid, msg = sample_def.validate()
print(f"验证: {msg}")

# 3. 生成所有预处理数据（SDF、坐标）
success, message, data = preprocess_sample_data(
    sample_dir=Path("sample_0001"),
    generate_sdf=True,
    generate_coords=True
)

print(f"预处理: {message}")
print(f"生成的文件: {list(data.keys())}")
```

### 场景2：从 JSON 完整计算并可视化

```python
from simdrivesate.layout import SampleDefinition
from simdrivesate.solver import solve_from_definition_file
from simdrivesate.utils import visualize_layout_from_json
import numpy as np
import matplotlib.pyplot as plt

# 1. 可视化布局
visualize_layout_from_json(
    layout_json="sample_0001/sample_definition.json",
    save_path="sample_0001/layout.png"
)

# 2. 运行求解器
result = solve_from_definition_file(
    json_path="sample_0001/sample_definition.json",
    output_dir="sample_0001/"
)

# 3. 可视化温度场
if result.success:
    temp_field = np.load("sample_0001/temperature.npy")
    
    plt.figure(figsize=(10, 8))
    plt.imshow(temp_field, cmap='hot', origin='lower')
    plt.colorbar(label='Temperature (K)')
    plt.title(f'Temperature Field (Max: {result.max_temperature:.2f}K)')
    plt.savefig("sample_0001/temperature.png", dpi=150)
    plt.close()
```

### 场景3：批量处理

```python
from pathlib import Path
from simdrivesate.utils import batch_preprocess_samples
from simdrivesate.solver import solve_from_definition_file

root_dir = Path("samples/")

# 1. 批量预处理所有样本
print("预处理样本...")
stats = batch_preprocess_samples(
    root_dir=str(root_dir),
    generate_sdf=True,
    generate_coords=True
)
print(f"预处理完成: {stats['success']}/{stats['total']}")

# 2. 批量计算温度场
print("\n计算温度场...")
for sample_dir in sorted(root_dir.glob("sample_*")):
    json_file = sample_dir / "sample_definition.json"
    
    if json_file.exists():
        print(f"处理 {sample_dir.name}...")
        result = solve_from_definition_file(
            json_path=str(json_file),
            output_dir=str(sample_dir)
        )
        
        if result.success:
            print(f"  ✓ T_max={result.max_temperature:.2f}K")
        else:
            print(f"  ✗ 失败: {result.message}")
```

### 场景4：修改参数并重新计算

```python
from simdrivesate.layout import SampleDefinition
from simdrivesate.solver import solve_from_definition_file

# 1. 加载原始样本
sample_def = SampleDefinition.from_json("sample_0001/sample_definition.json")

# 2. 修改求解器参数
sample_def.solver_config['boundary_temperature'] = 300.0
sample_def.solver_config['thermal_conductivity'] = 5.0

# 3. 保存修改后的定义
sample_def.to_json("sample_0001_modified/sample_definition.json")

# 4. 运行新参数的计算
result = solve_from_definition_file(
    json_path="sample_0001_modified/sample_definition.json",
    output_dir="sample_0001_modified/"
)

print(f"新参数结果: T_max={result.max_temperature:.2f}K")
```

---

## 5. 关键要点

### JSON 字段映射

| JSON 字段 | 用途 | 使用模块 |
|-----------|------|----------|
| `layout_domain` | 域尺寸 | 后处理、可视化、求解器 |
| `components` | 元件信息 | 可视化、求解器（转为热源） |
| `cooling_lines` | 散热线 | 可视化、求解器（转为边界） |
| `solver_config.mesh_size` | 网格尺寸 | 后处理、求解器 |
| `solver_config.boundary_temperature` | 边界温度 | 求解器 |
| `solver_config.thermal_conductivity` | 导热系数 | 求解器 |
| `solver_config.numerical_tolerance` | 数值容差 | 求解器 |

### 自动化程度

所有模块都设计为**自动从 JSON 读取配置**：

1. **后处理** (`preprocess_sample_data`):
   - ✅ 自动读取 `layout_domain` 获取域尺寸
   - ✅ 自动读取 `solver_config.mesh_size` 获取网格尺寸

2. **可视化** (`visualize_layout_from_json`):
   - ✅ 自动读取 `components`、`layout_domain`、`cooling_lines`
   - ✅ 自动读取 `mesh_size`（如果有）

3. **求解器** (`solve_from_definition_file`):
   - ✅ 自动读取所有求解器所需的配置
   - ✅ 自动转换元件为热源
   - ✅ 自动转换散热线为边界条件

### 依赖关系

```
sample_definition.json (唯一输入)
    │
    ├─→ preprocess_sample_data() → cooling_sdf.npy, coord_x.npy, coord_y.npy
    │
    ├─→ visualize_layout_from_json() → layout_visualization.png
    │
    └─→ solve_from_definition_file() → temperature.npy, heat_source.npy
```

---

## 6. 总结

### 核心优势

1. **单一输入**: 仅需 `sample_definition.json`
2. **自动化**: 所有配置自动从 JSON 读取
3. **解耦**: 各模块独立运行
4. **可追溯**: 所有参数记录在 JSON 中
5. **灵活性**: 可以修改 JSON 参数重新计算

### 主要函数

| 功能 | 函数 | 模块 |
|------|------|------|
| 生成 SDF 和坐标 | `preprocess_sample_data()` | `utils.postprocessing` |
| 可视化布局 | `visualize_layout_from_json()` | `utils.visualization` |
| 运行求解器 | `solve_from_definition_file()` | `solver.temperature_solver` |
| 加载样本定义 | `SampleDefinition.from_json()` | `layout.sample_def` |

### 推荐工作流

```python
# 1. 加载和验证
sample_def = SampleDefinition.from_json("sample.json")
sample_def.validate()

# 2. 预处理
preprocess_sample_data("sample_dir/")

# 3. 可视化
visualize_layout_from_json("sample.json")

# 4. 求解
solve_from_definition_file("sample.json")
```

