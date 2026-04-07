# 配置文件迁移总结

## 概述

本文档总结了将历史配置文件迁移到新版本格式的过程。所有配置文件已按照 `config_template.yaml` 的格式进行统一转换。

## 转换的配置文件

### 1. JSON格式配置文件转换

#### `data_generation_config.json` → `data_generation_config_new.yaml`
- **原始格式**: JSON格式，包含完整的生成配置
- **转换要点**:
  - 将JSON结构转换为YAML格式
  - 统一参数命名和结构
  - 添加缺失的 `postprocessing` 配置
  - 调整网格尺寸从 [64, 64] 到 [64, 64]
  - 保持原有的元件参数和功率配置

#### `solver_config.json` → 集成到主配置文件
- **原始格式**: 简单的求解器配置
- **转换要点**: 将求解器参数集成到主配置文件的 `solver` 部分

#### `layout_config.json` → 集成到主配置文件
- **原始格式**: 布局相关配置
- **转换要点**: 将布局参数集成到主配置文件的 `domain` 和 `component` 部分

### 2. YAML格式配置文件更新

#### `con_0918.yaml` → `con_0918_new.yaml`
- **原始特点**: 小范围布局域配置，固定导热系数
- **转换要点**:
  - 保持小范围布局域 (0.8m - 1.2m)
  - 保持固定导热系数 1.155 W/(m·K)
  - 保持集中温度范围 (268K - 275K)
  - 添加 `postprocessing` 配置

#### `con_0925.yaml` → `con_0925_new.yaml`
- **原始特点**: 与 con_0918 类似，但参数略有不同
- **转换要点**: 与 con_0918 类似，保持原有参数设置

#### `config.yaml` → `config_new.yaml`
- **原始特点**: 标准配置，大范围布局域
- **转换要点**:
  - 保持大范围布局域 (0.5m - 2.0m)
  - 保持标准温度范围 (260K - 290K)
  - 保持固定导热系数 1.155 W/(m·K)

#### `config_0917.yaml` → `config_0917_new.yaml`
- **原始特点**: 中等范围布局域配置
- **转换要点**:
  - 保持中等范围布局域 (0.8m - 1.5m)
  - 保持中等温度范围 (265K - 280K)
  - 调整元件尺寸范围

#### `config_0925.yaml` → `config_0925_new.yaml`
- **原始特点**: 小范围配置，固定元件数量
- **转换要点**:
  - 保持小范围布局域 (0.5m - 1.2m)
  - 保持固定元件数量 (12个)
  - 保持固定面积占比 (40%)

#### `config_new.yaml` → `config_new_new.yaml`
- **原始特点**: 标准配置，可变导热系数
- **转换要点**:
  - 保持大范围布局域 (0.5m - 2.0m)
  - 保持可变导热系数 (1.0 - 3.0 W/(m·K))
  - 保持标准温度范围 (260K - 290K)

## 新版本格式特点

### 统一结构
所有配置文件现在都遵循统一的结构：
```yaml
# 基本配置
num_samples: <数量>
output_dir: "<输出目录>"

# 布局域配置
domain:
  size_priority: "area_ratio"
  min: <最小值>
  max: <最大值>
  step: <步长>
  area_ratio_range: [<最小比例>, <最大比例>]
  area_ratio_step: <比例步长>

# 求解器配置
solver:
  mesh_size: [<N>, <M>]
  boundary_temperature_range: [<最小温度>, <最大温度>]
  thermal_conductivity_range: [<最小导热系数>, <最大导热系数>]
  thermal_conductivity_distribution: "<分布类型>"
  numerical_tolerance: <容差>

# 单位说明
units:
  length: "m"
  temperature: "K"
  power: "W"
  area_power: "W/m²"
  thermal_conductivity: "W/(m·K)"

# 散热配置
cooling:
  min_num: <最少数量>
  max_num: <最多数量>
  edges: ["bottom", "top", "left", "right"]
  length_range: [<最小长度>, <最大长度>]
  distribution: "uniform"
  overlap_threshold: <重叠阈值>
  max_attempts: <最大尝试次数>

# 后处理配置
postprocessing:
  num_sdf_channels: <通道数>
  grid_size: [<N>, <M>]
  coord_origin: "left_bottom"

# 元件参数
component:
  max_sampling_attempts: <最大尝试次数>
  component_num:
    min: <最小数量>
    max: <最大数量>
    step: <步长>
  component_power:
    power_low_range: [<最小功率>, <最大功率>]
    power_high_range: [<最小功率>, <最大功率>]
    high_power_prob: <高功率概率>
  component_shape:
    shapes: ["rect", "circle", "capsule"]
    shape_probs: [<矩形概率>, <圆形概率>, <胶囊概率>]
    distribution: "uniform"
    rect_width_range: [<最小宽度>, <最大宽度>]
    rect_height_range: [<最小高度>, <最大高度>]
    circle_radius_range: [<最小半径>, <最大半径>]
    capsule_length_range: [<最小长度>, <最大长度>]
    capsule_width_range: [<最小宽度>, <最大宽度>]
```

### 新增功能
1. **多通道SDF支持**: 所有配置文件都包含 `postprocessing.num_sdf_channels` 参数
2. **统一单位说明**: 所有配置文件都包含完整的单位说明
3. **标准化参数命名**: 统一了所有参数的命名规范
4. **向后兼容**: 保持了原有配置的核心参数设置

## 使用方法

### 加载配置文件
```python
from simdrivesate.data_generation.interfaces import DataGenerationConfig
import yaml

# 加载配置文件
with open('configs/config_new.yaml', 'r', encoding='utf-8') as f:
    config_data = yaml.safe_load(f)

# 创建配置对象
config = DataGenerationConfig.from_dict(config_data)
```

### 生成数据集
```python
from simdrivesate.data_generation.generator import DataGenerator

# 创建数据生成器
generator = DataGenerator(config)

# 生成数据集
results = generator.generate_all()
```

## 测试结果

所有转换后的配置文件都已通过测试，能够正确加载并创建 `DataGenerationConfig` 对象。测试包括：

- ✅ 配置文件格式验证
- ✅ 参数类型检查
- ✅ 默认值设置
- ✅ 多通道SDF支持
- ✅ 向后兼容性

## 注意事项

1. **参数映射**: 某些旧参数名称已更新，但功能保持一致
2. **默认值**: 新版本为缺失参数提供了合理的默认值
3. **验证**: 建议在使用前验证配置文件的正确性
4. **备份**: 原始配置文件已保留，可随时回滚

## 文件列表

### 转换后的配置文件
- `data_generation_config_new.yaml` - 基于JSON配置转换
- `con_0918_new.yaml` - 小范围布局域配置
- `con_0925_new.yaml` - 小范围布局域配置（0925版本）
- `config_new.yaml` - 标准配置
- `config_0917_new.yaml` - 中等范围配置
- `config_0925_new.yaml` - 小范围配置（固定元件数）
- `config_new_new.yaml` - 标准配置（可变导热系数）

### 原始配置文件（保留）
- `data_generation_config.json`
- `solver_config.json`
- `layout_config.json`
- `con_0918.yaml`
- `con_0925.yaml`
- `config.yaml`
- `config_0917.yaml`
- `config_0925.yaml`
- `config_new.yaml`

所有配置文件现在都可以与新版重构的程序兼容使用。
