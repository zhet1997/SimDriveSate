# 技术规范

## 数据格式规范

### sample_definition.json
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
    }
  ],
  "cooling_lines": [
    {
      "id": 0,
      "edge": "bottom",
      "endpoints": [[0.2, 0.0], [0.5, 0.0]],
      "temperature": 285.0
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

## 模块架构

### 数据生成流程
1. **布局生成**: 随机生成元件布局
2. **参数生成**: 生成求解器参数
3. **JSON保存**: 保存完整定义到`sample_definition.json`
4. **求解计算**: 运行FEniCSx求解器
5. **结果保存**: 保存温度场和热源

### 预处理流程
1. **SDF转换**: `cooling_mask.npy` → `cooling_sdf.npy`
2. **坐标生成**: 生成物理坐标网格
3. **数据验证**: 检查文件完整性和数据有效性

### 打包流程
1. **样本扫描**: 扫描所有样本目录
2. **数据加载**: 加载温度场、热源、SDF等
3. **通道组装**: 组装6通道输入数据
4. **格式转换**: 转换为H5/MAT格式

## 关键函数

### 数据生成
- `DataGenerator.generate_all()`: 生成所有样本
- `SampleDefinition.from_json()`: 加载样本定义
- `solve_from_definition_file()`: 独立求解

### 预处理
- `convert_cooling_mask_to_sdf()`: SDF转换
- `generate_coordinate_grids()`: 坐标生成
- `preprocess_sample_data()`: 样本预处理

### 打包
- `collect_and_package_dataset()`: 批量打包
- `process_single_sample_for_ml()`: 单样本处理
- `load_h5_dataset()`: 数据集加载

### 增强
- `augment_dataset()`: 批量增强
- `transform_sample()`: 单样本变换
- `validate_transformation()`: 变换验证

### 分析
- `compare_datasets_tsne()`: t-SNE对比
- `analyze_boundary_temperatures()`: 温度统计

## 配置参数

### 数据生成配置
- `num_samples`: 样本数量
- `domain_size`: 域尺寸 (width, height)
- `mesh_size`: 网格尺寸 (nx, ny)
- `component_count_range`: 元件数量范围
- `power_range`: 功率范围

### 求解器配置
- `boundary_temperature`: 边界温度
- `thermal_conductivity`: 导热系数
- `numerical_tolerance`: 数值容差

### 增强配置
- `coeff_range`: 系数范围
- `generation_method`: 生成方法 (random/grid)
- `n_coefficients`: 系数数量

## 文件结构
```
SimDriveSate/
├── simdrivesate/           # 核心模块
│   ├── data_generation/    # 数据生成
│   ├── solver/            # 求解器
│   ├── utils/             # 工具函数
│   ├── analysis/          # 数据分析
│   └── augmentation/      # 数据增强
├── scripts/               # 命令行工具
├── examples/              # 示例代码
└── tests/                 # 测试文件
```

