# JSON 中间格式标准化改造总结

**日期**: 2025-10-10  
**目标**: 建立标准化的 JSON 中间文件格式，实现数据生成和数据计算的彻底解耦

## 改造概述

本次改造建立了 `sample_definition.json` 作为项目的标准中间格式，实现了：

1. ✅ **单一真相源**: 样本的完整定义都在一个 JSON 文件中
2. ✅ **自包含**: 仅凭 JSON 即可重新运行所有计算流程
3. ✅ **确定性**: 所有随机参数在布局阶段就确定，后续计算纯粹执行
4. ✅ **彻底解耦**: 数据生成、预处理、计算可以完全独立运行

## 核心改动

### 1. 新增 `SampleDefinition` 数据类

**文件**: `simdrivesate/data_generation/interfaces.py`

新增了标准样本定义数据类，包含：
- 基本信息（sample_id, version, created_at）
- 布局域配置（layout_domain）
- 元件列表（components）
- 散热线列表（cooling_lines）
- 求解器配置（solver_config）
- 单位信息（units）

**关键方法**:
- `to_json()`: 保存为 JSON 文件
- `from_json()`: 从 JSON 文件加载
- `validate()`: 验证数据完整性和有效性

**示例**:
```python
from simdrivesate.data_generation import SampleDefinition

sample_def = SampleDefinition.from_json("sample_0001/sample_definition.json")
is_valid, msg = sample_def.validate()
```

### 2. 修改数据生成器 - 前置求解器参数生成 ⭐

**文件**: `simdrivesate/data_generation/generator.py`

**关键改动**: 将边界温度和导热系数的随机生成从温度场计算阶段前置到布局生成阶段。

#### 2.1 修改 `_generate_single_layout` 方法

在布局生成完成后，立即：
1. 生成随机求解器参数（boundary_temperature, thermal_conductivity）
2. 创建完整的 `SampleDefinition` 对象
3. 保存到 `sample_definition.json`

```python
# 布局生成完成后
boundary_temp = random.uniform(...)
thermal_cond = random.uniform(...)

sample_def = SampleDefinition(
    sample_id=sample_idx,
    layout_domain=layout_domain,
    components=components_dict,
    cooling_lines=cooling_lines,
    solver_config={
        "mesh_size": list(self.config.solver.mesh_size),
        "boundary_temperature": boundary_temp,
        "thermal_conductivity": thermal_cond,
        "numerical_tolerance": self.config.solver.numerical_tolerance
    }
)

sample_def.to_json(str(sample_dir / "sample_definition.json"))
```

#### 2.2 修改 `_generate_single_temperature` 方法

不再随机生成参数，改为从 JSON 读取已确定的参数：

```python
# 从 sample_definition.json 读取参数
json_file = sample_dir / "sample_definition.json"

if json_file.exists():
    sample_def = SampleDefinition.from_json(str(json_file))
    boundary_temp = sample_def.solver_config["boundary_temperature"]
    thermal_cond = sample_def.solver_config["thermal_conductivity"]
else:
    # 兼容：如果 JSON 不存在，回退到随机生成
    boundary_temp = random.uniform(...)
    thermal_cond = random.uniform(...)
```

**影响**: 温度场计算变成纯粹的"执行"阶段，不做任何参数决策。

### 3. 创建独立求解器接口

**文件**: `simdrivesate/solver/temperature_solver.py`

新增 `solve_from_definition_file()` 函数，可以独立于数据生成器运行：

```python
from simdrivesate.solver import solve_from_definition_file

result = solve_from_definition_file(
    "sample_0001/sample_definition.json",
    output_dir="output/"
)
```

**功能**:
- 从 JSON 读取完整配置
- 构建求解器
- 运行 FEniCSx 计算
- 保存 temperature.npy 和 heat_source.npy
- 完全独立，不依赖数据生成器

### 4. 更新预处理模块

**文件**: `simdrivesate/utils/postprocessing.py`

修改 `preprocess_sample_data()` 函数：
- 优先从 `sample_definition.json` 读取配置
- 兼容旧的 `sample_info.json` 格式
- 自动从 solver_config 读取 mesh_size

### 5. 更新数据打包模块

**文件**: `simdrivesate/utils/dataset_packaging.py`

修改以支持新的 JSON 格式：
- `get_existing_sample_ids()`: 优先识别 `sample_definition.json`
- `analyze_boundary_temperatures()`: 从 solver_config 读取边界温度
- `process_single_sample_for_ml()`: 支持新格式的 layout_domain

**处理逻辑**:
```python
# 优先使用 sample_definition.json
definition_file = sample_dir / "sample_definition.json"
info_file = sample_dir / "sample_info.json"
config_file = definition_file if definition_file.exists() else info_file

# 读取配置
with open(config_file, 'r') as f:
    config = json.load(f)

# 处理新格式的嵌套结构
if 'solver_config' in config:
    boundary_temp = config['solver_config']['boundary_temperature']
else:
    boundary_temp = config.get('boundary_temperature')
```

### 6. 新增样本读写工具

**文件**: `simdrivesate/utils/sample_io.py`

提供统一的样本读写接口：

```python
from simdrivesate.utils import (
    load_sample_definition,
    save_sample_definition,
    validate_sample_definition,
    migrate_old_format,
    scan_samples_with_definition,
    get_sample_metadata
)

# 加载样本
sample_def = load_sample_definition("sample_0001")

# 验证样本
is_valid, msg = validate_sample_definition(sample_def)

# 迁移旧格式
success, msg = migrate_old_format("sample_0001", verbose=True)

# 扫描样本
sample_dirs = scan_samples_with_definition("./samples")
```

### 7. 命令行工具

**文件**: `scripts/solve_from_definition.py`

新增独立求解器命令行工具：

```bash
# 基本用法
python scripts/solve_from_definition.py sample_0001/sample_definition.json

# 指定输出目录
python scripts/solve_from_definition.py sample_0001/sample_definition.json -o output/

# 批量处理
for f in samples/*/sample_definition.json; do
    python scripts/solve_from_definition.py "$f"
done
```

### 8. 文档和示例

#### 文档

- **`docs/SAMPLE_FORMAT_SPECIFICATION.md`**: 完整的格式规范文档
  - JSON 字段详细说明
  - 使用场景和示例
  - Python API 文档
  - 常见问题解答

#### 示例代码

- **`examples/sample_definition_example.py`**: 7 个完整示例
  - 示例1: 创建样本定义
  - 示例2: 加载并验证
  - 示例3: 访问样本数据
  - 示例4: 转换为字典
  - 示例5: 使用工具函数
  - 示例6: 修改并保存
  - 示例7: 扫描样本目录

## JSON 格式示例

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

## 工作流程对比

### 改造前

```
生成布局 → 保存布局JSON
           ↓
         随机生成求解器参数 → 运行求解器 → 保存温度场
                                          ↓
                                    预处理 → 数据打包
```

**问题**: 求解器参数在计算时才确定，无法仅凭布局结果重现计算。

### 改造后

```
生成布局 → 生成求解器参数 → 保存完整 sample_definition.json
                              ↓
                        [独立阶段1] 运行求解器 → 保存温度场
                              ↓
                        [独立阶段2] 预处理 → 生成 SDF/坐标
                              ↓
                        [独立阶段3] 数据打包 → 训练数据集
```

**优点**: 
1. ✅ sample_definition.json 在布局阶段就完整生成
2. ✅ 所有后续阶段可以独立运行
3. ✅ 仅凭 JSON 即可重现所有计算
4. ✅ 数据生成和计算彻底解耦

## 使用场景

### 场景 1: 完整数据生成流程

```python
from simdrivesate.data_generation import DataGenerator, DataGenerationConfig

config = DataGenerationConfig(num_samples=100, output_dir="./data")
generator = DataGenerator(config)
results = generator.generate_all()

# 每个样本的 sample_definition.json 在布局阶段就生成了
```

### 场景 2: 仅生成布局，稍后计算

```python
# 步骤1: 仅生成布局
generator = DataGenerator(config)
layout_results = generator.generate_layouts()  # 生成 sample_definition.json

# ... 稍后，在另一台机器或另一个时间 ...

# 步骤2: 基于 JSON 计算温度场
from simdrivesate.solver import solve_from_definition_file

for sample_id in range(100):
    result = solve_from_definition_file(
        f"samples/sample_{sample_id:04d}/sample_definition.json"
    )
```

### 场景 3: 修改参数重新计算

```python
from simdrivesate.data_generation import SampleDefinition
from simdrivesate.solver import solve_from_definition_file

# 加载现有样本
sample_def = SampleDefinition.from_json("sample_0001/sample_definition.json")

# 修改求解器参数
sample_def.solver_config['boundary_temperature'] = 300.0
sample_def.solver_config['thermal_conductivity'] = 3.0

# 保存新参数
sample_def.to_json("sample_0001_modified/sample_definition.json")

# 重新计算
result = solve_from_definition_file(
    "sample_0001_modified/sample_definition.json"
)
```

### 场景 4: 命令行批量处理

```bash
# 生成数据集
python scripts/generate_data.py --samples 1000 --output ./data

# 仅对部分样本重新计算温度场
for i in {500..599}; do
    python scripts/solve_from_definition.py \
        "./data/samples/sample_$(printf '%04d' $i)/sample_definition.json"
done
```

## 向后兼容性

所有修改都保持了向后兼容：

1. **预处理模块**: 优先使用 `sample_definition.json`，如果不存在则回退到 `sample_info.json`
2. **数据打包模块**: 自动识别新旧格式
3. **温度场计算**: 优先从 JSON 读取参数，如果 JSON 不存在则随机生成
4. **迁移工具**: 提供 `migrate_old_format()` 函数转换旧格式样本

## 文件关系

```
sample_0001/
├── sample_definition.json    # [新增] 样本定义（输入，唯一真相源）
├── temperature.npy            # [保留] 温度场（输出，用于训练）
├── heat_source.npy            # [保留] 热源矩阵（输出，用于训练）
├── cooling_sdf.npy            # [保留] 散热 SDF（预处理生成）
├── coord_x.npy                # [保留] X 坐标（预处理生成）
├── coord_y.npy                # [保留] Y 坐标（预处理生成）
├── visualization.png          # [保留] 可视化
└── sample_info.json           # [废弃] 旧格式（向后兼容）
```

## 测试建议

### 1. 单元测试

```python
# 测试 SampleDefinition 数据类
def test_sample_definition():
    sample_def = SampleDefinition(...)
    assert sample_def.validate()[0] == True
    
    # 测试序列化
    sample_def.to_json("test.json")
    loaded = SampleDefinition.from_json("test.json")
    assert loaded.sample_id == sample_def.sample_id

# 测试独立求解器
def test_solve_from_definition():
    result = solve_from_definition_file("test_sample/sample_definition.json")
    assert result.success == True
    assert result.max_temperature > 0
```

### 2. 集成测试

```bash
# 完整流程测试
python scripts/generate_data.py --samples 10 --output ./test_data

# 验证 JSON 文件存在
ls test_data/samples/sample_*/sample_definition.json

# 独立运行求解器
python scripts/solve_from_definition.py \
    test_data/samples/sample_0000/sample_definition.json

# 运行预处理
python scripts/package_dataset.py \
    -i test_data/samples -o test_output --preprocess
```

## 关键优势

### 1. 作为 SDK 的清晰接口

- ✅ **对外接口明确**: `sample_definition.json` 是标准输入格式
- ✅ **职责清晰**: JSON=定义，.npy=结果
- ✅ **易于使用**: 用户只需理解 JSON 格式

### 2. 灵活的工作流程

- ✅ **可分阶段执行**: 布局、计算、预处理可以分别运行
- ✅ **可重复执行**: 仅凭 JSON 即可重现结果
- ✅ **可修改参数**: 修改 JSON 重新计算

### 3. 便于调试和分析

- ✅ **人类可读**: JSON 格式易于检查和修改
- ✅ **完整追溯**: 包含版本号和创建时间
- ✅ **独立验证**: 可以单独验证样本定义的有效性

## 未来扩展

### 可能的功能增强

1. **批量参数扫描**: 基于一个 JSON 模板生成多个变体
2. **参数优化**: 根据目标温度反向优化求解器参数
3. **分布式计算**: 将 JSON 分发到多个节点独立计算
4. **版本演进**: 当需要添加新字段时，通过版本号管理兼容性

### 格式版本规划

- **1.0**: 当前版本（基础格式）
- **1.x**: 向后兼容的小改动（新增可选字段等）
- **2.0**: 不兼容的大改动（需要迁移工具）

## 总结

本次改造成功实现了：

1. ✅ **标准化中间格式**: `sample_definition.json` 成为项目标准
2. ✅ **参数生成前置**: 所有随机性在布局阶段确定
3. ✅ **彻底解耦**: 数据生成和计算完全独立
4. ✅ **独立求解器**: 可以仅凭 JSON 运行计算
5. ✅ **完整文档**: 格式规范、使用示例、迁移指南
6. ✅ **向后兼容**: 兼容旧格式，平滑过渡

**核心价值**: 
- 作为 SDK，对外接口更加清晰
- 数据生成和计算可以完全独立
- 便于调试、修改和扩展
- 为未来的功能演进奠定基础

---

**改造完成时间**: 2025-10-10  
**改造者**: AI Assistant  
**相关文档**: 
- `docs/SAMPLE_FORMAT_SPECIFICATION.md`
- `GENERATOR_MODIFICATIONS.md`
- `examples/sample_definition_example.py`

