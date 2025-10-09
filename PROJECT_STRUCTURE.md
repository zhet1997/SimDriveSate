# SimDriveSate 项目结构文档

## 重构完成情况

已完成第一阶段重构：**布局生成模块**

## 当前项目结构

```
SimDriveSate/
├── simdrivesate/                   # 主包目录（新）
│   ├── __init__.py                # 包初始化
│   ├── layout/                     # 布局生成模块
│   │   ├── __init__.py
│   │   ├── interfaces.py           # 接口定义
│   │   └── seq_ls.py              # SeqLS算法实现
│   └── utils/                      # 工具模块
│       ├── __init__.py
│       ├── file_utils.py           # JSON文件操作
│       └── visualization.py        # 可视化工具
│
├── tests/                          # 单元测试（新）
│   ├── __init__.py
│   └── test_layout/
│       ├── __init__.py
│       └── test_seq_ls.py         # SeqLS测试（11个测试用例，全部通过✓）
│
├── configs/                        # 配置文件（新）
│   └── layout_config.json         # 布局配置示例
│
├── examples/                       # 使用示例（新）
│   └── layout_example.py          # 布局模块示例
│
├── setup.py                        # 包安装配置（新）
├── requirements.txt                # 依赖管理（新）
├── README_LAYOUT.md               # 布局模块文档（新）
├── PROJECT_STRUCTURE.md           # 本文件（新）
│
├── layout/                         # 原始布局代码（保留）
│   ├── SeqLS.py
│   ├── SeqLS_new.py
│   └── GibLS.py
│
├── pythonForFenics/               # 原始求解器代码（保留）
│   ├── fenicsx_solver.py
│   ├── fenicsx_solver_new.py
│   ├── test_fenicsx_solver.py
│   └── test_fenicsx_solver_new.py
│
├── data_generator.py              # 原始数据生成器（保留）
├── data_generator_simple.py       # 原始简化版（保留）
├── utils.py                       # 原始工具函数（保留）
└── ...（其他原始文件）

```

## 模块功能说明

### 1. 布局生成模块 (simdrivesate/layout/)

**功能**：在二维平面上进行无重叠元件布局

**核心类**：
- `LayoutInterface`: 布局算法接口基类
- `LayoutConfig`: 布局配置类（支持JSON序列化）
- `LayoutResult`: 布局结果类（支持JSON序列化）
- `ComponentSpec`: 元件规格类
- `SeqLS`: 序列布局算法实现

**支持的元件形状**：
- 矩形（rect）：width, height
- 圆形（circle）：radius
- 胶囊（capsule）：length, width, rotation (0°/90°)

**输入/输出**：
- 输入：元件列表（JSON或dict）+ 配置参数
- 输出：带中心坐标的元件列表（JSON或dict）

### 2. 工具模块 (simdrivesate/utils/)

**功能**：提供通用辅助功能

**核心函数**：
- `visualize_layout()`: 可视化布局结果
- `visualize_layout_from_json()`: 从JSON可视化
- `save_json()`: 保存JSON文件
- `load_json()`: 加载JSON文件

### 3. 测试模块 (tests/)

**测试覆盖**：
- ✓ 初始化测试
- ✓ 矩形布局测试
- ✓ 圆形布局测试
- ✓ 横向胶囊布局测试
- ✓ 纵向胶囊布局测试
- ✓ 混合形状布局测试
- ✓ 无效元件尺寸测试
- ✓ 布局容量限制测试
- ✓ JSON接口测试
- ✓ 配置序列化测试
- ✓ 元件无重叠测试

**测试结果**：11/11 通过 ✓

## 模块解耦设计

### JSON接口文件

布局模块通过JSON文件实现完全解耦：

**输入JSON示例** (`components_input.json`):
```json
[
  {
    "id": 0,
    "shape": "rect",
    "width": 0.024,
    "height": 0.024,
    "power": 6000,
    "total_power": 3.5,
    "area": 0.000576
  }
]
```

**输出JSON示例** (`layout_output.json`):
```json
{
  "success": true,
  "components": [
    {
      "id": 0,
      "shape": "rect",
      "width": 0.024,
      "height": 0.024,
      "power": 6000,
      "total_power": 3.5,
      "area": 0.000576,
      "center": [0.0456, 0.0623]
    }
  ],
  "layout_domain": [0.1, 0.1],
  "mesh_size": [256, 256],
  "total_components": 1,
  "placed_components": 1,
  "message": "布局成功"
}
```

### 与其他模块的接口

**布局模块 → 求解器模块**（待实现）：
```
layout_output.json → solver_input.json
```

**求解器模块 → 数据生成模块**（待实现）：
```
solver_output.json → dataset_input.json
```

## 使用方法

### 1. 作为包使用

```python
# 安装包
pip install -e /data/wqn/SimDriveSate

# 在其他项目中导入
from simdrivesate.layout import SeqLS, LayoutConfig
from simdrivesate.utils import visualize_layout
```

### 2. 作为脚本使用

```bash
# 运行示例
python examples/layout_example.py

# 运行测试
python tests/test_layout/test_seq_ls.py
```

### 3. JSON接口使用

```python
from simdrivesate.layout import SeqLS, LayoutConfig

# 从JSON加载配置
config = LayoutConfig.from_json("configs/layout_config.json")

# 创建算法
seq_ls = SeqLS(config)

# 从JSON读取元件并布局
result = seq_ls.layout_from_json("components_input.json")

# 保存结果到JSON
result.to_json("layout_output.json")
```

## 安装说明

### 方式1：开发模式安装
```bash
cd /data/wqn/SimDriveSate
pip install -e .
```

### 方式2：仅安装依赖
```bash
pip install -r requirements.txt
```

### 依赖包
- numpy>=1.20.0
- matplotlib>=3.3.0
- scipy>=1.6.0
- pyyaml>=5.4.0
- shapely>=1.7.0

## 后续工作

### 第二阶段：求解器模块（待实现）

```
simdrivesate/
├── solver/
│   ├── __init__.py
│   ├── interfaces.py           # 求解器接口
│   ├── fenicsx_solver.py      # FEniCSx求解器
│   └── temperature_solver.py  # 温度场求解器
```

**输入**：`layout_output.json`
**输出**：`solver_output.json`（包含温度场数据）

### 第三阶段：数据生成模块（待实现）

```
simdrivesate/
├── data_generation/
│   ├── __init__.py
│   ├── interfaces.py        # 数据生成接口
│   ├── generator.py         # 批量生成器
│   └── config_manager.py    # 配置管理
```

**输入**：`data_config.json`（生成范围和保存方法）
**输出**：批量数据集

## 技术亮点

1. **完全模块化**：每个模块独立运行，通过JSON通信
2. **可打包**：支持`pip install`和`import`调用
3. **单元测试**：完整的测试覆盖
4. **类型安全**：使用`dataclass`和类型注解
5. **接口清晰**：定义明确的输入输出格式
6. **易于扩展**：基于接口的设计，方便添加新算法

## 文件清单

### 新增文件（布局模块）
- ✓ simdrivesate/__init__.py
- ✓ simdrivesate/layout/__init__.py
- ✓ simdrivesate/layout/interfaces.py
- ✓ simdrivesate/layout/seq_ls.py
- ✓ simdrivesate/utils/__init__.py
- ✓ simdrivesate/utils/file_utils.py
- ✓ simdrivesate/utils/visualization.py
- ✓ tests/__init__.py
- ✓ tests/test_layout/__init__.py
- ✓ tests/test_layout/test_seq_ls.py
- ✓ configs/layout_config.json
- ✓ examples/layout_example.py
- ✓ setup.py
- ✓ requirements.txt
- ✓ README_LAYOUT.md
- ✓ PROJECT_STRUCTURE.md

### 保留文件（原始代码）
- layout/SeqLS.py
- layout/GibLS.py
- pythonForFenics/fenicsx_solver.py
- pythonForFenics/test_fenicsx_solver_new.py
- data_generator.py
- utils.py
- 等...

## 测试报告

```bash
$ python tests/test_layout/test_seq_ls.py

test_capsule_horizontal_layout ... ok
test_capsule_vertical_layout ... ok
test_circle_layout ... ok
test_config_to_json ... ok
test_initialization ... ok
test_invalid_component_size ... ok
test_json_interface ... ok
test_layout_capacity ... ok
test_mixed_shapes_layout ... ok
test_no_overlap ... ok
test_rect_layout ... ok

----------------------------------------------------------------------
Ran 11 tests in 4.470s

OK ✓
```

## 版本信息

- **当前版本**：1.0.0
- **Python要求**：>=3.8
- **状态**：布局模块已完成并通过测试

## 作者

wangqineng (zhet3988009@gmail.com)

---

最后更新：2025-10-08

