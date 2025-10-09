# SimDriveSate - 布局模块

## 简介

SimDriveSate 是一个用于电子元件热传导仿真数据生成的Python包。本文档介绍布局生成模块的使用方法。

## 模块结构

```
simdrivesate/
├── layout/                 # 布局生成模块
│   ├── __init__.py
│   ├── interfaces.py       # 接口定义
│   └── seq_ls.py          # SeqLS算法实现
├── utils/                 # 工具模块
│   ├── __init__.py
│   ├── file_utils.py      # 文件操作
│   └── visualization.py   # 可视化工具
└── __init__.py
```

## 安装

### 方式1：本地安装（开发模式）
```bash
cd /data/wqn/SimDriveSate
pip install -e .
```

### 方式2：从requirements安装依赖
```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 基本使用

```python
from simdrivesate.layout import SeqLS, LayoutConfig

# 创建配置
config = LayoutConfig(
    layout_domain=(0.1, 0.1),  # 布局域尺寸 (width, height) [m]
    mesh_size=(256, 256),       # 网格尺寸 (N, M)
    tolerance=1e-8,             # 数值容差
    max_sampling_attempts=500   # 最大采样尝试次数
)

# 创建布局算法
seq_ls = SeqLS(config)

# 定义元件
components = [
    {
        "id": 0,
        "shape": "rect",
        "width": 0.024,
        "height": 0.024,
        "power": 6000,
        "total_power": 3.5,
        "area": 0.000576
    },
    {
        "id": 1,
        "shape": "circle",
        "radius": 0.012,
        "power": 5000,
        "total_power": 2.3,
        "area": 0.000452
    }
]

# 执行布局
result = seq_ls.layout(components)

# 查看结果
print(f"布局成功: {result.success}")
print(f"放置元件数: {result.placed_components}/{result.total_components}")

for comp in result.components:
    print(f"元件{comp.id}: 中心=({comp.center[0]:.4f}, {comp.center[1]:.4f})m")
```

### 2. 支持的元件形状

#### 矩形（rect）
```python
{
    "id": 0,
    "shape": "rect",
    "width": 0.024,     # 宽度 [m]
    "height": 0.024,    # 高度 [m]
    "power": 6000,      # 功率密度 [W/m²]
    "total_power": 3.5, # 总功率 [W]
    "area": 0.000576    # 面积 [m²]
}
```

#### 圆形（circle）
```python
{
    "id": 1,
    "shape": "circle",
    "radius": 0.012,    # 半径 [m]
    "power": 5000,      # 功率密度 [W/m²]
    "total_power": 2.3, # 总功率 [W]
    "area": 0.000452    # 面积 [m²]
}
```

#### 胶囊（capsule）
```python
{
    "id": 2,
    "shape": "capsule",
    "length": 0.048,    # 总长度 [m]
    "width": 0.012,     # 宽度（直径）[m]
    "rotation": 0,      # 旋转角度：0（横向）或90（纵向）
    "power": 8000,      # 功率密度 [W/m²]
    "total_power": 4.6, # 总功率 [W]
    "area": 0.000576    # 面积 [m²]
}
```

### 3. 可视化

```python
from simdrivesate.utils import visualize_layout

# 转换结果为字典
components_dict = [comp.to_dict() for comp in result.components]

# 可视化布局
visualize_layout(
    components=components_dict,
    layout_domain=config.layout_domain,
    save_path="layout_result.png",
    show_grid=True,
    mesh_size=config.mesh_size
)
```

### 4. JSON接口

#### 保存配置到JSON
```python
config.to_json("layout_config.json")
```

#### 从JSON加载配置
```python
config = LayoutConfig.from_json("layout_config.json")
```

#### 保存布局结果到JSON
```python
result.to_json("layout_result.json")
```

#### 从JSON加载布局结果
```python
from simdrivesate.layout import LayoutResult
result = LayoutResult.from_json("layout_result.json")
```

#### 从JSON可视化
```python
from simdrivesate.utils import visualize_layout_from_json

visualize_layout_from_json(
    layout_json="layout_result.json",
    save_path="layout.png"
)
```

## 运行示例

```bash
cd /data/wqn/SimDriveSate
python examples/layout_example.py
```

示例将生成以下输出：
- `output/example1_basic_layout.png` - 基本布局示例
- `output/example2_capsule_layout.png` - 胶囊布局示例
- `output/example3_mixed_layout.png` - 混合形状示例
- `output/example4_from_json.png` - JSON接口示例
- `output/layout_result.json` - 布局结果JSON文件

## 运行测试

```bash
cd /data/wqn/SimDriveSate
python -m pytest tests/test_layout/test_seq_ls.py -v
```

或者直接运行测试文件：
```bash
python tests/test_layout/test_seq_ls.py
```

## API文档

### LayoutConfig

布局配置类，定义布局参数。

**参数：**
- `layout_domain` (Tuple[float, float]): 布局域尺寸 (width, height) [m]
- `mesh_size` (Tuple[int, int]): 网格尺寸 (N, M)
- `tolerance` (float): 数值容差，默认 1e-8
- `max_sampling_attempts` (int): 最大采样尝试次数，默认 500

**方法：**
- `to_dict()`: 转换为字典
- `to_json(filepath)`: 保存为JSON文件
- `from_dict(data)`: 从字典创建（类方法）
- `from_json(filepath)`: 从JSON文件加载（类方法）

### LayoutResult

布局结果类，包含布局执行结果。

**属性：**
- `success` (bool): 布局是否成功
- `components` (List[ComponentSpec]): 已放置的元件列表
- `layout_domain` (Tuple[float, float]): 布局域尺寸
- `mesh_size` (Tuple[int, int]): 网格尺寸
- `total_components` (int): 总元件数
- `placed_components` (int): 成功放置的元件数
- `message` (str): 状态消息

**方法：**
- `to_dict()`: 转换为字典
- `to_json(filepath)`: 保存为JSON文件
- `from_dict(data)`: 从字典创建（类方法）
- `from_json(filepath)`: 从JSON文件加载（类方法）

### SeqLS

序列布局算法类，实现基于VEM的元件布局。

**初始化：**
```python
seq_ls = SeqLS(config: LayoutConfig)
```

**方法：**
- `layout(components)`: 执行布局，返回 LayoutResult
- `validate_components(components)`: 验证元件规格
- `layout_from_json(components_json)`: 从JSON读取元件并布局
- `layout_to_json(components, output_json)`: 执行布局并保存结果

## 注意事项

1. **元件尺寸限制**：元件的最小尺寸必须大于网格单元尺寸，否则无法正确离散化
2. **布局容量**：布局域的容量有限，过多或过大的元件可能无法全部放置
3. **采样尝试**：增加 `max_sampling_attempts` 可以提高布局成功率，但会增加计算时间
4. **网格精度**：更细的网格（更大的mesh_size）可以提高布局精度，但会增加计算开销

## 技术细节

### VEM（Virtual Element Matrix）

VEM是一个与网格对应的虚拟元件矩阵，用于：
- 表示元件在网格上的占用情况
- 检测元件间的碰撞
- 识别可行的布局区域

### 布局算法流程

1. **元件排序**：按面积降序排列（大元件优先）
2. **可行性分析**：计算每个元件的可行布局区域
3. **随机采样**：在可行区域中随机选择位置
4. **碰撞检测**：检查新位置是否与已放置元件重叠
5. **更新状态**：放置元件并更新VEM矩阵
6. **迭代放置**：重复2-5直到所有元件放置完成

## 未来功能

以下模块将在后续版本中添加：

- **solver**: FEniCSx温度场求解模块
- **data_generation**: 数据集批量生成模块
- **GibLS**: 吉布斯布局算法

## 许可证

MIT License

## 作者

wangqineng (zhet3988009@gmail.com)

