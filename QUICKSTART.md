# 快速开始指南

## 1. 验证安装和测试

```bash
# 进入项目目录
cd /data/wqn/SimDriveSate

# 运行单元测试（验证功能）
python tests/test_layout/test_seq_ls.py

# 预期输出：Ran 11 tests in 4.470s OK ✓
```

## 2. 运行示例

```bash
# 运行布局示例（生成4个示例）
python examples/layout_example.py

# 生成的文件：
# - output/example1_basic_layout.png
# - output/example2_capsule_layout.png
# - output/example3_mixed_layout.png
# - output/example4_from_json.png
# - output/layout_result.json
```

## 3. 作为Python包使用

```python
# 方式1：直接导入（项目内）
import sys
sys.path.insert(0, '/data/wqn/SimDriveSate')

from simdrivesate.layout import SeqLS, LayoutConfig

# 创建配置
config = LayoutConfig(
    layout_domain=(0.1, 0.1),
    mesh_size=(256, 256)
)

# 创建布局器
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
    }
]

# 执行布局
result = seq_ls.layout(components)

# 查看结果
print(f"成功: {result.success}")
print(f"放置元件数: {result.placed_components}")
```

## 4. 使用JSON接口

```python
from simdrivesate.layout import SeqLS, LayoutConfig

# 从JSON加载配置
config = LayoutConfig.from_json("configs/layout_config.json")

# 执行布局并保存结果
seq_ls = SeqLS(config)
seq_ls.layout_to_json(components, "output/my_layout.json")

# 可视化
from simdrivesate.utils import visualize_layout_from_json
visualize_layout_from_json(
    "output/my_layout.json",
    save_path="output/my_layout.png"
)
```

## 5. 在其他项目中使用

```python
# 在任何Python脚本中
import sys
sys.path.insert(0, '/data/wqn/SimDriveSate')

from simdrivesate.layout import SeqLS, LayoutConfig
from simdrivesate.utils import visualize_layout

# 使用API...
```

## 6. 安装为包（可选）

```bash
# 开发模式安装
cd /data/wqn/SimDriveSate
pip install -e .

# 安装后可以在任何地方导入
python -c "from simdrivesate.layout import SeqLS; print('安装成功！')"
```

## 常见问题

### Q1: 元件无法放置？
A: 检查元件尺寸是否大于网格单元尺寸。网格单元尺寸 = 布局域尺寸 / 网格数量。

### Q2: 如何增加布局成功率？
A: 增加 `max_sampling_attempts` 或使用更大的布局域。

### Q3: 如何查看详细文档？
A: 阅读 `README_LAYOUT.md` 和 `PROJECT_STRUCTURE.md`。

## 下一步

- 查看完整API文档：`README_LAYOUT.md`
- 查看项目结构：`PROJECT_STRUCTURE.md`
- 运行更多测试：`pytest tests/`

