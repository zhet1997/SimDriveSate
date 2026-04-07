# 数据集打包快速启动指南

## 🚀 快速开始

### 方式1：使用命令行工具（推荐）

```bash
# 最简单的用法：打包所有样本
python scripts/package_dataset.py \
    --input ./heat_dataset/samples \
    --output ./packaged_data

# 包含预处理步骤
python scripts/package_dataset.py \
    --input ./heat_dataset/samples \
    --output ./packaged_data \
    --preprocess \
    --verbose
```

### 方式2：使用Python API

```python
from simdrivesate.utils import collect_and_package_dataset

stats = collect_and_package_dataset(
    root_dir="./heat_dataset/samples",
    output_dir="./packaged_data",
    dataset_name="heat_dataset",
    save_h5=True,
    save_mat=True
)

print(f"成功打包 {stats['successful_saves']} 个样本")
```

## 📋 常见使用场景

### 场景1：打包训练数据集

```bash
# 打包前1000个样本作为训练集
python scripts/package_dataset.py \
    -i ./heat_dataset/samples \
    -o ./packaged_data \
    --name train_dataset \
    --start 0 \
    --end 1000
```

### 场景2：打包验证数据集

```bash
# 打包样本1000-1200作为验证集
python scripts/package_dataset.py \
    -i ./heat_dataset/samples \
    -o ./packaged_data \
    --name val_dataset \
    --start 1000 \
    --end 1200
```

### 场景3：快速打包（跳过验证）

```bash
# 已经验证过的数据可以跳过验证步骤以加快速度
python scripts/package_dataset.py \
    -i ./heat_dataset/samples \
    -o ./packaged_data \
    --no-validate
```

### 场景4：仅生成H5格式

```bash
# 如果不需要MATLAB支持，只生成H5文件
python scripts/package_dataset.py \
    -i ./heat_dataset/samples \
    -o ./packaged_data \
    --format h5
```

## 🔧 完整工作流示例

```bash
# 步骤1：生成数据集（假设已完成）
python scripts/generate_data.py --samples 5500 --output ./heat_dataset

# 步骤2：预处理所有样本（生成SDF和坐标网格）
python scripts/package_dataset.py \
    -i ./heat_dataset/samples \
    -o ./packaged_data \
    --name heat_dataset_5500 \
    --preprocess \
    --verbose

# 步骤3：打包为训练集、验证集、测试集
# 训练集 (0-4500)
python scripts/package_dataset.py \
    -i ./heat_dataset/samples \
    -o ./packaged_data \
    --name train_set \
    --start 0 \
    --end 4500 \
    --no-validate

# 验证集 (4500-5000)
python scripts/package_dataset.py \
    -i ./heat_dataset/samples \
    -o ./packaged_data \
    --name val_set \
    --start 4500 \
    --end 5000 \
    --no-validate

# 测试集 (5000-5500)
python scripts/package_dataset.py \
    -i ./heat_dataset/samples \
    -o ./packaged_data \
    --name test_set \
    --start 5000 \
    --end 5500 \
    --no-validate
```

## 📊 加载和使用数据集

### Python加载示例

```python
from simdrivesate.utils import load_h5_dataset
import numpy as np

# 加载数据集
dataset = load_h5_dataset("./packaged_data/train_set.h5")

# 获取数据
X_train = dataset['inputs']        # shape: (N, 256, 256, 6)
y_train = dataset['outputs']       # shape: (N, 256, 256, 1)
sample_ids = dataset['sample_ids']
temperatures = dataset['boundary_temperatures']

print(f"训练集大小: {X_train.shape}")
print(f"样本数量: {len(sample_ids)}")

# 查看元数据
metadata = dataset['metadata']
print(f"输入通道: {metadata['input_channels']}")
print(f"输出通道: {metadata['output_channels']}")
```

### PyTorch加载示例

```python
import torch
from torch.utils.data import Dataset, DataLoader
import h5py

class HeatDataset(Dataset):
    def __init__(self, h5_file):
        self.h5_file = h5_file
        with h5py.File(h5_file, 'r') as f:
            self.length = len(f['sample_ids'])
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        with h5py.File(self.h5_file, 'r') as f:
            inputs = torch.from_numpy(f['inputs'][idx])
            outputs = torch.from_numpy(f['outputs'][idx])
        return inputs, outputs

# 创建数据加载器
train_dataset = HeatDataset("./packaged_data/train_set.h5")
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# 使用
for inputs, outputs in train_loader:
    # inputs shape: (batch_size, 256, 256, 6)
    # outputs shape: (batch_size, 256, 256, 1)
    pass
```

### MATLAB加载示例

```matlab
% 加载MAT文件
data = load('./packaged_data/train_set.mat');

% 访问数据
X_train = data.inputs;        % size: [N, 256, 256, 6]
y_train = data.outputs;       % size: [N, 256, 256, 1]
sample_ids = data.sample_ids;

% 显示信息
fprintf('样本数量: %d\n', size(X_train, 1));
fprintf('输入通道: %s\n', strjoin(data.input_channels, ', '));
```

## 🎯 输入/输出通道说明

### 默认输入通道 (6个)

| 通道 | 名称 | 说明 | 单位 |
|------|------|------|------|
| 0 | component_sdf | 元件符号距离场 | m |
| 1 | component_power | 元件功率密度 | W/m² |
| 2 | cooling_sdf | 散热窗符号距离场 | m |
| 3 | cooling_temp | 散热窗温度（统一填充） | K |
| 4 | coord_x | X坐标（中心为原点） | m |
| 5 | coord_y | Y坐标（中心为原点） | m |

### 默认输出通道 (1个)

| 通道 | 名称 | 说明 | 单位 |
|------|------|------|------|
| 0 | temperature | 稳态温度场 | K |

## ⚙️ 高级选项

### 自定义通道配置

```python
from simdrivesate.utils import process_single_sample_for_ml

# 仅使用部分输入通道
inputs, outputs, success, msg = process_single_sample_for_ml(
    sample_dir="./samples/sample_0001",
    input_channels=['component_power', 'cooling_sdf', 'coord_x', 'coord_y'],
    output_channels=['temperature']
)

# inputs shape: (256, 256, 4) - 仅4个通道
```

### 批量预处理

```python
from simdrivesate.utils import batch_preprocess_samples

# 批量生成SDF和坐标网格
stats = batch_preprocess_samples(
    root_dir="./samples",
    generate_sdf=True,
    generate_coords=True,
    grid_size=(256, 256),
    coord_origin="center"
)

print(f"预处理完成: {stats['success']}/{stats['total']}")
```

## 🔍 数据验证

### 手动验证单个样本

```python
from simdrivesate.utils import validate_sample_data

is_valid, message = validate_sample_data(
    sample_dir="./samples/sample_0001",
    check_ranges=True,
    max_temperature=420.0
)

if is_valid:
    print("✓ 样本数据有效")
else:
    print(f"✗ 验证失败: {message}")
```

## 📈 数据集统计

```python
from simdrivesate.utils import analyze_boundary_temperatures

temps, valid_samples = analyze_boundary_temperatures(
    root_dir="./samples"
)

print(f"边界温度统计:")
print(f"  样本数: {len(temps)}")
print(f"  范围: [{temps.min():.2f}, {temps.max():.2f}] K")
print(f"  平均: {temps.mean():.2f} K")
print(f"  标准差: {temps.std():.2f} K")
```

## ❓ 常见问题

### Q1: 打包时提示"缺少文件: cooling_sdf.npy"

**解决方案：** 使用 `--preprocess` 选项先预处理样本

```bash
python scripts/package_dataset.py -i ./samples -o ./output --preprocess
```

### Q2: 内存不足错误

**解决方案：** 分批打包

```bash
# 分批打包，每次1000个样本
for i in {0..4}; do
    start=$((i * 1000))
    end=$(((i + 1) * 1000))
    python scripts/package_dataset.py \
        -i ./samples -o ./output \
        --name batch_${i} \
        --start $start --end $end
done
```

### Q3: 数据集太大，只想要部分通道

**解决方案：** 使用Python API自定义通道

```python
stats = collect_and_package_dataset(
    root_dir="./samples",
    output_dir="./output",
    input_channels=['component_power', 'coord_x', 'coord_y'],  # 仅3个通道
    output_channels=['temperature']
)
```

### Q4: 如何查看数据集内容

**解决方案：** 使用h5py查看

```python
import h5py

with h5py.File("./output/dataset.h5", 'r') as f:
    print("数据集内容:")
    for key in f.keys():
        print(f"  {key}: {f[key].shape}")
    
    print("\n元数据:")
    for key, value in f.attrs.items():
        print(f"  {key}: {value}")
```

## 📚 更多资源

- **完整文档:** [docs/DATASET_PACKAGING_GUIDE.md](./docs/DATASET_PACKAGING_GUIDE.md)
- **示例代码:** [examples/dataset_packaging_example.py](./examples/dataset_packaging_example.py)
- **模块说明:** [simdrivesate/utils/README.md](./simdrivesate/utils/README.md)
- **重构总结:** [REFACTORING_SUMMARY.md](./REFACTORING_SUMMARY.md)

## ✅ 检查清单

在打包数据集前，请确认：

- [ ] 样本目录结构正确 (`sample_XXXX/`)
- [ ] 每个样本包含必需文件（`sample_info.json`, `temperature.npy`, `heat_source.npy`）
- [ ] 如需SDF和坐标，已运行预处理或使用 `--preprocess`
- [ ] 输出目录有足够的磁盘空间（约1.5MB/样本）
- [ ] Python环境已安装必需依赖（numpy, h5py, scipy, tqdm）

## 🎉 完成

恭喜！你已经掌握了数据集打包的基本用法。

如有问题，请查看[完整文档](./docs/DATASET_PACKAGING_GUIDE.md)或查看示例代码。

