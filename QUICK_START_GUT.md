# G-U-T 格式快速开始指南

## 一分钟快速上手

### 1. 打包数据集

```bash
python scripts/dataset_packaging_split.py \
    --input_dir ./my_dataset_20251216/samples \
    --output_dir ./packaged_data \
    --dataset_name my_dataset
```

### 2. 加载和使用

```python
from simdrivesate.utils import load_h5_dataset

# 加载
dataset = load_h5_dataset('packaged_data/my_dataset.h5')

# 使用
G = dataset['G']  # (N, H, W, 4) - 全局参数
U = dataset['U']  # (N, H, W, k) - 元件SDF
T = dataset['T']  # (N, H, W, 1) - 温度场

# 第一个样本
sample_0 = {
    'G': G[0],  # (H, W, 4)
    'U': U[0],  # (H, W, k)
    'T': T[0]   # (H, W, 1)
}
```

## G-U-T 是什么？

- **G (Global)**: 4个通道的全局场参数
  - `cooling_sdf`, `cooling_temp`, `coord_x`, `coord_y`
  
- **U (Unit)**: k个通道的元件功率调制SDF
  - `pmsdf` (通道数由元件数决定)
  
- **T (Temperature)**: 1个通道的温度输出
  - `temperature`

## 常用命令

```bash
# 标准打包
python scripts/dataset_packaging_split.py \
    --input_dir ./samples \
    --output_dir ./output

# 详细输出
python scripts/dataset_packaging_split.py \
    --input_dir ./samples \
    --output_dir ./output \
    --verbose

# 不包含温度（仅输入数据）
python scripts/dataset_packaging_split.py \
    --input_dir ./samples \
    --output_dir ./output \
    --no-temperature
```

## 数据访问示例

```python
import h5py
import numpy as np
from simdrivesate.utils import load_h5_dataset

# 方法1: 使用工具函数（推荐）
dataset = load_h5_dataset('data.h5')
G, U, T = dataset['G'], dataset['U'], dataset['T']

# 方法2: 直接使用h5py
with h5py.File('data.h5', 'r') as f:
    G = f['G'][:]  # 读取所有
    U = f['U'][0]  # 只读第一个样本
    T = f['T'][10:20]  # 读取样本10-19

# 分离通道
cooling_sdf = G[:, :, :, 0]
cooling_temp = G[:, :, :, 1]
coord_x = G[:, :, :, 2]
coord_y = G[:, :, :, 3]

# 访问pmsdf的各个通道
pmsdf_ch0 = U[:, :, :, 0]
pmsdf_ch1 = U[:, :, :, 1]
# ... 根据实际通道数
```

## 检查数据集信息

```python
from simdrivesate.utils import load_h5_dataset

dataset = load_h5_dataset('data.h5')

print(f"样本数: {dataset['num_samples']}")
print(f"网格尺寸: {dataset['grid_size']}")
print(f"通道数: {dataset['channels']}")
print(f"G形状: {dataset['G'].shape}")
print(f"U形状: {dataset['U'].shape}")
print(f"T形状: {dataset['T'].shape if dataset['T'] is not None else 'None'}")
```

## 问题排查

### 问题1: "PMSDF通道数不一致"

**原因**：不同样本的pmsdf文件通道数不同

**解决**：
1. 检查所有样本的pmsdf文件
2. 确保所有样本使用相同数量的元件
3. 重新生成不一致的样本

### 问题2: "缺少文件"

**原因**：样本目录缺少必需文件

**必需文件清单**：
- `sample_definition.json`
- `cooling_sdf.npy`
- `coord_x.npy`
- `coord_y.npy`
- `pmsdf.npy` 或 `pmsdf_Nc.npy`
- `temperature.npy` (如果需要温度输出)

### 问题3: 内存不足

**解决方案**：
```python
# 分批加载大数据集
import h5py

with h5py.File('data.h5', 'r') as f:
    # 不要用 [:], 按需加载
    batch_size = 10
    for i in range(0, f['G'].shape[0], batch_size):
        G_batch = f['G'][i:i+batch_size]
        # 处理批次
        process(G_batch)
```

## 从旧格式迁移

如果你有使用旧格式的代码：

```python
# 旧格式
dataset = load_h5_dataset('old_data.h5')
inputs = dataset['inputs']
outputs = dataset['outputs']

# 新格式 (G-U-T)
dataset = load_h5_dataset('new_data.h5')
# inputs的等价物是G和U的组合
G = dataset['G']  # 全局参数
U = dataset['U']  # 元件信息
# outputs的等价物
T = dataset['T']  # 温度输出
```

## 更多信息

详细文档请参考：`GUT_FORMAT_SUMMARY.md`

