# 使用指南

## 命令行工具

### 数据生成
```bash
# 基本生成
python scripts/generate_data.py --samples 1000 --output ./data

# 自定义配置
python scripts/generate_data.py --samples 5000 --output ./data --domain-size 2.0,1.5 --mesh-size 512,512
```

### 数据打包
```bash
# 基本打包
python scripts/package_dataset.py -i ./data/samples -o ./packaged

# 包含预处理
python scripts/package_dataset.py -i ./data/samples -o ./packaged --preprocess --verbose

# 指定范围
python scripts/package_dataset.py -i ./data/samples -o ./packaged --start 0 --end 1000
```

### 数据增强
```bash
# 随机增强
python scripts/augment_dataset.py -i ./data/samples -o ./augmented --n-coefficients 10

# 网格采样
python scripts/augment_dataset.py -i ./data/samples -o ./augmented --n-coefficients 27 --generation-method grid
```

### 数据分析
```bash
# 对比分析
python scripts/analyze_dataset.py --dataset1 ./data --dataset2 ./augmented --output ./analysis

# 多perplexity
python scripts/analyze_dataset.py --dataset1 ./data --dataset2 ./augmented --output ./analysis --perplexity 30,50,100
```

## Python API

### 数据生成
```python
from simdrivesate.data_generation import DataGenerator, DataGenerationConfig

config = DataGenerationConfig(num_samples=1000, output_dir="./data")
generator = DataGenerator(config)
results = generator.generate_all()
```

### 数据打包
```python
from simdrivesate.utils import collect_and_package_dataset

stats = collect_and_package_dataset(
    root_dir="./data/samples",
    output_dir="./packaged",
    dataset_name="train_set",
    save_h5=True,
    save_mat=True
)
```

### 数据增强
```python
from simdrivesate.augmentation import augment_dataset, generate_coefficient_grid

coeffs = generate_coefficient_grid(n_samples=10, coeff_range=(-0.2, 0.2))
stats = augment_dataset(
    input_root="./data/samples",
    output_root="./augmented",
    coefficient_groups=coeffs
)
```

### 数据分析
```python
from simdrivesate.analysis import compare_datasets_tsne

result = compare_datasets_tsne(
    dataset1_root="./data",
    dataset2_root="./augmented",
    perplexity=30
)
```

## 数据格式

### 样本结构
```
sample_XXXX/
├── sample_definition.json    # 样本定义
├── temperature.npy           # 温度场
├── heat_source.npy           # 热源
├── cooling_sdf.npy           # 散热SDF（预处理生成）
├── coord_x.npy               # X坐标（预处理生成）
└── coord_y.npy               # Y坐标（预处理生成）
```

### 数据集格式
- **H5**: `inputs (N, 256, 256, 6)`, `outputs (N, 256, 256, 1)`
- **MAT**: 兼容MATLAB
- **通道**: component_sdf, component_power, cooling_sdf, cooling_temp, coord_x, coord_y

## 常见问题

**Q: 缺少cooling_sdf.npy文件**
A: 使用`--preprocess`选项或手动运行预处理

**Q: 内存不足**
A: 使用`--start`和`--end`分批处理

**Q: 如何自定义通道**
A: 使用Python API的`input_channels`参数

